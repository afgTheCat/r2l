use std::{fs, path::PathBuf};

use r2l_core::buffers::TrajectoryBatch;
use r2l_core::models::Actor;
use r2l_core::on_policy::algorithm::{Agent, OnPolicyAlgorithmHooks, OnPolicyRuntime};

use crate::TrainingArtifactsConfig;
use crate::constants::{ACTOR_FILE, EVALUATIONS_FILE, NORMALIZER_FILE, TRAINING_TIMINGS_FILE};
use crate::training2::artifacts::ArtifactsWriter;
pub(crate) mod commands;
pub(crate) mod evaluation;
pub(crate) mod timing;

use r2l_core::{HookResult, env::Env, error::Error, models::ToSafetensors};
use yaml_serde::to_string;

use self::{
    commands::{OnPolicyCommandHandler, OnPolicyControlEndpoint},
    evaluation::ScheduledEvaluator,
    timing::{Phase, TimingRecorder},
};
use super::progress::SharedTrainingProgress;
use crate::csv_artifact::CsvArtifact;
use crate::hooks::on_policy::evaluation::EvaluationResult;
use crate::hooks::on_policy::timing::TimingRecord;
use crate::normalizer::ObsNormalizer;
use crate::sampler::RolloutSampler;

macro_rules! try_or_break {
    ($hooks:expr, $result:expr) => {
        match $result {
            Ok(value) => value,
            Err(error) => return $hooks.break_with_error(error),
        }
    };
}

pub struct BestPolicyWriter {
    pub best_reward: Option<f32>,
    pub output_dir: PathBuf,
}

impl BestPolicyWriter {
    fn write<A: Actor + ToSafetensors>(
        &mut self,
        eval_results: &EvaluationResult,
        actor: A,
        normalizer: Option<ObsNormalizer>,
    ) -> Result<(), Error> {
        let avg_reward = eval_results.avg_reward();
        if self.best_reward.is_none_or(|r| avg_reward > r) {
            let bytes = actor.to_safetensors()?;
            let normalizer = normalizer
                .map(|n| to_string(&n.snapshot()?).map_err(Error::wrap))
                .transpose()?;
            fs::write(self.output_dir.join(ACTOR_FILE), bytes)?;
            if let Some(normalizer) = normalizer {
                fs::write(self.output_dir.join(NORMALIZER_FILE), normalizer)?;
            }
            self.best_reward = Some(avg_reward);
        }
        Ok(())
    }
}

// #[derive(Default)]
// pub struct ArtifactsWriter {
//     pub policy_writer: Option<BestPolicyWriter>,
//     pub evaluation_results_writer: Option<CsvArtifact<EvaluationResult>>,
//     pub timing_records_writer: Option<CsvArtifact<TimingRecord>>,
// }
//
// impl ArtifactsWriter {
//     pub fn needs_evaluator(&self) -> bool {
//         self.policy_writer.is_some() || self.evaluation_results_writer.is_some()
//     }
//
//     pub(crate) fn new(config: &TrainingArtifactsConfig) -> Result<Self, Error> {
//         let dir = &config.output_dir;
//         if config.inference_artifacts || config.evaluation_results || config.training_timings {
//             fs::create_dir_all(dir)?;
//         }
//         Ok(Self {
//             policy_writer: config.inference_artifacts.then(|| BestPolicyWriter {
//                 output_dir: dir.clone(),
//                 best_reward: None,
//             }),
//             evaluation_results_writer: config
//                 .evaluation_results
//                 .then(|| CsvArtifact::open(&dir.join(EVALUATIONS_FILE)))
//                 .transpose()?,
//             timing_records_writer: config
//                 .training_timings
//                 .then(|| CsvArtifact::open(&dir.join(TRAINING_TIMINGS_FILE)))
//                 .transpose()?,
//         })
//     }
//
//     fn write_evaluation_results<A: Actor + ToSafetensors>(
//         &mut self,
//         eval_results: EvaluationResult,
//         actor: A,
//         normalizer: Option<ObsNormalizer>,
//     ) -> Result<(), Error> {
//         if let Some(policy_writer) = self.policy_writer.as_mut() {
//             policy_writer.write(&eval_results, actor, normalizer)?;
//         }
//         if let Some(evaluation_results_writer) = self.evaluation_results_writer.as_mut() {
//             evaluation_results_writer.write(&eval_results)?;
//         }
//         Ok(())
//     }
//
//     fn write_timing_records2(&mut self, timing_record: Option<TimingRecord>) -> Result<(), Error> {
//         let Some(training_records) = self.timing_records_writer.as_mut() else {
//             return Ok(());
//         };
//         let Some(timing_record) = timing_record else {
//             return Ok(());
//         };
//         training_records.write(&timing_record)
//     }
// }

/// Lifecycle hooks sharing progress with the learning hooks.
pub struct OnPolicyTrainingHooks<E: Env + 'static> {
    pub(crate) artifacts: ArtifactsWriter,
    pub(crate) timing_recorder: TimingRecorder,
    pub(crate) progress: SharedTrainingProgress,
    pub(crate) evaluator: ScheduledEvaluator<E>,
    pub(crate) command_handler: OnPolicyCommandHandler,
    pub(crate) error: Option<Error>,
    pub(crate) reward_threshold: Option<f32>,
}

impl<E: Env> OnPolicyTrainingHooks<E> {
    /// Creates lifecycle hooks around shared training progress.
    ///
    /// # Arguments
    ///
    /// * `progress` - Progress shared with the learning, evaluation, and timing hooks.
    /// * `evaluator` - Evaluation cadence and best-policy tracking.
    /// * `command_handler` - Handles control requests between training phases.
    /// * `timing_recorder` - Records durations for each completed training iteration.
    pub(crate) fn new(
        progress: SharedTrainingProgress,
        evaluator: ScheduledEvaluator<E>,
        command_handler: OnPolicyCommandHandler,
        timing_recorder: TimingRecorder,
        artifacts: ArtifactsWriter,
        reward_threshold: Option<f32>,
    ) -> Self {
        Self {
            artifacts,
            progress,
            evaluator,
            command_handler,
            timing_recorder,
            reward_threshold,
            error: None,
        }
    }

    /// Attaches external control to the algorithm, replacing any previous endpoint.
    ///
    /// # Arguments
    ///
    /// * `endpoint` - Algorithm-side endpoint created by [`OnPolicyControlEndpoint::channel`].
    pub fn set_control(&mut self, endpoint: OnPolicyControlEndpoint) {
        self.command_handler = OnPolicyCommandHandler::new(Some(endpoint));
    }

    fn break_with_error(&mut self, error: Error) -> HookResult {
        self.error.get_or_insert(error);
        HookResult::Break
    }

    fn post_training_hook_inner<A: Agent<Actor: ToSafetensors>>(
        &mut self,
        runtime: &mut OnPolicyRuntime<A, RolloutSampler<E>>,
    ) -> Result<HookResult, Error> {
        self.timing_recorder.finish_current_phase_recording();
        self.timing_recorder.record_new_phase(Phase::Evaluation);
        let eval_res = if let Some(evaluator) = self.evaluator.due() {
            let actor = runtime.actor();
            let result = evaluator.evaluate(actor.clone())?;
            self.progress.borrow_mut().increase_evaluations();
            self.artifacts
                .write_evaluation(result, actor, runtime.sampler.obs_normalizer())?;
            Some(result)
        } else {
            None
        };
        let timing_records = self.timing_recorder.get_timing_records();
        self.artifacts.write_timing(timing_records)?;
        let progress_result = self.progress.borrow().progress_result();
        let command_result = self.command_handler.process_pending(runtime)?;
        let hook_eval_result = if let Some(evaluation_result) = eval_res
            && let Some(threshold) = self.reward_threshold
            && evaluation_result.avg_reward() > threshold
        {
            HookResult::Break
        } else {
            HookResult::Continue
        };
        Ok(hook_eval_result.and(progress_result).and(command_result))
    }
}

impl<A: Agent<Actor: ToSafetensors>, E: Env> OnPolicyAlgorithmHooks<A, RolloutSampler<E>>
    for OnPolicyTrainingHooks<E>
{
    fn init_hook(&mut self, _runtime: &mut OnPolicyRuntime<A, RolloutSampler<E>>) -> HookResult {
        self.timing_recorder.init();
        self.progress.borrow().progress_result()
    }

    fn post_rollout_hook(
        &mut self,
        runtime: &mut OnPolicyRuntime<A, RolloutSampler<E>>,
    ) -> HookResult {
        self.timing_recorder.finish_current_phase_recording();
        let steps_taken = runtime
            .trajectory_containers()
            .as_ref()
            .iter()
            .map(TrajectoryBatch::len)
            .sum();
        self.progress
            .borrow_mut()
            .update_rollout_progress(steps_taken);
        let command_result = try_or_break!(self, self.command_handler.process_pending(runtime));
        self.timing_recorder.record_new_phase(Phase::Training);
        command_result
    }

    fn post_training_hook(
        &mut self,
        runtime: &mut OnPolicyRuntime<A, RolloutSampler<E>>,
    ) -> HookResult {
        match self.post_training_hook_inner(runtime) {
            Ok(hook_result) => hook_result,
            Err(err) => {
                self.error = Some(err);
                HookResult::Break
            }
        }
    }

    fn finish_training_hook(
        &mut self,
        runtime: &mut OnPolicyRuntime<A, RolloutSampler<E>>,
    ) -> Result<(), Error> {
        let evaluator_result = self
            .evaluator
            .final_evaluation()
            .map_or(Ok(()), |evaluator| {
                let actor = runtime.actor();
                let result = evaluator.evaluate(actor.clone())?;
                self.progress.borrow_mut().increase_evaluations();
                self.artifacts
                    .write_evaluation(result, actor, runtime.sampler.obs_normalizer())
            });
        let notification_result = self.command_handler.notify_stopped();
        match self.error.take() {
            Some(error) => Err(error),
            None => evaluator_result.and(notification_result),
        }
    }
}

/// Training lifecycle hooks using the standard on-policy sampler.
pub type OnPolicyHooks<E> = OnPolicyTrainingHooks<E>;
