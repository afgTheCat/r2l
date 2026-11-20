use std::fs::File;
use std::io::Write;

use r2l_core::buffers::TrajectoryBatch;
use r2l_core::models::Actor;
use r2l_core::on_policy::algorithm::{Agent, OnPolicyAlgorithmHooks, OnPolicyRuntime};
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
use crate::training::Construction;

macro_rules! try_or_break {
    ($hooks:expr, $result:expr) => {
        match $result {
            Ok(value) => value,
            Err(error) => return $hooks.break_with_error(error),
        }
    };
}

struct BestPolicyWriter {
    best_reward: Option<f32>,
    policy_file: File,
    normalizer_file: File,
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
            self.policy_file.write(&bytes)?;
            if let Some(normalizer) = normalizer {
                let normalizer = to_string(&normalizer.snapshot()?).map_err(Error::wrap)?;
                self.normalizer_file.write(&normalizer.into_bytes())?;
            }
        }
        Ok(())
    }
}

pub struct Artifacts2 {
    policy_writer: Option<BestPolicyWriter>,
    evaluation_results_writer: Option<CsvArtifact<EvaluationResult>>,
    timing_records_writer: Option<CsvArtifact<TimingRecord>>,
    progress: SharedTrainingProgress,
}

impl Artifacts2 {
    fn write_evaluation_results<A: Actor + ToSafetensors>(
        &mut self,
        eval_results: EvaluationResult,
        actor: A,
        normalizer: Option<ObsNormalizer>,
    ) -> Result<(), Error> {
        if let Some(policy_writer) = self.policy_writer.as_mut() {
            policy_writer.write(&eval_results, actor, normalizer)?;
        }
        if let Some(evaluation_results_writer) = self.evaluation_results_writer.as_mut() {
            evaluation_results_writer.write(&eval_results)?;
        }
        Ok(())
    }

    fn write_timing_records2(&mut self, timing_record: Option<TimingRecord>) -> Result<(), Error> {
        let Some(training_records) = self.timing_records_writer.as_mut() else {
            return Ok(());
        };
        let Some(timing_record) = timing_record else {
            return Ok(());
        };
        training_records.write(&timing_record)
    }

    fn write_timing_records(&mut self, recorder: &mut TimingRecorder) -> Result<(), Error> {
        let TimingRecorder::Enabled(recorder) = recorder else {
            return Ok(());
        };
        // TODO: was taking stuff required here?
        let timings = std::mem::take(&mut recorder.timings);
        let Some(training_records) = self.timing_records_writer.as_mut() else {
            return Ok(());
        };
        let completed_rollouts = self.progress.borrow().completed_rollouts();
        let timing_record = TimingRecord {
            rollout: completed_rollouts,
            collect_ms: timings.collection.as_secs_f64() * 1000.0,
            learn_ms: timings.training.as_secs_f64() * 1000.0,
            evaluate_ms: timings.evaluation.as_secs_f64() * 1000.0,
            total_ms: recorder.training_started.elapsed().as_secs_f64() * 1000.0,
        };
        training_records.write(&timing_record)?;
        Ok(())
    }
}

/// Lifecycle hooks sharing progress with the learning hooks.
pub struct OnPolicyTrainingHooks<E: Env + 'static> {
    pub(crate) artifacts: Artifacts2,
    pub(crate) timing_recorder: TimingRecorder,
    pub(crate) progress: SharedTrainingProgress,
    pub(crate) evaluator: ScheduledEvaluator<E>,
    pub(crate) command_handler: OnPolicyCommandHandler,
    pub(crate) error: Option<Error>,
    pub(crate) reward_threshold: Option<f32>,
    pub(crate) construction: Construction,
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
        construction: Construction,
    ) -> Self {
        Self {
            artifacts: Artifacts2 {
                policy_writer: None,
                evaluation_results_writer: None,
                timing_records_writer: None,
                progress: progress.clone(),
            },
            progress,
            evaluator,
            command_handler,
            timing_recorder,
            reward_threshold: None,
            error: None,
            construction,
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
            self.artifacts.write_evaluation_results(
                result,
                actor,
                runtime.sampler.obs_normalizer(),
            )?;
            Some(result)
        } else {
            None
        };
        let timing_records = self.timing_recorder.get_timing_records();
        self.artifacts.write_timing_records2(timing_records)?;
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
                self.artifacts.write_evaluation_results(
                    result,
                    actor,
                    runtime.sampler.obs_normalizer(),
                )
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
