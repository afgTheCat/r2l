use r2l_core::buffers::TrajectoryBatch;
use r2l_core::on_policy::algorithm::{Agent, OnPolicyAlgorithmHooks, OnPolicyRuntime};

use crate::artifacts::ArtifactsWriter;
pub(crate) mod commands;
pub(crate) mod evaluation;
pub(crate) mod reporter;
pub(crate) mod timing;

use r2l_core::{HookResult, env::Env, error::Error, models::ToSafetensors};

use self::{
    commands::{OnPolicyCommandHandler, OnPolicyControlEndpoint},
    evaluation::ScheduledEvaluator,
    reporter::TrainingReporter,
    timing::TimingRecorder,
};
use super::progress::SharedTrainingState;
use crate::sampler::RolloutSampler;
use crate::training::checkpoint::CheckpointAgent;

macro_rules! try_or_break {
    ($hooks:expr, $result:expr) => {
        match $result {
            Ok(value) => value,
            Err(error) => return $hooks.break_with_error(error),
        }
    };
}

/// Lifecycle hooks sharing progress with the learning hooks.
pub struct OnPolicyTrainingHooks<E: Env + 'static> {
    pub(crate) artifacts: ArtifactsWriter,
    pub(crate) reporter: Option<TrainingReporter>,
    timer: Option<TimingRecorder>,
    pub(crate) state: SharedTrainingState,
    pub(crate) evaluator: ScheduledEvaluator<E>,
    pub(crate) command_handler: OnPolicyCommandHandler,
    pub(crate) error: Option<Error>,
    pub(crate) reward_threshold: Option<f32>,
}

impl<E: Env> OnPolicyTrainingHooks<E> {
    pub(crate) fn new(
        state: SharedTrainingState,
        evaluator: ScheduledEvaluator<E>,
        command_handler: OnPolicyCommandHandler,
        reporter: Option<TrainingReporter>,
        collect_timings: bool,
        artifacts: ArtifactsWriter,
        reward_threshold: Option<f32>,
    ) -> Self {
        Self {
            artifacts,
            state,
            evaluator,
            command_handler,
            timer: (reporter.is_some() && collect_timings).then(TimingRecorder::new),
            reporter,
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

    fn post_training_hook_inner<A: Agent<Actor: ToSafetensors> + CheckpointAgent>(
        &mut self,
        runtime: &mut OnPolicyRuntime<A, RolloutSampler<E>>,
    ) -> Result<HookResult, Error> {
        if let Some(timer) = &mut self.timer {
            timer.finish_learning();
        }
        let mut state = self.state.borrow_mut();
        let command = self.command_handler.process_pending(runtime)?;
        let mut outcome = state.progress.progress_result().and(command);
        let stopping = matches!(outcome, HookResult::Break);
        let evaluation = if let Some(evaluator) = self.evaluator.due(&state.progress, stopping) {
            if let Some(timer) = &mut self.timer {
                timer.start_phase();
            }
            let actor = runtime.actor();
            let result = evaluator.evaluate(actor.clone())?;
            if let Some(timer) = &mut self.timer {
                timer.finish_evaluation();
            }
            state.progress.increase_evaluations();
            self.artifacts.write_best_policy(
                result.average_reward,
                actor,
                runtime.sampler.obs_normalizer(),
            )?;
            if self
                .reward_threshold
                .is_some_and(|threshold| result.average_reward >= threshold)
            {
                outcome = HookResult::Break;
            }
            Some(result)
        } else {
            None
        };
        if let Some(reporter) = &self.reporter {
            let timing = self.timer.as_ref().map(TimingRecorder::record);
            reporter.report(&mut state, evaluation, timing, &mut self.artifacts)?;
        }
        self.artifacts.write_checkpoint(
            runtime.agent.learner(),
            &state.progress,
            &runtime.sampler,
        )?;
        if let Some(timer) = &mut self.timer {
            timer.start_phase();
        }
        Ok(outcome)
    }
}

impl<A: Agent<Actor: ToSafetensors> + CheckpointAgent, E: Env>
    OnPolicyAlgorithmHooks<A, RolloutSampler<E>> for OnPolicyTrainingHooks<E>
{
    fn init_hook(&mut self, _runtime: &mut OnPolicyRuntime<A, RolloutSampler<E>>) -> HookResult {
        if let Some(timer) = &mut self.timer {
            *timer = TimingRecorder::new();
        }
        self.state.borrow().progress.progress_result()
    }

    fn post_rollout_hook(
        &mut self,
        runtime: &mut OnPolicyRuntime<A, RolloutSampler<E>>,
    ) -> HookResult {
        if let Some(timer) = &mut self.timer {
            timer.finish_collection();
        }
        let steps_taken = {
            let batches = runtime.trajectory_containers();
            if let Some(reporter) = &mut self.reporter {
                reporter.update_average_reward(batches.as_ref());
            }
            batches.as_ref().iter().map(TrajectoryBatch::len).sum()
        };
        self.state
            .borrow_mut()
            .progress
            .update_rollout_progress(steps_taken);
        let command_result = try_or_break!(self, self.command_handler.process_pending(runtime));
        if let Some(timer) = &mut self.timer {
            timer.start_phase();
        }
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
        _runtime: &mut OnPolicyRuntime<A, RolloutSampler<E>>,
    ) -> Result<(), Error> {
        let notification_result = self.command_handler.notify_stopped();
        self.error.take().map_or(notification_result, Err)
    }
}

/// Training lifecycle hooks using the standard on-policy sampler.
pub type OnPolicyHooks<E> = OnPolicyTrainingHooks<E>;
