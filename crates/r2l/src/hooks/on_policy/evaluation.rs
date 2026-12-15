use std::num::NonZeroUsize;

use r2l_core::ModeActorWrapper;
use r2l_core::on_policy::algorithm::Sampler;
use r2l_core::tensor::R2lTensor;
use r2l_core::{
    buffers::{TrajectoryBatch, buffer::TrajectoryView},
    env::Env,
    error::Result,
    models::Actor,
};
use serde::{Deserialize, Serialize};

use crate::{OnPolicySampler, TrainingProgress};

/// Episode statistics from evaluating the updated policy.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct EvaluationResult {
    /// Mean episode reward across evaluation environments.
    pub average_reward: f32,
    /// Number of completed evaluation episodes.
    pub num_episodes: NonZeroUsize,
}

impl EvaluationResult {
    pub(crate) fn from_trajectory_views<'a, T: R2lTensor>(
        trajectories: impl AsRef<[TrajectoryView<'a, T>]>,
    ) -> Self {
        let total_reward = trajectories
            .as_ref()
            .iter()
            .map(|trajectory| trajectory.rewards().iter().sum::<f32>())
            .sum();
        let num_episodes: usize = trajectories
            .as_ref()
            .iter()
            .map(TrajectoryView::episode_terminations)
            .sum();
        EvaluationResult::new(total_reward, num_episodes)
    }

    pub(crate) fn new(total_reward: f32, num_episodes: usize) -> Self {
        let num_episodes = NonZeroUsize::new(num_episodes).expect("Results cannot be empty");
        Self {
            average_reward: total_reward / num_episodes.get() as f32,
            num_episodes,
        }
    }
}

pub(crate) struct BestPolicyEvaluator<E: Env + 'static> {
    sampler: OnPolicySampler<E>,
}

impl<E: Env> BestPolicyEvaluator<E> {
    pub(crate) fn new(sampler: OnPolicySampler<E>) -> Self {
        Self { sampler }
    }

    fn collect_rollouts<A: Actor<Tensor = E::Tensor> + Clone>(
        &mut self,
        actor: A,
    ) -> Result<EvaluationResult> {
        self.sampler.reset_all_envs()?;
        self.sampler.collect_rollouts(actor)?;
        let trajectories = self.sampler.trajectory_views();
        Ok(EvaluationResult::from_trajectory_views(trajectories))
    }

    pub(super) fn evaluate<A: Actor + Clone>(&mut self, actor: A) -> Result<EvaluationResult> {
        self.collect_rollouts(ModeActorWrapper::new(actor))
    }
}

/// Configures how policies are evaluated during training.
pub(crate) enum ScheduledEvaluator<E: Env + 'static> {
    Disabled,
    Enabled {
        evaluator: Box<BestPolicyEvaluator<E>>,
        rollouts_per_evaluation: NonZeroUsize,
    },
}

impl<E: Env> ScheduledEvaluator<E> {
    pub(crate) fn disabled() -> Self {
        Self::Disabled
    }

    /// Creates an evaluator scheduled using shared training progress.
    ///
    /// # Arguments
    ///
    /// * `evaluator` - Evaluates the updated policy.
    /// * `rollouts_per_evaluation` - Number of training rollouts between evaluations.
    pub(crate) fn new(
        evaluator: BestPolicyEvaluator<E>,
        rollouts_per_evaluation: NonZeroUsize,
    ) -> Self {
        Self::Enabled {
            evaluator: Box::new(evaluator),
            rollouts_per_evaluation,
        }
    }

    pub(super) fn due(
        &mut self,
        progress: &TrainingProgress,
        stopping: bool,
    ) -> Option<&mut BestPolicyEvaluator<E>> {
        let Self::Enabled {
            evaluator,
            rollouts_per_evaluation,
        } = self
        else {
            return None;
        };
        // Include the fallback evaluation in the last completed update for short runs.
        let scheduled = progress
            .completed_rollouts()
            .is_multiple_of(rollouts_per_evaluation.get());
        (scheduled || (stopping && progress.n_evaluations() == 0)).then_some(evaluator)
    }
}
