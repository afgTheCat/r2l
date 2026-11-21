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

use crate::{OnPolicySampler, hooks::progress::SharedTrainingProgress};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct EvaluationResult {
    average_reward: f32,
    #[serde(rename = "total_episodes")]
    num_episodes: NonZeroUsize,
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

    pub(crate) fn avg_reward(&self) -> f32 {
        self.average_reward
    }
}

// TODO: we can probably remove this
pub(crate) struct BestPolicyEvaluator<E: Env + 'static> {
    sampler: OnPolicySampler<E>,
}

impl<E: Env> BestPolicyEvaluator<E> {
    pub(crate) fn new(sampler: OnPolicySampler<E>) -> Result<Self> {
        Ok(Self { sampler })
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
        progress: SharedTrainingProgress,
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
    /// * `evaluator` - Evaluates and tracks the best policy.
    /// * `rollouts_per_evaluation` - Number of training rollouts between evaluations.
    /// * `progress` - Training progress used to determine when evaluation is due.
    /// * `avg_reward_threshold` - Stop when the average episode reward reaches this value, or
    ///   `None` to evaluate without a reward-based stop condition.
    pub(crate) fn new(
        evaluator: BestPolicyEvaluator<E>,
        rollouts_per_evaluation: NonZeroUsize,
        progress: SharedTrainingProgress,
    ) -> Self {
        Self::Enabled {
            evaluator: Box::new(evaluator),
            rollouts_per_evaluation,
            progress,
        }
    }

    pub(super) fn due(&mut self) -> Option<&mut BestPolicyEvaluator<E>> {
        let Self::Enabled {
            evaluator,
            rollouts_per_evaluation,
            progress,
            ..
        } = self
        else {
            return None;
        };
        progress
            .borrow()
            .completed_rollouts()
            .is_multiple_of(rollouts_per_evaluation.get())
            .then_some(evaluator)
    }

    // TODO: this does not serve the original pourposes anymore.
    pub(super) fn final_evaluation(&mut self) -> Option<&mut BestPolicyEvaluator<E>> {
        let Self::Enabled {
            evaluator,
            progress,
            ..
        } = self
        else {
            return None;
        };
        (progress.borrow().n_evaluations() == 0).then_some(evaluator)
    }
}
