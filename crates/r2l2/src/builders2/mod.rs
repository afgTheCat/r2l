//! Sketch of ownership before construction, during training, and at a checkpoint.
pub mod resources;
pub mod training_specs;

use std::num::NonZeroUsize;

use r2l_core::{
    env::{Env, EnvBuilderType},
    error::Error,
};
use training_specs::AlgorithmSpec;

use crate::{
    RolloutMode,
    builders2::resources::{
        Resources, SharedTrainingProgress, TrainingProgress, shared_progress_to_legacy,
    },
    hooks::on_policy::evaluation::{BestPolicyEvaluator, ScheduledEvaluator},
    normalizer::{ObsNormalizer, RewardNormalizer},
    sampler::RolloutSampler,
};

struct OnPolicyBuilder<E: Env + 'static> {
    spec: AlgorithmSpec,
    env_builder: EnvBuilderType<E>,
    resources: Resources,
}

impl<E: Env + 'static> OnPolicyBuilder<E> {
    fn build_evaluator(
        &self,
        obs_normalizer: Option<ObsNormalizer>,
        reward_normalizer: Option<RewardNormalizer>,
        progress: SharedTrainingProgress,
    ) -> Result<ScheduledEvaluator<E>, Error> {
        if self.spec.avg_reward_threshold.is_some() || self.resources.needs_evaluator() {
            let evaluation_settings = self.spec.evaluation_settings.clone().unwrap_or_default();
            let sampler = RolloutSampler::new(
                self.env_builder.clone(),
                evaluation_settings.evaluation_execution_mode,
                RolloutMode::episode_bound(evaluation_settings.episodes_per_evaluation.into()),
                obs_normalizer,
                reward_normalizer,
            )?;
            let evaluator = BestPolicyEvaluator::new(sampler)?;
            let progress = shared_progress_to_legacy(progress);
            let evaluator = ScheduledEvaluator::new(
                evaluator,
                evaluation_settings.rollouts_per_evaluation,
                progress,
            );
            Ok(evaluator)
        } else {
            Ok(ScheduledEvaluator::disabled())
        }
    }

    fn build(self) -> Result<(), Error> {
        let n_envs = self.env_builder.num_envs();
        let description = self.env_builder.env_description()?;
        let observation_shape = description.observation_shape();
        let progress = TrainingProgress::shared(
            self.spec.on_policy_learning_limit,
            self.spec.sampler_rollout_mode.clone(),
            NonZeroUsize::new(n_envs).unwrap(),
        );
        let obs_normalizer = self.spec.obs_normalizer_config.build(observation_shape);
        let reward_normalizer = self
            .spec
            .reward_normalizer_config
            .build(NonZeroUsize::new(n_envs).unwrap());
        let sampler = RolloutSampler::new(
            self.env_builder.clone(),
            self.spec.sampler_execution_mode,
            self.spec.sampler_rollout_mode.to_legacy_mode(),
            obs_normalizer.clone(),
            reward_normalizer.clone(),
        )?;
        let evaluator = self.build_evaluator(obs_normalizer, reward_normalizer, progress);
        Ok(())
    }
}
