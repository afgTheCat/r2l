//! Sketch of ownership before construction, during training, and at a checkpoint.
pub mod resources;
pub mod training_specs;

use std::num::NonZeroUsize;

use r2l_core::{
    env::{Env, EnvBuilderType},
    error::Error,
};
use training_specs::AlgorithmSpec;

use crate::{builders2::resources::TrainingProgress, sampler::RolloutSampler};

struct OnPolicyBuilder<E: Env + 'static> {
    spec: AlgorithmSpec,
    env_builder: EnvBuilderType<E>,
}

impl<E: Env + 'static> OnPolicyBuilder<E> {
    fn build(self) -> Result<(), Error> {
        let n_envs = self.env_builder.num_envs();
        let description = self.env_builder.env_description()?;
        let observation_shape = description.observation_shape();
        let training_progress = TrainingProgress::shared(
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
            obs_normalizer,
            reward_normalizer,
        );
        Ok(())
    }
}
