//! Serializable task definitions shared by the benchmark scheduler and worker.

use std::num::NonZeroUsize;

use r2l::{
    BackendConfig, EnvBuilderType, GymEnvBuilder, OnPolicyBuilder, OnPolicyRecipe, PPOConfig,
    error::Result,
};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub struct R2lTask {
    pub recipe: OnPolicyRecipe<PPOConfig, BackendConfig>,
    pub env_name: String,
    pub n_envs: NonZeroUsize,
}

impl R2lTask {
    pub fn execute(self) -> Result<()> {
        let env_builder =
            EnvBuilderType::homogeneous(GymEnvBuilder::new(&self.env_name), self.n_envs.get())?;
        match self.recipe.backend {
            BackendConfig::Burn(backend) => {
                OnPolicyBuilder::from_recipe(self.recipe.with_backend(backend), env_builder)
                    .build()?
                    .train()
            }
            BackendConfig::Candle(backend) => {
                OnPolicyBuilder::from_recipe(self.recipe.with_backend(backend), env_builder)
                    .build()?
                    .train()
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
pub enum BenchmarkTask {
    R2l(Box<R2lTask>),
    Sb3 { env_name: String },
}
