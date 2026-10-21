//! Serializable task definitions shared by the benchmark scheduler and worker.

use std::num::NonZeroUsize;

use r2l::{
    AlgorithmConfig, BackendConfig, BurnBackendConfig, CandleDevice, EnvBuilderType, GymEnvBuilder,
    OnPolicyBuilder, OnPolicyRecipe, PPOConfig, error::Result,
};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub struct R2lTask {
    pub recipe: OnPolicyRecipe,
    pub env_name: String,
    pub n_envs: NonZeroUsize,
}

impl R2lTask {
    /// Builds and trains a PPO benchmark task.
    ///
    /// # Errors
    ///
    /// Returns an error if environment setup, builder conversion, or training fails.
    ///
    /// # Panics
    ///
    /// Panics for A2C recipes, which the benchmark scheduler does not produce.
    pub fn execute(self) -> Result<()> {
        let env_builder =
            EnvBuilderType::homogeneous(GymEnvBuilder::new(&self.env_name), self.n_envs.get())?;
        match (&self.recipe.algo, &self.recipe.backend) {
            (AlgorithmConfig::PPO(_), BackendConfig::Candle(_)) => {
                let builder: OnPolicyBuilder<PPOConfig, CandleDevice, _> =
                    self.recipe.to_builder(env_builder)?;
                builder.build()?.train()
            }
            (AlgorithmConfig::PPO(_), BackendConfig::Burn(_)) => {
                let builder: OnPolicyBuilder<PPOConfig, BurnBackendConfig, _> =
                    self.recipe.to_builder(env_builder)?;
                builder.build()?.train()
            }
            (AlgorithmConfig::A2C(_), _) => {
                unreachable!("benchmark execution supports only PPO; A2C tasks are not supported")
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
pub enum BenchmarkTask {
    R2l(Box<R2lTask>),
    Sb3 { env_name: String },
}
