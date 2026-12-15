//! Serializable task definitions shared by the benchmark scheduler and worker.

use std::{num::NonZeroUsize, path::PathBuf};

use r2l::{
    AlgorithmSpec, BackendConfig, EnvBuilderType, GymEnvBuilder, OnPolicyBuilder,
    TrainingArtifactsConfig,
    error::Result,
    training::builder::{BurnPPO, CandlePPO},
};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub struct R2lTask {
    pub spec: AlgorithmSpec,
    pub env_name: String,
    pub n_envs: NonZeroUsize,
    pub output_dir: PathBuf,
}

impl R2lTask {
    /// Builds and trains the specified PPO benchmark.
    ///
    /// # Errors
    ///
    /// Returns an error if setup or training fails.
    pub fn execute(self) -> Result<()> {
        let envs =
            EnvBuilderType::homogeneous(GymEnvBuilder::new(&self.env_name), self.n_envs.get())?;
        if let Some(parent) = self.output_dir.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let outputs = TrainingArtifactsConfig::new(self.output_dir);
        match self.spec.backend {
            BackendConfig::Burn(_) => OnPolicyBuilder::<_, BurnPPO>::from_spec(self.spec, envs)?
                .with_training_artifacts(outputs)
                .build()?
                .train(),
            BackendConfig::Candle(_) => {
                OnPolicyBuilder::<_, CandlePPO>::from_spec(self.spec, envs)?
                    .with_training_artifacts(outputs)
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
