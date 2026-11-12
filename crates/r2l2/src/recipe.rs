//! Serializable on-policy construction recipes and algorithm selection.

use std::{fs, path::Path};

use r2l_core::{
    env::{Env, EnvBuilderType},
    error::{Error, Result},
};
use serde::{Deserialize, Serialize};

use crate::{
    A2CConfig, BackendConfig, OnPolicyBuilder, OnPolicyConfig, PPOConfig,
    builders::{BuildAgent, BuildLearner},
};

/// Selects the algorithm and its algorithm-specific settings.
#[derive(Clone, Serialize, Deserialize)]
pub enum AlgorithmConfig {
    /// Proximal policy optimization.
    PPO(PPOConfig),
    /// Advantage actor-critic.
    A2C(A2CConfig),
}

impl TryFrom<AlgorithmConfig> for PPOConfig {
    type Error = Error;

    fn try_from(value: AlgorithmConfig) -> Result<Self> {
        match value {
            AlgorithmConfig::PPO(config) => Ok(config),
            AlgorithmConfig::A2C(_) => Err(Error::invalid_parameter("algorithm", "PPO", "A2C")),
        }
    }
}

impl TryFrom<AlgorithmConfig> for A2CConfig {
    type Error = Error;

    fn try_from(value: AlgorithmConfig) -> Result<Self> {
        match value {
            AlgorithmConfig::A2C(config) => Ok(config),
            AlgorithmConfig::PPO(_) => Err(Error::invalid_parameter("algorithm", "A2C", "PPO")),
        }
    }
}

/// Serializable construction recipe, independent of runtime environment factories.
#[derive(Clone, Serialize, Deserialize)]
pub struct OnPolicyRecipe {
    /// Algorithm-specific settings.
    pub algo: AlgorithmConfig,
    /// Backend to initialize for training.
    pub backend: BackendConfig,
    /// Shared on-policy training settings.
    pub config: OnPolicyConfig,
}

impl OnPolicyRecipe {
    /// Loads a construction recipe from YAML.
    ///
    /// # Arguments
    ///
    /// * `path` - File containing the serialized recipe.
    ///
    /// # Errors
    /// Returns an error if the file cannot be read or parsed.
    pub fn try_from_path(path: impl AsRef<Path>) -> Result<Self> {
        let string = fs::read_to_string(path)?;
        let recipe: Self = yaml_serde::from_str(&string).map_err(Error::wrap)?;
        Ok(recipe)
    }

    /// Converts the recipe into a builder for the requested algorithm and backend types.
    ///
    /// # Arguments
    ///
    /// * `env_builder` - Environment factories used for training and evaluation.
    ///
    /// # Errors
    ///
    /// Returns an error if the recipe's algorithm or backend does not match the requested types.
    pub fn to_builder<
        E: Env,
        B: TryFrom<BackendConfig, Error = Error> + BuildLearner,
        A: TryFrom<AlgorithmConfig, Error = Error> + BuildAgent<B::Learner>,
    >(
        self,
        env_builder: EnvBuilderType<E>,
    ) -> Result<OnPolicyBuilder<A, B, E>> {
        let backend = B::try_from(self.backend)?;
        let algo = A::try_from(self.algo)?;
        let builder = OnPolicyBuilder::from_parts(algo, backend, self.config, env_builder);
        Ok(builder)
    }
}

impl From<PPOConfig> for AlgorithmConfig {
    fn from(config: PPOConfig) -> Self {
        Self::PPO(config)
    }
}
impl From<A2CConfig> for AlgorithmConfig {
    fn from(config: A2CConfig) -> Self {
        Self::A2C(config)
    }
}
