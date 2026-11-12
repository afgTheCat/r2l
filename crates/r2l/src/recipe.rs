//! Serializable on-policy construction recipes and algorithm selection.

use std::{fs, path::Path};

use r2l_core::{
    env::{Env, EnvBuilderType},
    error::{Error, Result},
    models::ToSafetensors,
    on_policy::algorithm::{Agent, OnPolicyAlgorithm, OnPolicyRuntime},
};
use serde::{Deserialize, Serialize};

use crate::{
    A2CConfig, BackendConfig, OnPolicyBuilder, OnPolicyConfig, OnPolicyHooks,
    OnPolicyTrainingHooks, PPOConfig,
    builders::{BuildAgent, BuildLearner},
};

/// Selects the algorithm and its algorithm-specific settings.
#[derive(Serialize, Deserialize)]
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
#[derive(Serialize, Deserialize)]
pub struct OnPolicyRecipe {
    /// Algorithm-specific settings.
    pub algo: AlgorithmConfig,
    /// Backend to initialize for training.
    pub backend: BackendConfig,
    /// Shared on-policy training settings.
    pub config: OnPolicyConfig,
}

// the issue is that we dont have something that is less generic thatn Agent, but still has
// PPO nad stuff. we have:
// OnPolicyAlgorithm<OnPolicyTrainingHooks<PPO<PolicyValueLearner<DistributionKind<Mlp, Tensor>>, LearningHook<PPOSettings>>, RolloutSampler<SamplerHook<GymEnv>>, GymEnv>>
//
// OnPolicyAlgorithm: can be merged
// OnPolicyTrainingHooks: can be merged
// PPO: needed
// PolicyValueLearner: actually needed, this one is backend specific
// DistributionKind: no reason to have it standalone
// Mlp: probably no reason
// Tensor probably no reason
// LearningHook<PPOSettings>: no reason at all

impl OnPolicyRecipe {
    // This is a difficult construction. Not a whole lot of good solutions here
    // basically the problem is that we need to constrain some stuff.
    pub fn try_from_algo<A: Agent<Actor: ToSafetensors>, E: Env>(
        algo: OnPolicyAlgorithm<A, crate::OnPolicySampler<E>, OnPolicyHooks<A, E>>,
    ) {
        let OnPolicyAlgorithm { runtime, hooks } = algo;
        let OnPolicyRuntime { agent, sampler } = runtime;
        let OnPolicyTrainingHooks {
            timing_recorder,
            progress,
            evaluator,
            command_handler,
            error,
            ..
        } = hooks;
        todo!()
    }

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
