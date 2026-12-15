//! Construction and execution of on-policy training runs.

pub mod builder;
pub(crate) mod checkpoint;
mod resources;
pub mod spec;

use r2l_agents::on_policy_algorithms::{a2c::A2C, ppo::PPO};
use r2l_core::{
    env::Env,
    error::Error,
    models::ToSafetensors,
    on_policy::algorithm::{Agent, OnPolicyAlgorithm, OnPolicyAlgorithmHooks},
};
use r2l_distributions::learning_modules::{
    burn_lm::PolicyValueLearner as BurnPolicyValueLearner,
    candle_lm::PolicyValueLearner as CandlePolicyValueLearner,
};
use spec::AlgorithmSpec;

use crate::{A2CLearningHook, OnPolicyTrainingHooks, PPOLearningHook, sampler::RolloutSampler};

/// PPO agent produced by a Candle-backed algorithm builder.
pub type PPOCandle = PPO<CandlePolicyValueLearner, PPOLearningHook>;
/// PPO agent produced by a Burn-backed algorithm builder.
pub type PPOBurn = PPO<BurnPolicyValueLearner, PPOLearningHook>;
/// A2C agent produced by a Candle-backed algorithm builder.
pub type A2CCandle = A2C<CandlePolicyValueLearner, A2CLearningHook>;
/// A2C agent produced by a Burn-backed algorithm builder.
pub type A2CBurn = A2C<BurnPolicyValueLearner, A2CLearningHook>;

/// A configured on-policy algorithm and its construction specification.
pub struct Training<E: Env + 'static, A: Agent<Actor: ToSafetensors>>
where
    OnPolicyTrainingHooks<E>: OnPolicyAlgorithmHooks<A, RolloutSampler<E>>,
{
    spec: AlgorithmSpec,
    algorithm: OnPolicyAlgorithm<A, RolloutSampler<E>, OnPolicyTrainingHooks<E>>,
}

impl<E: Env, A: Agent<Actor: ToSafetensors>> Training<E, A>
where
    OnPolicyTrainingHooks<E>: OnPolicyAlgorithmHooks<A, RolloutSampler<E>>,
{
    /// Original specification of this run.
    pub fn spec(&self) -> &AlgorithmSpec {
        &self.spec
    }

    /// Current progress, including counters restored from a checkpoint.
    pub fn progress(&self) -> std::cell::Ref<'_, crate::TrainingProgress> {
        std::cell::Ref::map(self.algorithm.hooks.state.borrow(), |state| &state.progress)
    }

    /// Runs the algorithm until training stops.
    ///
    /// # Errors
    ///
    /// Returns an error if rollout collection, a learning update, or a training hook fails.
    pub fn train(&mut self) -> Result<(), Error> {
        self.algorithm.train()
    }

    /// Returns the sampler used to collect training rollouts.
    pub fn sampler(&self) -> &RolloutSampler<E> {
        &self.algorithm.runtime.sampler
    }
}
