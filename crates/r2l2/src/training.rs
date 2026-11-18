//! Assembly of the built-in agent, sampler, and lifecycle hooks.

use std::path::Path;

use r2l_core::on_policy::algorithm::{Agent, OnPolicyAlgorithm};
use r2l_core::{
    env::{Env, EnvDescription},
    error::Result,
    models::ToSafetensors,
    tensor::VecTensor,
};

use crate::{Checkpoint, OnPolicyHooks, OnPolicyRecipe, OnPolicySampler, PPOBurn};

/// Construction information retained through execution without runtime introspection.
/// Initialization seeds are removed when the builder creates this value.
#[derive(Clone)]
pub(crate) struct Construction {
    pub recipe: OnPolicyRecipe,
    pub n_envs: usize,
    pub description: EnvDescription<VecTensor>,
}

/// Connected components of a built-in training run.
///
/// Builders and checkpoint restoration both produce this type. Fields are private
/// so normal use cannot replace a component and disconnect its shared state.
/// Backend and policy details remain within `A`; the lifecycle hooks depend only on `E`.
pub struct Training<A: Agent, E: Env + 'static> {
    pub(crate) agent: A,
    pub(crate) sampler: OnPolicySampler<E>,
    pub(crate) hooks: OnPolicyHooks<E>,
}

/// Execution type obtained by consuming a training assembly.
pub type TrainingAlgorithm<A, E> = OnPolicyAlgorithm<A, OnPolicySampler<E>, OnPolicyHooks<E>>;

impl<A: Agent<Actor: ToSafetensors>, E: Env> Training<A, E> {
    pub(crate) fn new(agent: A, sampler: OnPolicySampler<E>, hooks: OnPolicyHooks<E>) -> Self {
        Self {
            agent,
            sampler,
            hooks,
        }
    }

    /// Borrows the assembled agent.
    pub fn agent(&self) -> &A {
        &self.agent
    }

    /// Borrows the assembled training sampler.
    pub fn sampler(&self) -> &OnPolicySampler<E> {
        &self.sampler
    }

    /// Borrows the assembled lifecycle hooks.
    pub fn hooks(&self) -> &OnPolicyHooks<E> {
        &self.hooks
    }

    /// Borrows the retained construction recipe, with the initialization seed removed.
    pub fn recipe(&self) -> &OnPolicyRecipe {
        &self.hooks.construction.recipe
    }

    /// Consumes the assembly into the core execution loop without rebuilding any component.
    pub fn into_algorithm(self) -> TrainingAlgorithm<A, E> {
        OnPolicyAlgorithm::new(self.agent, self.sampler, self.hooks)
    }

    /// Recovers an assembly after execution without rebuilding or cloning its components.
    ///
    /// # Arguments
    ///
    /// * `algorithm` - An algorithm produced by `into_algorithm`, with its component
    ///   wiring and construction settings intact. Pause between completed iterations.
    pub fn from_algorithm(algorithm: TrainingAlgorithm<A, E>) -> Self {
        let (agent, sampler, hooks) = algorithm.into_parts();
        Self::new(agent, sampler, hooks)
    }
}

impl<E: Env> Training<PPOBurn, E> {
    /// Saves a resumable Burn PPO checkpoint from the connected assembly.
    ///
    /// # Arguments
    ///
    /// * `directory` - New checkpoint directory; its parent must already exist.
    ///
    /// # Errors
    /// Returns an error if the destination exists, state is incompatible, or writing fails.
    pub fn save_checkpoint(&self, directory: impl AsRef<Path>) -> Result<()> {
        Checkpoint::new(directory.as_ref()).save(self)
    }
}

#[cfg(test)]
mod tests;
