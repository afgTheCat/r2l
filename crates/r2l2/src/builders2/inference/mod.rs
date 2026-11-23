use std::path::{Path, PathBuf};

use burn::tensor::Device as BurnDevice;
use candle_core::DType;
use candle_nn::VarBuilder;
use r2l_core::{
    ActorWrapper,
    env::{Env, EnvDescription},
    error::{BoxedError, BrokenArtifact, Error},
    models::Actor,
    rng::sample_u64,
    tensor::{R2lTensor, VecTensor},
};
use r2l_distributions::learning_modules::burn_lm::BurnDistributionKind;
use r2l_distributions::learning_modules::candle_lm::CandleDistributionKind;
use serde::{Deserialize, Serialize};

use crate::normalizer::ObsNormalizer;

/// External system that accepts policy actions and returns subsequent observations.
pub trait InferenceEnv {
    /// Tensor type used for observations and actions.
    type Tensor: R2lTensor;

    /// Applies an action and returns the subsequent raw observation.
    ///
    /// # Arguments
    ///
    /// * `action` - Action to apply to the external system.
    ///
    /// # Errors
    ///
    /// Returns an error if the action cannot be applied or the observation cannot be obtained.
    fn step(&mut self, action: Self::Tensor) -> Result<Self::Tensor, Error>;
}

impl<E: Env> InferenceEnv for E {
    type Tensor = E::Tensor;

    fn step(&mut self, action: Self::Tensor) -> Result<Self::Tensor, Error> {
        Ok(self.step(action)?.state)
    }
}

#[derive(Debug, Clone)]
enum InferenceActor<T: R2lTensor> {
    /// Candle-backed inference actor.
    Candle(ActorWrapper<CandleDistributionKind, T>),
    /// Burn-backed inference actor.
    Burn(Box<ActorWrapper<BurnDistributionKind, T>>),
}

pub struct InferencePolicy<T: R2lTensor> {
    obs_normalizer: Option<ObsNormalizer>,
    actor: InferenceActor<T>,
}

struct InferenceRunner<E: InferenceEnv> {
    inference_env: E,
    policy: InferencePolicy<E::Tensor>,
    last_observation: E::Tensor,
}

impl<E: InferenceEnv> InferenceRunner<E> {
    fn load(directory: impl AsRef<Path>) {}
}
