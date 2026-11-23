use burn::tensor::Device as BurnDevice;
use candle_core::DType;
use candle_nn::VarBuilder;
use r2l_core::{ActorWrapper, env::Env, error::Error, rng::sample_u64, tensor::R2lTensor};
use r2l_distributions::learning_modules::burn_lm::BurnDistributionKind;
use r2l_distributions::learning_modules::candle_lm::CandleDistributionKind;

use crate::{
    normalizer::{NormalizerMode, ObsNormalizer},
    training2::{artifacts::TrainingArtifacts, spec::BackendConfig},
};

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

impl<T: R2lTensor> InferencePolicy<T> {
    fn from_artifacts(mut artifacts: TrainingArtifacts) -> Result<Self, Error> {
        let policy = artifacts
            .best_policy
            .take()
            .ok_or_else(|| Error::invalid_state("load inference policy", "no best policy saved"))?;
        let obs_normalizer = policy
            .normalizer_snapshot
            .map(|n| n.into_normalizer())
            .transpose()?
            .map(|n| n.with_mode(NormalizerMode::ReadOnly));
        let actor_bytes = policy.safetensor;
        let actor = match artifacts.spec().backend {
            BackendConfig::Candle(device) => {
                let device = device.build()?;
                let var_builder =
                    VarBuilder::from_buffered_safetensors(actor_bytes, DType::F32, &device)?;
                let actor = artifacts
                    .spec()
                    .learner_config
                    .policy_config
                    .to_legacy()
                    .build_candle(artifacts.description(), &var_builder)?;
                InferenceActor::Candle(ActorWrapper::new(actor))
            }
            BackendConfig::Burn(burn) => {
                let actor = artifacts
                    .spec()
                    .learner_config
                    .policy_config
                    .to_legacy()
                    .build_burn(artifacts.description(), &BurnDevice::flex())?
                    .load_from_bytes(actor_bytes)
                    .map_err(Error::wrap)?;
                InferenceActor::Burn(Box::new(ActorWrapper::new(actor)))
            }
        };
        Ok(Self {
            obs_normalizer,
            actor,
        })
    }
}

struct InferenceRunner<E: InferenceEnv> {
    inference_env: E,
    policy: InferencePolicy<E::Tensor>,
    last_observation: E::Tensor,
}

impl<E: Env> InferenceRunner<E> {
    fn load_from_env(artifacts: TrainingArtifacts, mut env: E) -> Result<Self, Error> {
        let policy = InferencePolicy::from_artifacts(artifacts)?;
        let initial_observation = env.reset(sample_u64())?;
        Ok(Self {
            inference_env: env,
            policy,
            last_observation: initial_observation,
        })
    }
}
