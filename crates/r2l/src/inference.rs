//! Loading and running a saved inference policy.

use std::path::Path;

use burn::tensor::Device as BurnDevice;
use candle_core::DType;
use candle_nn::VarBuilder;
use r2l_core::{
    ActorWrapper, env::Env, error::Error, models::Actor, rng::sample_u64, tensor::R2lTensor,
};
use r2l_distributions::learning_modules::burn_lm::BurnDistributionKind;
use r2l_distributions::learning_modules::candle_lm::CandleDistributionKind;

use crate::{
    artifacts::{BestPolicyArtifacts, TrainingArtifacts},
    normalizer::{NormalizerMode, ObsNormalizer},
    training::spec::BackendConfig,
};

/// Backend-independent actor adapted to an environment tensor type.
#[derive(Debug, Clone)]
enum InferenceActor<T: R2lTensor> {
    /// Candle-backed inference actor.
    Candle(ActorWrapper<CandleDistributionKind, T>),
    /// Burn-backed inference actor.
    Burn(Box<ActorWrapper<BurnDistributionKind, T>>),
}

impl<T: R2lTensor> Actor for InferenceActor<T> {
    type Tensor = T;

    fn action(&self, observation: Self::Tensor) -> Result<Self::Tensor, Error> {
        match self {
            Self::Candle(actor) => actor.action(observation),
            Self::Burn(actor) => actor.action(observation),
        }
    }

    fn mode_action(&self, observation: Self::Tensor) -> Result<Self::Tensor, Error> {
        match self {
            Self::Candle(actor) => actor.mode_action(observation),
            Self::Burn(actor) => actor.mode_action(observation),
        }
    }
}

/// A loaded policy that applies its saved observation preprocessing before inference.
pub struct InferencePolicy<T: R2lTensor> {
    obs_normalizer: Option<ObsNormalizer>,
    actor: InferenceActor<T>,
}

impl<T: R2lTensor> InferencePolicy<T> {
    /// Loads a policy from learned artifacts.
    ///
    /// # Arguments
    ///
    /// * `directory` - Run directory containing the training metadata and saved best policy.
    ///
    /// # Errors
    ///
    /// Returns an error if an artifact cannot be read or decoded or the configured model cannot be
    /// built.
    pub fn load(directory: impl AsRef<Path>) -> Result<Self, Error> {
        TrainingArtifacts::load(directory)?.load_best_policy()
    }

    pub(crate) fn from_artifacts(
        artifacts: &TrainingArtifacts,
        policy: BestPolicyArtifacts,
    ) -> Result<Self, Error> {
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
                    .build_candle(artifacts.description(), &var_builder)?;
                InferenceActor::Candle(ActorWrapper::new(actor))
            }
            BackendConfig::Burn(_) => {
                let actor = artifacts
                    .spec()
                    .learner_config
                    .policy_config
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

    /// Chooses an action for a raw observation.
    ///
    /// # Arguments
    ///
    /// * `observation` - Raw observation to normalize and pass to the policy.
    ///
    /// # Errors
    ///
    /// Returns an error if observation normalization or action inference fails.
    pub fn action(&self, mut observation: T) -> Result<T, Error> {
        if let Some(obs_normalizer) = &self.obs_normalizer {
            obs_normalizer.apply_tensor_in_place(&mut observation)?;
        }
        self.actor.action(observation)
    }

    /// Chooses the modal action for a raw observation.
    ///
    /// # Arguments
    ///
    /// * `observation` - Raw observation to normalize and pass to the policy.
    ///
    /// # Errors
    ///
    /// Returns an error if observation normalization or action inference fails.
    pub fn mode_action(&self, mut observation: T) -> Result<T, Error> {
        if let Some(obs_normalizer) = &self.obs_normalizer {
            obs_normalizer.apply_tensor_in_place(&mut observation)?;
        }
        self.actor.mode_action(observation)
    }
}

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
        let snapshot = self.step(action)?;
        if snapshot.terminated || snapshot.truncated {
            self.reset(sample_u64())
        } else {
            Ok(snapshot.state)
        }
    }
}

/// Stateful, single-environment inference runtime.
pub struct InferenceRunner<E: InferenceEnv> {
    inference_env: E,
    policy: InferencePolicy<E::Tensor>,
    last_observation: E::Tensor,
}

impl<E: InferenceEnv> InferenceRunner<E> {
    /// Loads an inference runtime with an initial raw observation.
    ///
    /// # Arguments
    ///
    /// * `directory` - Run directory containing the training metadata and saved best policy.
    /// * `inference_env` - External system in which the loaded policy will run.
    /// * `initial_observation` - Raw observation from which inference starts.
    ///
    /// # Errors
    ///
    /// Returns an error if an artifact cannot be read or decoded or the configured model cannot be
    /// built.
    pub fn load(
        directory: impl AsRef<Path>,
        inference_env: E,
        initial_observation: E::Tensor,
    ) -> Result<Self, Error> {
        let policy = InferencePolicy::load(directory)?;
        Ok(Self {
            inference_env,
            policy,
            last_observation: initial_observation,
        })
    }

    /// Selects the modal action and advances the external system by one step.
    ///
    /// # Errors
    ///
    /// Returns an error if action inference or the environment step fails.
    pub fn mode_step(&mut self) -> Result<E::Tensor, Error> {
        let action = self.policy.mode_action(self.last_observation.clone())?;
        let observation = self.inference_env.step(action)?;
        self.last_observation = observation.clone();
        Ok(observation)
    }

    /// Chooses an action and advances the external system by one step.
    ///
    /// # Errors
    ///
    /// Returns an error if action inference or the environment step fails.
    pub fn step(&mut self) -> Result<E::Tensor, Error> {
        let action = self.policy.action(self.last_observation.clone())?;
        let observation = self.inference_env.step(action)?;
        self.last_observation = observation.clone();
        Ok(observation)
    }
}

impl<E: Env> InferenceRunner<E> {
    /// Loads an inference runtime and resets the environment to obtain its initial observation.
    ///
    /// # Arguments
    ///
    /// * `directory` - Run directory containing the training metadata and saved best policy.
    /// * `env` - Environment in which the loaded policy will run.
    ///
    /// # Errors
    ///
    /// Returns an error if an artifact cannot be read or decoded, the configured model cannot be
    /// built, or the environment cannot be reset.
    pub fn load_from_env(directory: impl AsRef<Path>, mut env: E) -> Result<Self, Error> {
        let policy = InferencePolicy::load(directory)?;
        let initial_observation = env.reset(sample_u64())?;
        Ok(Self {
            inference_env: env,
            policy,
            last_observation: initial_observation,
        })
    }

    /// Resets the environment and its current policy observation.
    ///
    /// # Errors
    ///
    /// Returns an error if the environment cannot be reset.
    pub fn reset(&mut self) -> Result<(), Error> {
        self.last_observation = self.inference_env.reset(sample_u64())?;
        Ok(())
    }

    /// Runs the environment to completion and then resets it.
    ///
    /// # Errors
    ///
    /// Returns an error if action inference, an environment step, or the final reset fails.
    pub fn run_episode(&mut self) -> Result<(), Error> {
        loop {
            let action = self.policy.action(self.last_observation.clone())?;
            let snapshot = <E as Env>::step(&mut self.inference_env, action)?;
            self.last_observation = snapshot.state;
            if snapshot.terminated || snapshot.truncated {
                break;
            }
        }
        self.reset()
    }

    /// Runs the environment to completion using modal actions only and then resets it.
    ///
    /// # Errors
    ///
    /// Returns an error if action inference, an environment step, or the final reset fails.
    pub fn mode_run_episode(&mut self) -> Result<(), Error> {
        loop {
            let action = self.policy.mode_action(self.last_observation.clone())?;
            let snapshot = <E as Env>::step(&mut self.inference_env, action)?;
            self.last_observation = snapshot.state;
            if snapshot.terminated || snapshot.truncated {
                break;
            }
        }
        self.reset()
    }
}
