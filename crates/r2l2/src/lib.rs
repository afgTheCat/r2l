//! Isolated prototype of connected training assemblies and explicit checkpoints.

#![warn(missing_docs)]
#![warn(unreachable_pub)]

pub use r2l_core::on_policy::algorithm::{
    OnPolicyAlgorithm, OnPolicyAlgorithmHooks, OnPolicyRuntime, Sampler,
};
pub mod backend;
/// Algorithm and network builders.
pub mod builders;
mod constants;
mod csv_artifact;
mod hooks;
mod inference;
pub mod normalizer;
mod recipe;
mod sampler;
mod snapshot;
mod utils;

pub use backend::{BackendConfig, BurnBackend, BurnBackendConfig, CandleDevice};
pub use builders::{
    A2CBuilder, A2CBurn, A2CCandle, A2CConfig, AdamWConfig, GradientClippingConfig,
    LearningRateSchedule, ObsNormalizerConfig, OnPolicyBuilder, OnPolicyConfig, OptimizerConfig,
    PPOBuilder, PPOBurn, PPOCandle, PPOConfig, RewardNormalizerConfig, TrainingArtifactsConfig,
};
pub use hooks::learning::stats::{A2CMinibatchStats, A2CRolloutStats};
pub use hooks::learning::stats::{PPOMinibatchStats, PPORolloutStats};
pub use hooks::learning::{
    A2CLearningHook, A2CSettings, ClipRangeSchedule, LearningHook, PPOLearningHook, PPOSettings,
};
pub use hooks::on_policy::{
    OnPolicyHooks, OnPolicyTrainingHooks,
    commands::{OnPolicyControlEndpoint, OnPolicyControlHandle},
    evaluation::EvaluationSettings,
};
pub use hooks::progress::{SharedTrainingProgress, TrainingLimit, TrainingProgress};
/// Built-in rollout sampler used by training assemblies.
pub type OnPolicySampler<E> = sampler::RolloutSampler<E>;
pub use inference::{InferenceEnv, InferencePolicy, InferenceRunner};
pub use r2l_core::error::{self, Error};
pub use r2l_core::{
    Shape,
    env::{Env, EnvBuilder, EnvBuilderType, EnvDescription, Snapshot, Space},
    models::ActivationFunction,
    tensor::VecTensor,
};
pub use r2l_distributions::distributions::sde::SdeConfig;
#[cfg(feature = "gym")]
pub use r2l_gym::{GymEnv, GymEnvBuilder};
pub use recipe::{AlgorithmConfig, OnPolicyRecipe};
pub use sampler::{RolloutMode, SamplerExecutionMode};
pub use snapshot::Checkpoint;
mod training;
pub use training::{Training, TrainingAlgorithm};
