//! On-policy reinforcement learning with Candle and Burn.

#![warn(missing_docs)]
#![warn(unreachable_pub)]

pub use r2l_core::on_policy::algorithm::{
    OnPolicyAlgorithm, OnPolicyAlgorithmHooks, OnPolicyRuntime, Sampler,
};
pub mod artifacts;
pub mod backend;
mod constants;
mod csv_artifact;
mod hooks;
pub mod inference;
pub mod networks;
pub mod normalizer;
mod optimizer;
mod sampler;
pub mod training;

pub use artifacts::{ArtifactSettings, TrainingArtifacts, TrainingArtifactsConfig, WriterSettings};
pub use backend::{BackendConfig, BurnBackend, BurnBackendConfig, CandleDeviceConfig};
pub use hooks::learning::stats::{A2CMinibatchStats, A2CRolloutStats};
pub use hooks::learning::stats::{PPOMinibatchStats, PPORolloutStats};
pub use hooks::learning::{
    A2CLearningHook, A2CSettings, ClipRangeSchedule, LearningHook, PPOLearningHook, PPOSettings,
};
pub use hooks::on_policy::{
    OnPolicyHooks, OnPolicyTrainingHooks,
    commands::{OnPolicyControlEndpoint, OnPolicyControlHandle},
};
pub use hooks::progress::{SharedTrainingProgress, TrainingLimit, TrainingProgress};
pub use optimizer::{AdamWConfig, GradientClippingConfig, LearningRateSchedule};
pub use training::{
    A2CBurn, A2CCandle, PPOBurn, PPOCandle, Training,
    builder::{A2CBuilder, OnPolicyBuilder, PPOBuilder},
    spec::{AlgorithmSpec, EvaluationSettings, OptimizerConfig, PPOConfig},
};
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
pub use sampler::{RolloutMode, SamplerExecutionMode};
