use std::num::NonZeroUsize;

use r2l_core::{Shape, networks::NetworkConfig};
use r2l_distributions::distributions::sde::SdeConfig;

use crate::{
    AdamWConfig, BurnBackendConfig, CandleDevice, ClipRangeSchedule, RolloutMode,
    SamplerExecutionMode,
    normalizer::{NormalizerMode, ObsNormalizer, RewardNormalizer},
};

#[derive(Debug, Clone, Copy)]
pub enum OnPolicyLearningLimit {
    RolloutBound { total_rollouts: NonZeroUsize },
    TotalStepBound { total_steps: NonZeroUsize },
}

#[derive(Debug, Clone, Copy)]
pub enum SamplerRolloutMode {
    EpisodeBound { n_episodes: NonZeroUsize },
    StepBound { n_steps: NonZeroUsize },
}

impl SamplerRolloutMode {
    pub fn to_legacy_mode(&self) -> RolloutMode {
        todo!()
    }
}

#[derive(Debug, Clone)]
pub struct OnPolicyParams {
    pub gamma: f32,
    pub lambda: f32,
    pub sample_size: NonZeroUsize,
}

#[derive(Debug, Clone)]
pub enum OptimizerConfig {
    Joint(AdamWConfig),
    Split {
        policy: AdamWConfig,
        value: AdamWConfig,
    },
}

#[derive(Debug, Clone)]
pub struct PolicyBuilder {
    pub network: NetworkConfig,
    pub log_std_init: f32,
    pub sde: SdeConfig,
}

impl PolicyBuilder {
    pub fn to_legacy(&self) -> crate::builders::PolicyBuilder {
        todo!()
    }
}

#[derive(Debug, Clone)]
pub struct LearnerConfig {
    pub policy_config: PolicyBuilder,
    pub value_network: NetworkConfig,
    pub optimizer: OptimizerConfig,
}

#[derive(Debug, Clone)]
struct LearningHookConfig {
    pub normalize_advantage: bool,
    pub entropy_coeff: f32,
    pub vf_coeff: f32,
}

#[derive(Debug, Clone)]
pub enum NormalizerConfig {
    Disabled,
    Enabled { clip: Option<f32> },
}

impl NormalizerConfig {
    pub fn build(&self, shape: Shape) -> Option<ObsNormalizer> {
        match self {
            NormalizerConfig::Disabled => None,
            NormalizerConfig::Enabled { clip } => {
                Some(ObsNormalizer::build(NormalizerMode::Update, *clip, shape))
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum RewardNormalizerConfig {
    Disabled,
    Enabled { gamma: f32, clip_reward: f32 },
}

impl RewardNormalizerConfig {
    pub fn build(&self, count: NonZeroUsize) -> Option<RewardNormalizer> {
        match self {
            Self::Disabled => None,
            Self::Enabled { gamma, clip_reward } => {
                Some(RewardNormalizer::new(count, *gamma, *clip_reward))
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct PPOConfig {
    pub total_epochs: NonZeroUsize,
    pub clip_range_schedule: ClipRangeSchedule,
    pub target_kl: Option<f32>,
}

#[derive(Debug, Clone)]
pub enum AgentConfig {
    PPO(PPOConfig),
    A2C,
}

#[derive(Debug, Clone)]
pub enum Backend {
    Candle(CandleDevice),
    Burn(BurnBackendConfig),
}

impl Backend {
    pub fn to_legacy(&self) -> crate::BackendConfig {
        todo!()
    }
}

#[derive(Debug, Clone)]
pub struct EvaluationSettings {
    pub episodes_per_evaluation: NonZeroUsize,
    pub evaluation_execution_mode: SamplerExecutionMode,
    pub rollouts_per_evaluation: NonZeroUsize,
}

impl Default for EvaluationSettings {
    fn default() -> Self {
        Self {
            rollouts_per_evaluation: NonZeroUsize::new(1).unwrap(),
            episodes_per_evaluation: NonZeroUsize::new(5).unwrap(),
            evaluation_execution_mode: SamplerExecutionMode::MultiThreaded,
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct AlgorithmSpec {
    pub on_policy_learning_limit: OnPolicyLearningLimit,
    pub sampler_rollout_mode: SamplerRolloutMode,
    pub on_policy_params: OnPolicyParams,
    pub avg_reward_threshold: Option<f32>,
    pub learning_hook_config: LearningHookConfig,
    pub learner_config: LearnerConfig,
    pub sampler_execution_mode: SamplerExecutionMode,
    pub obs_normalizer_config: NormalizerConfig,
    pub reward_normalizer_config: RewardNormalizerConfig,
    pub backend: Backend,
    pub agent_config: AgentConfig,
    pub seed: Option<u64>,
    pub evaluation_settings: Option<EvaluationSettings>,
}
