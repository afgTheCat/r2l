use std::num::NonZeroUsize;

use r2l_agents::on_policy_algorithms::{
    a2c::{A2C, A2CParams},
    ppo::{PPO, PPOParams},
};
use r2l_core::error::Error;
use r2l_core::on_policy::{algorithm::Agent, learning_module::OnPolicyLearner};
use serde::{Deserialize, Serialize};

use super::OnPolicyConfig;
use crate::{
    A2CSettings, ClipRangeSchedule, PPOSettings,
    hooks::{
        learning::{A2CLearningHook, PPOLearningHook, TargetKl, reporter::RolloutReporter},
        progress::SharedTrainingProgress,
    },
};

/// PPO-specific epoch, clipping, and early-stopping settings.
#[derive(Clone, Serialize, Deserialize)]
pub struct PPOConfig {
    /// Maximum optimization epochs per rollout.
    pub total_epochs: NonZeroUsize,
    /// Policy-ratio clipping schedule.
    pub clip_range_schedule: ClipRangeSchedule,
    /// Optional KL-divergence threshold for early stopping.
    pub target_kl: Option<f32>,
}

impl Default for PPOConfig {
    fn default() -> Self {
        Self {
            total_epochs: NonZeroUsize::new(10).unwrap(),
            clip_range_schedule: ClipRangeSchedule::Constant(0.2),
            target_kl: None,
        }
    }
}

/// Selects A2C, which uses only the shared on-policy learning settings.
#[derive(Default, Serialize, Deserialize)]
pub struct A2CConfig;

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

    fn try_from(value: AlgorithmConfig) -> Result<Self, Self::Error> {
        match value {
            AlgorithmConfig::PPO(config) => Ok(config),
            AlgorithmConfig::A2C(_) => Err(Error::invalid_parameter("algorithm", "PPO", "A2C")),
        }
    }
}

impl TryFrom<AlgorithmConfig> for A2CConfig {
    type Error = Error;

    fn try_from(value: AlgorithmConfig) -> Result<Self, Self::Error> {
        match value {
            AlgorithmConfig::A2C(config) => Ok(config),
            AlgorithmConfig::PPO(_) => Err(Error::invalid_parameter("algorithm", "A2C", "PPO")),
        }
    }
}

/// Learning settings shared by PPO and A2C.
#[derive(Serialize, Deserialize)]
pub struct OnPolicyParams {
    /// Discount factor used for returns.
    pub gamma: f32,
    /// Generalized advantage estimation decay factor.
    pub lambda: f32,
    /// Number of samples per minibatch.
    pub sample_size: NonZeroUsize,
    /// Whether to print rollout statistics.
    pub log_progress: bool,
}

impl Default for OnPolicyParams {
    fn default() -> Self {
        Self {
            gamma: 0.98,
            lambda: 0.8,
            sample_size: NonZeroUsize::new(64).unwrap(),
            log_progress: true,
        }
    }
}

/// Maps algorithm settings and a learner to their concrete agent type.
pub trait BuildAgent<M: OnPolicyLearner> {
    /// Agent wrapping the supplied learner and its policy.
    type Agent: Agent<Tensor = M::Tensor, Actor = M::Policy>;

    /// Constructs the agent and its learning hooks.
    ///
    /// # Arguments
    ///
    /// * `learner` - Initialized policy/value learner.
    /// * `config` - Shared on-policy training settings.
    /// * `progress` - Training progress shared with the algorithm lifecycle hooks.
    fn build_agent(
        &self,
        learner: M,
        config: &OnPolicyConfig,
        progress: SharedTrainingProgress,
    ) -> Self::Agent;
}

impl<M: OnPolicyLearner> BuildAgent<M> for PPOConfig {
    type Agent = PPO<M, PPOLearningHook>;

    fn build_agent(
        &self,
        learner: M,
        config: &OnPolicyConfig,
        progress: SharedTrainingProgress,
    ) -> Self::Agent {
        let algo_config = &config.on_policy_params;
        let params = PPOParams {
            clip_range: self.clip_range_schedule.initial_value(),
            gamma: algo_config.gamma,
            lambda: algo_config.lambda,
            sample_size: algo_config.sample_size.get(),
        };
        let settings = PPOSettings {
            total_epochs: self.total_epochs,
            current_epoch: 0,
            clip_range_schedule: self.clip_range_schedule,
            target_kl: self.target_kl.map(|target| TargetKl {
                target,
                target_exceeded: false,
            }),
            reporter: RolloutReporter::new(
                None,
                algo_config.log_progress,
                progress.borrow().n_envs(),
            ),
        };
        PPO {
            lm: learner,
            hooks: config.learning_hook.build(
                settings,
                &config.learner_builder.optimizer,
                progress,
            ),
            params,
        }
    }
}

impl<M: OnPolicyLearner> BuildAgent<M> for A2CConfig {
    type Agent = A2C<M, A2CLearningHook>;

    fn build_agent(
        &self,
        learner: M,
        config: &OnPolicyConfig,
        progress: SharedTrainingProgress,
    ) -> Self::Agent {
        let algo_config = &config.on_policy_params;
        let params = A2CParams {
            gamma: algo_config.gamma,
            lambda: algo_config.lambda,
            sample_size: algo_config.sample_size.get(),
        };
        let settings = A2CSettings {
            reporter: RolloutReporter::new(
                None,
                algo_config.log_progress,
                progress.borrow().n_envs(),
            ),
        };
        A2C {
            lm: learner,
            hooks: config.learning_hook.build(
                settings,
                &config.learner_builder.optimizer,
                progress,
            ),
            params,
        }
    }
}
