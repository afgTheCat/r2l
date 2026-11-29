//! Serializable settings and model construction for on-policy training.

use std::{num::NonZeroUsize, sync::mpsc::Sender};

use burn::tensor::Device as BurnDevice;
use candle_core::{DType, Device as CandleDevice};
use candle_nn::{VarBuilder, VarMap};
use r2l_agents::on_policy_algorithms::{
    a2c::{A2C, A2CParams},
    ppo::{PPO, PPOParams},
};
use r2l_core::{
    Shape,
    env::{EnvDescription, Space},
    error::Error,
    networks::NetworkConfig,
    tensor::{R2lTensor, VecTensor},
};
use r2l_distributions::learning_modules::candle_lm::{
    PolicyValueLearner as CandlePolicyValueLearner, PolicyValueOptimizer,
};
use r2l_distributions::{
    DiagGaussian, Network,
    distributions::sde::SdeConfig,
    learning_modules::{burn_lm::BurnDistributionKind, candle_lm::CandleDistributionKind},
};
use r2l_distributions::{
    OnPolicyLearner,
    learning_modules::burn_lm::{
        PolicyValueLearner as BurnPolicyValueLearner,
        PolicyValueOptimizer as BurnPolicyValueOptimizer,
    },
};
use serde::{Deserialize, Serialize};

use crate::{A2CRolloutStats, A2CSettings, PPORolloutStats};
use crate::{
    AdamWConfig, ClipRangeSchedule, LearningHook, LearningRateSchedule, PPOSettings, RolloutMode,
    SamplerExecutionMode, SharedTrainingProgress,
    backend::{BurnBackendConfig, CandleDeviceConfig},
    hooks::learning::{TargetKl, reporter::RolloutReporter},
    networks::NetworkBuilder,
    normalizer::{NormalizerMode, ObsNormalizer, RewardNormalizer},
};

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
/// Stopping condition for an on-policy training run.
pub enum OnPolicyLearningLimit {
    /// Stop after a fixed number of rollout collections.
    RolloutBound {
        /// Number of completed collections across the training run.
        total_rollouts: NonZeroUsize,
    },
    /// Stop when the sampled transition count reaches or exceeds the limit.
    TotalStepBound {
        /// Minimum number of transitions summed across training environments.
        total_steps: NonZeroUsize,
    },
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
/// Amount of experience each environment collects in one rollout.
pub enum SamplerRolloutMode {
    /// Collect complete episodes.
    EpisodeBound {
        /// Number of episodes per environment.
        n_episodes: NonZeroUsize,
    },
    /// Collect a fixed number of transitions.
    StepBound {
        /// Number of transitions per environment.
        n_steps: NonZeroUsize,
    },
}

impl SamplerRolloutMode {
    /// Returns the collection bound used by the rollout sampler.
    pub fn to_legacy_mode(&self) -> RolloutMode {
        match *self {
            Self::StepBound { n_steps } => RolloutMode::StepBound { n_steps },
            Self::EpisodeBound { n_episodes } => RolloutMode::EpisodeBound { n_episodes },
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
/// Discounting and minibatch settings shared by PPO and A2C.
pub struct OnPolicyParams {
    /// Discount factor applied to future rewards.
    pub gamma: f32,
    /// Trace decay for generalized advantage estimation.
    pub lambda: f32,
    /// Number of sampled transitions per training minibatch.
    pub sample_size: NonZeroUsize,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
/// Choice of joint or independent policy and value optimizers.
pub enum OptimizerConfig {
    /// Update both networks with one optimizer.
    Joint(AdamWConfig),
    /// Maintain separate optimizer settings and state for each network.
    Split {
        /// Optimizer for the policy parameters.
        policy: AdamWConfig,
        /// Optimizer for the value network.
        value: AdamWConfig,
    },
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self::Joint(AdamWConfig::default())
    }
}

impl OptimizerConfig {
    pub(crate) fn for_each_mut(&mut self, mut update: impl FnMut(&mut AdamWConfig)) {
        match self {
            Self::Joint(config) => update(config),
            Self::Split { policy, value } => {
                update(policy);
                update(value);
            }
        }
    }

    pub(super) fn learning_rate_schedules(&self) -> (LearningRateSchedule, LearningRateSchedule) {
        match self {
            Self::Joint(config) => (config.learning_rate, config.learning_rate),
            Self::Split { policy, value } => (policy.learning_rate, value.learning_rate),
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
/// Architecture and exploration settings used to construct an actor.
pub struct PolicyBuilder {
    /// Network that maps observations to action-distribution parameters.
    pub network: NetworkConfig,
    /// Initial log standard deviation for Gaussian actions.
    pub log_std_init: f32,
    /// State-dependent exploration settings for continuous actions.
    pub sde: SdeConfig,
}

impl PolicyBuilder {
    fn sde_action_size<T: R2lTensor>(action_space: &Space<T>) -> Result<usize, Error> {
        match action_space {
            Space::Box { shape, .. } => Ok(shape.num_elements()),
            _ => Err(r2l_core::error::Error::invalid_parameter(
                "gSDE action space",
                "a continuous Box space",
                format!("{action_space:?}"),
            )),
        }
    }

    /// Builds a Burn policy for the environment’s action space.
    ///
    /// # Arguments
    ///
    /// * `description` - Observation and action spaces used to size the networks and select the policy distribution.
    /// * `device` - Device on which to allocate the policy parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if the network or distribution cannot be built for the supplied spaces.
    /// State-dependent exploration requires a continuous box action space.
    ///
    /// # Panics
    ///
    /// Panics if a network used for state-dependent exploration does not expose its feature width.
    pub fn build_burn<T: R2lTensor>(
        &self,
        description: &EnvDescription<T>,
        device: &burn::tensor::Device,
    ) -> Result<BurnDistributionKind, Error> {
        let network = NetworkBuilder::new(self.network.clone());
        if let config @ SdeConfig::Enabled { .. } = self.sde {
            let width = Self::sde_action_size(&description.action_space)?;
            let mean = network.build_burn(
                &description.observation_space.observation_shape(),
                width,
                device,
            )?;
            let features = mean
                .feature_size()
                .expect("built-in networks expose features");
            let log_std = burn::Tensor::full([features, width], self.log_std_init, device);
            let log_std = burn::module::Param::from_tensor(log_std);
            return Ok(BurnDistributionKind::DiagGaussian(DiagGaussian::with_sde(
                mean, log_std, config,
            )?));
        }
        BurnDistributionKind::from_space(
            description.action_space.convert::<VecTensor>()?,
            &mut |_, width| {
                network.build_burn(
                    &description.observation_space.observation_shape(),
                    width,
                    device,
                )
            },
            &mut |_, width| {
                Ok(burn::module::Param::from_tensor(burn::Tensor::full(
                    [1, width],
                    self.log_std_init,
                    device,
                )))
            },
        )
    }

    pub(crate) fn build_candle<T: R2lTensor>(
        &self,
        description: &EnvDescription<T>,
        var_builder: &VarBuilder<'_>,
    ) -> Result<CandleDistributionKind, Error> {
        let network = NetworkBuilder::new(self.network.clone());
        if let config @ SdeConfig::Enabled { .. } = self.sde {
            let width = Self::sde_action_size(&description.action_space)?;
            let mean = network.build_candle(
                &description.observation_space.observation_shape(),
                width,
                &var_builder.pp("policy"),
            )?;
            let features = mean
                .feature_size()
                .expect("built-in networks expose features");
            let log_std = var_builder.pp("policy").get_with_hints(
                (features, width),
                "log_std",
                candle_nn::Init::Const(f64::from(self.log_std_init)),
            )?;
            return Ok(CandleDistributionKind::DiagGaussian(
                DiagGaussian::with_sde(mean, log_std, config)?,
            ));
        }
        CandleDistributionKind::from_space(
            description.action_space.convert::<VecTensor>()?,
            &mut |prefix, width| {
                network.build_candle(
                    &description.observation_space.observation_shape(),
                    width,
                    &var_builder.pp(prefix),
                )
            },
            &mut |prefix, width| {
                Ok(var_builder.pp(prefix).get_with_hints(
                    (1, width),
                    "log_std",
                    candle_nn::Init::Const(f64::from(self.log_std_init)),
                )?)
            },
        )
    }

    pub(crate) fn build_candle_with_varmap<T: R2lTensor>(
        &self,
        description: &EnvDescription<T>,
        device: &CandleDevice,
    ) -> Result<(CandleDistributionKind, VarMap), Error> {
        let varmap = VarMap::new();
        let var_builder =
            r2l_distributions::networks::candle::seeded_var_builder(&varmap, DType::F32, device);
        let policy = self.build_candle(description, &var_builder)?;
        Ok((policy, varmap))
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
/// Policy, critic, and optimizer settings used to construct the learner.
pub struct LearnerConfig {
    /// Architecture and exploration settings for the actor.
    pub policy_config: PolicyBuilder,
    /// Network used to estimate state values.
    pub value_network: NetworkConfig,
    /// Optimizer configuration for the policy and value parameters.
    pub optimizer: OptimizerConfig,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
/// Loss settings applied during on-policy updates.
pub struct LearningHookConfig {
    /// Whether to standardize advantages before computing policy loss.
    pub normalize_advantage: bool,
    /// Weight given to the policy entropy bonus.
    pub entropy_coeff: f32,
    /// Multiplier applied to the value loss.
    pub vf_coeff: f32,
}

impl LearningHookConfig {
    /// Constructs the learning hook and its learning-rate schedules.
    ///
    /// # Arguments
    ///
    /// * `algorithm` - Algorithm-specific hook settings, including rollout reporting.
    /// * `optimizer` - Supplies the learning-rate schedules for the actor and critic.
    /// * `progress` - Shared training counters used to evaluate the schedules.
    pub fn build<A>(
        &self,
        algorithm: A,
        optimizer: &OptimizerConfig,
        progress: SharedTrainingProgress,
    ) -> LearningHook<A> {
        let (policy_learning_rate_schedule, value_learning_rate_schedule) =
            optimizer.learning_rate_schedules();
        LearningHook {
            normalize_advantage: self.normalize_advantage,
            entropy_coeff: self.entropy_coeff,
            vf_coeff: self.vf_coeff,
            policy_learning_rate_schedule,
            value_learning_rate_schedule,
            progress,
            algorithm,
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
/// Observation normalization settings stored in the training specification.
pub enum NormalizerConfig {
    #[default]
    /// Pass raw observations to the learner.
    Disabled,
    /// Standardize observations using running mean and variance.
    Enabled {
        /// Optional absolute clipping bound applied after standardization.
        clip: Option<f32>,
    },
}

impl NormalizerConfig {
    /// Returns whether the sampler normalizes observations.
    pub fn enabled(&self) -> bool {
        matches!(self, Self::Enabled { .. })
    }
}

impl NormalizerConfig {
    /// Creates an observation normalizer that updates its running statistics, or returns `None` when disabled.
    ///
    /// # Arguments
    ///
    /// * `shape` - Shape of one observation, excluding the batch dimension.
    pub fn build(&self, shape: Shape) -> Option<ObsNormalizer> {
        match self {
            NormalizerConfig::Disabled => None,
            NormalizerConfig::Enabled { clip } => {
                Some(ObsNormalizer::build(NormalizerMode::Update, *clip, shape))
            }
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
/// Reward normalization settings stored in the training specification.
pub enum RewardNormalizerConfig {
    /// Keep environment rewards unchanged.
    Disabled,
    /// Scale rewards by the running standard deviation of discounted returns.
    Enabled {
        /// Discount factor used to accumulate returns.
        gamma: f32,
        /// Absolute clipping bound for normalized rewards.
        clip_reward: f32,
    },
}

impl RewardNormalizerConfig {
    pub(super) fn build(&self, count: NonZeroUsize) -> Option<RewardNormalizer> {
        match self {
            Self::Disabled => None,
            Self::Enabled { gamma, clip_reward } => {
                Some(RewardNormalizer::new(count, *gamma, *clip_reward))
            }
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
/// PPO-specific settings for repeated updates on a rollout.
pub struct PPOConfig {
    /// Maximum number of epochs over each rollout.
    pub total_epochs: NonZeroUsize,
    /// Schedule for the policy probability-ratio clipping range.
    pub clip_range_schedule: ClipRangeSchedule,
    /// Optional target for KL-based early stopping within a rollout.
    pub target_kl: Option<f32>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
/// On-policy update rule selected for training.
pub enum AgentConfig {
    /// Proximal policy optimization with its epoch and clipping settings.
    PPO(PPOConfig),
    /// Advantage actor-critic.
    A2C,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
/// Tensor backend used to construct the learner.
pub enum BackendConfig {
    /// Run with Candle on the configured device.
    Candle(CandleDeviceConfig),
    /// Run with the configured Burn backend.
    Burn(BurnBackendConfig),
}

#[derive(Serialize, Deserialize, Debug, Clone)]
/// Schedule and collection settings for evaluating the current actor.
pub struct EvaluationSettings {
    /// Completed episodes collected per evaluation environment in one pass.
    pub episodes_per_evaluation: NonZeroUsize,
    /// How the evaluation environments are stepped.
    pub evaluation_execution_mode: SamplerExecutionMode,
    /// Number of training rollouts between scheduled evaluations.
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

impl EvaluationSettings {
    /// Creates evaluation settings with the default episode count, interval, and execution mode.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the number of episodes collected during each evaluation pass.
    ///
    /// # Arguments
    ///
    /// * `episodes_per_evaluation` - Number of completed episodes collected per evaluation pass.
    ///
    /// # Panics
    ///
    /// Panics if `episodes_per_evaluation` is zero.
    #[must_use]
    pub fn with_episodes_per_evaluation(mut self, episodes_per_evaluation: usize) -> Self {
        self.episodes_per_evaluation = NonZeroUsize::new(episodes_per_evaluation)
            .expect("evaluation episode count must be greater than zero");
        self
    }

    /// Sets how evaluation environments are executed.
    ///
    /// # Arguments
    ///
    /// * `evaluation_execution_mode` - Whether evaluation workers run on the current thread or on
    ///   dedicated threads.
    #[must_use]
    pub fn with_execution_mode(mut self, evaluation_execution_mode: SamplerExecutionMode) -> Self {
        self.evaluation_execution_mode = evaluation_execution_mode;
        self
    }

    /// Sets the number of training rollouts between evaluation passes.
    ///
    /// # Arguments
    ///
    /// * `rollouts_per_evaluation` - Number of completed training rollouts between evaluations.
    ///
    /// # Panics
    ///
    /// Panics if `rollouts_per_evaluation` is zero.
    #[must_use]
    pub fn with_rollouts_per_evaluation(mut self, rollouts_per_evaluation: usize) -> Self {
        self.rollouts_per_evaluation = NonZeroUsize::new(rollouts_per_evaluation)
            .expect("rollouts per evaluation must be greater than zero");
        self
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
/// Serializable settings for reconstructing an on-policy training run.
pub struct AlgorithmSpec {
    /// Training budget expressed in rollouts or total sampled steps.
    pub on_policy_learning_limit: OnPolicyLearningLimit,
    /// Collection bound applied to each environment per rollout.
    pub sampler_rollout_mode: SamplerRolloutMode,
    /// Discount, advantage estimation, and minibatch settings.
    pub on_policy_params: OnPolicyParams,
    /// Stop when the mean evaluation reward reaches or exceeds this value.
    pub avg_reward_threshold: Option<f32>,
    /// Advantage normalization and loss coefficients.
    pub learning_hook_config: LearningHookConfig,
    /// Architecture and optimizer settings for the actor and critic.
    pub learner_config: LearnerConfig,
    /// How the training environments are stepped.
    pub sampler_execution_mode: SamplerExecutionMode,
    /// Whether to normalize observations and how to clip them.
    pub obs_normalizer_config: NormalizerConfig,
    /// Whether and how the sampler normalizes rewards.
    pub reward_normalizer_config: RewardNormalizerConfig,
    /// Backend on which to construct the learner.
    pub backend: BackendConfig,
    /// Learning algorithm and its algorithm-specific settings.
    pub agent_config: AgentConfig,
    /// Optional seed for initializing the training random number generators.
    pub seed: Option<u64>,
    /// Optional evaluation schedule. Enabled evaluations use their defaults when omitted.
    pub evaluation_settings: Option<EvaluationSettings>,
}

impl AlgorithmSpec {
    /// Constructs a fresh Burn learner from the network and optimizer settings.
    ///
    /// # Arguments
    ///
    /// * `description` - Observation and action spaces used to size the networks and select the policy distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if backend seeding or network or policy construction fails.
    pub fn build_burn_learner<T: R2lTensor>(
        &self,
        description: &EnvDescription<T>,
    ) -> Result<BurnPolicyValueLearner, Error> {
        if let Some(seed) = self.seed {
            crate::backend::Backend::Burn.seed(seed)?;
        }
        let device = BurnDevice::flex();
        let policy = self
            .learner_config
            .policy_config
            .build_burn(description, &device)?;
        let value_net = NetworkBuilder::new(self.learner_config.value_network.clone()).build_burn(
            &description.observation_space.observation_shape(),
            1,
            &device,
        )?;
        let optimizer = match &self.learner_config.optimizer {
            OptimizerConfig::Joint(config) => BurnPolicyValueOptimizer::joint(
                &config.burn_config(),
                config.learning_rate.value(1.0),
            ),
            OptimizerConfig::Split {
                policy: policy_config,
                value,
            } => BurnPolicyValueOptimizer::split(
                &policy_config.burn_config(),
                policy_config.learning_rate.value(1.0),
                &value.burn_config(),
                value.learning_rate.value(1.0),
            ),
        };
        Ok(BurnPolicyValueLearner::new(policy, value_net, optimizer))
    }

    fn build_candle_learner<T: R2lTensor>(
        &self,
        description: &EnvDescription<T>,
        candle_config: CandleDeviceConfig,
    ) -> Result<CandlePolicyValueLearner, Error> {
        let device = candle_config.build()?;
        if let Some(seed) = self.seed {
            crate::backend::Backend::Candle(device.clone()).seed(seed)?;
        }
        let (policy, policy_varmap) = self
            .learner_config
            .policy_config
            .build_candle_with_varmap(description, &device)?;
        let value_varmap = match self.learner_config.optimizer {
            OptimizerConfig::Joint(_) => policy_varmap.clone(),
            OptimizerConfig::Split { .. } => candle_nn::VarMap::new(),
        };
        let vb = r2l_distributions::networks::candle::seeded_var_builder(
            &value_varmap,
            candle_core::DType::F32,
            &device,
        );
        let value = NetworkBuilder::new(self.learner_config.value_network.clone()).build_candle(
            &description.observation_space.observation_shape(),
            1,
            &vb.pp("value"),
        )?;
        let optimizer = match &self.learner_config.optimizer {
            OptimizerConfig::Joint(config) => PolicyValueOptimizer::joint(
                &policy_varmap,
                config.candle_params(),
                config.gradient_clipping.max_norm(),
            )?,
            OptimizerConfig::Split { policy, value } => PolicyValueOptimizer::split(
                &policy_varmap,
                &value_varmap,
                policy.candle_params(),
                value.candle_params(),
                policy.gradient_clipping.max_norm(),
                value.gradient_clipping.max_norm(),
            )?,
        };
        CandlePolicyValueLearner::new(policy, value, optimizer, device.clone())
    }

    /// Constructs a fresh learner on the configured Candle device.
    ///
    /// # Arguments
    ///
    /// * `description` - Observation and action spaces used to size the networks and select the policy distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if the spec selects Burn or if device or learner construction fails.
    pub fn try_candle_learner<T: R2lTensor>(
        &self,
        description: &EnvDescription<T>,
    ) -> Result<CandlePolicyValueLearner, Error> {
        match self.backend {
            BackendConfig::Candle(candle_config) => {
                self.build_candle_learner(description, candle_config)
            }
            BackendConfig::Burn(_burn_config) => {
                Err(Error::invalid_parameter("backend", "Candle", "Burn"))
            }
        }
    }

    /// Constructs a fresh learner when the configured backend is Burn.
    ///
    /// # Arguments
    ///
    /// * `description` - Observation and action spaces used to size the networks and select the policy distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if the spec selects Candle or if Burn learner construction fails.
    pub fn try_burn_learner<T: R2lTensor>(
        &self,
        description: &EnvDescription<T>,
    ) -> Result<BurnPolicyValueLearner, Error> {
        match self.backend {
            BackendConfig::Candle(_) => Err(Error::invalid_parameter("backend", "Burn", "Candle")),
            BackendConfig::Burn(_burn_config) => self.build_burn_learner(description),
        }
    }

    /// Assembles a PPO agent around an existing learner.
    ///
    /// # Arguments
    ///
    /// * `lm` - Learner containing the policy, value network, and optimizer.
    /// * `progress` - Shared counters used for learning schedules and rollout reporting.
    /// * `log_progress` - Whether to print rollout statistics.
    /// * `reporter` - Optional channel that receives PPO rollout statistics.
    ///
    /// # Errors
    ///
    /// Returns an error if the specification selects A2C.
    pub fn ppo_algorithm<LM: OnPolicyLearner>(
        &mut self,
        lm: LM,
        progress: SharedTrainingProgress,
        log_progress: bool,
        reporter: Option<Sender<PPORolloutStats>>,
    ) -> Result<PPO<LM, LearningHook<PPOSettings>>, Error> {
        let AgentConfig::PPO(ppo_config) = &self.agent_config else {
            return Err(Error::invalid_parameter("agent", "PPO", "A2C"));
        };
        let params = PPOParams {
            clip_range: ppo_config.clip_range_schedule.initial_value(),
            gamma: self.on_policy_params.gamma,
            lambda: self.on_policy_params.lambda,
            sample_size: self.on_policy_params.sample_size.get(),
        };
        let settings = PPOSettings {
            total_epochs: ppo_config.total_epochs,
            current_epoch: 0,
            clip_range_schedule: ppo_config.clip_range_schedule,
            target_kl: ppo_config.target_kl.map(|target| TargetKl {
                target,
                target_exceeded: false,
            }),
            reporter: RolloutReporter::new(reporter, log_progress, progress.borrow().n_envs()),
        };
        let hooks =
            self.learning_hook_config
                .build(settings, &self.learner_config.optimizer, progress);
        let ppo = PPO { lm, hooks, params };
        Ok(ppo)
    }

    pub(crate) fn a2c_algorithm<LM: OnPolicyLearner>(
        &mut self,
        lm: LM,
        progress: SharedTrainingProgress,
        log_progress: bool,
        reporter: Option<Sender<A2CRolloutStats>>,
    ) -> A2C<LM, LearningHook<A2CSettings>> {
        let params = A2CParams {
            gamma: self.on_policy_params.gamma,
            lambda: self.on_policy_params.lambda,
            sample_size: self.on_policy_params.sample_size.get(),
        };
        let settings = A2CSettings {
            reporter: RolloutReporter::new(reporter, log_progress, progress.borrow().n_envs()),
        };
        let hooks =
            self.learning_hook_config
                .build(settings, &self.learner_config.optimizer, progress);
        A2C { lm, hooks, params }
    }
}

impl AlgorithmSpec {
    pub(crate) fn ppo_settings_mut(&mut self) -> &mut PPOConfig {
        match &mut self.agent_config {
            AgentConfig::PPO(config) => config,
            AgentConfig::A2C => unreachable!("PPO builder always holds PPO settings"),
        }
    }

    pub(crate) fn fresh(agent_config: AgentConfig) -> Self {
        let network = NetworkConfig::Mlp(r2l_core::networks::MlpConfig {
            hidden_layers: vec![64, 64],
            activation: Default::default(),
        });
        Self {
            agent_config,
            backend: BackendConfig::Candle(CandleDeviceConfig::Cpu),
            seed: None,
            on_policy_learning_limit: OnPolicyLearningLimit::RolloutBound {
                total_rollouts: NonZeroUsize::new(50).unwrap(),
            },
            sampler_rollout_mode: SamplerRolloutMode::StepBound {
                n_steps: NonZeroUsize::new(1024).unwrap(),
            },
            sampler_execution_mode: SamplerExecutionMode::MultiThreaded,
            on_policy_params: OnPolicyParams {
                gamma: 0.98,
                lambda: 0.8,
                sample_size: NonZeroUsize::new(64).unwrap(),
            },
            learner_config: LearnerConfig {
                policy_config: PolicyBuilder {
                    network: network.clone(),
                    log_std_init: 0.0,
                    sde: SdeConfig::Disabled,
                },
                value_network: network,
                optimizer: OptimizerConfig::Joint(AdamWConfig::default()),
            },
            learning_hook_config: LearningHookConfig {
                normalize_advantage: true,
                entropy_coeff: 0.0,
                vf_coeff: 1.0,
            },
            obs_normalizer_config: NormalizerConfig::Disabled,
            reward_normalizer_config: RewardNormalizerConfig::Disabled,
            avg_reward_threshold: None,
            evaluation_settings: None,
        }
    }
}
