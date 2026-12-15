//! Typed PPO and A2C builders for Candle and Burn.
use std::{num::NonZeroUsize, path::PathBuf, sync::mpsc::Sender};

use r2l_core::{
    env::{Env, EnvBuilderType, EnvDescription},
    error::Error,
    on_policy::algorithm::OnPolicyAlgorithm,
};
use r2l_core::{models::ActivationFunction, networks::NetworkConfig};
#[cfg(feature = "gym")]
use r2l_gym::{GymEnv, GymEnvBuilder};

use super::Training;
use super::resources::{Resources, RolloutReporter};
pub use super::spec::AlgorithmSpec;
use super::spec::{self, AgentConfig, BackendConfig, OnPolicyLearningLimit, SamplerRolloutMode};
use crate::artifacts::CheckpointState;
use crate::{
    A2CRolloutStats, PPORolloutStats,
    artifacts::{ArtifactsWriter, TrainingArtifacts},
};
use crate::{
    BurnBackendConfig, CandleDeviceConfig, ClipRangeSchedule, EnvBuilder, GradientClippingConfig,
    LearningRateSchedule, OnPolicyControlEndpoint, SamplerExecutionMode, TrainingArtifactsConfig,
    TrainingLimit,
};
use crate::{
    OnPolicyTrainingHooks, RolloutMode,
    hooks::on_policy::{
        commands::OnPolicyCommandHandler,
        evaluation::{BestPolicyEvaluator, ScheduledEvaluator},
        timing::TimingRecorder,
    },
    normalizer::{NormalizerMode, ObsNormalizer},
    sampler::RolloutSampler,
};

/// Algorithm and backend selection.
pub struct CandlePPO;
/// Algorithm and backend selection.
pub struct BurnPPO;
/// Algorithm and backend selection.
pub struct CandleA2C;
/// Algorithm and backend selection.
pub struct BurnA2C;

/// Builds the on-policy run selected by its marker.
#[must_use]
pub struct OnPolicyBuilder<E: Env + 'static, ALG> {
    spec: AlgorithmSpec,
    env_builder: EnvBuilderType<E>,
    resources: Resources,
    initial_weights: Option<PathBuf>,
    _algorithm: ALG,
}

impl<E: Env + 'static, ALG> OnPolicyBuilder<E, ALG> {
    fn artifacts(&self, description: &EnvDescription<E::Tensor>) -> Result<ArtifactsWriter, Error> {
        let Some(artifact_settings) = self.resources.artifacts_settings.as_ref() else {
            return Ok(ArtifactsWriter::default());
        };
        let artifacts = TrainingArtifacts::create(
            &artifact_settings.output_dir,
            &self.spec,
            &description.convert()?,
        )?;
        artifacts.into_writer(artifact_settings)
    }

    fn burn_inputs(
        &self,
        description: &EnvDescription<E::Tensor>,
        checkpoint: Option<(&TrainingArtifacts, usize)>,
    ) -> Result<
        (
            r2l_distributions::learning_modules::burn_lm::PolicyValueLearner,
            Option<(CheckpointState, usize)>,
            ArtifactsWriter,
        ),
        Error,
    > {
        let Some((run, rollout)) = checkpoint else {
            let mut learner = self.spec.try_burn_learner(description)?;
            if let Some(path) = &self.initial_weights {
                learner = learner.load_model_weights(path)?;
            }
            return Ok((learner, None, self.artifacts(description)?));
        };
        if yaml_serde::to_value(&self.spec).map_err(Error::wrap)?
            != yaml_serde::to_value(run.spec()).map_err(Error::wrap)?
            || yaml_serde::to_value(description.convert::<crate::VecTensor>()?)
                .map_err(Error::wrap)?
                != yaml_serde::to_value(run.description()).map_err(Error::wrap)?
        {
            return Err(Error::invalid_state(
                "resume training",
                "specification or environment spaces differ from saved run",
            ));
        }
        let state = run.checkpoint_state(rollout)?;
        let learner = run.load_burn_learner(rollout)?;
        let artifacts = match &self.resources.artifacts_settings {
            Some(settings)
                if settings.output_dir.canonicalize().ok().as_deref() == Some(run.path()) =>
            {
                if run.checkpoint_rollouts().any(|saved| saved > rollout) {
                    return Err(Error::invalid_state(
                        "resume training",
                        "use a fresh output directory to branch from an older checkpoint",
                    ));
                }
                ArtifactsWriter::open(run, settings)?
            }
            _ => self.artifacts(description)?,
        };
        Ok((learner, Some((state, rollout)), artifacts))
    }

    fn build_evaluator(
        &self,
        artifacts: &ArtifactsWriter,
        obs_normalizer: Option<ObsNormalizer>,
        progress: crate::hooks::progress::SharedTrainingProgress,
    ) -> Result<ScheduledEvaluator<E>, Error> {
        if self.spec.avg_reward_threshold.is_some() || artifacts.needs_evaluator() {
            let evaluation_settings = self.spec.evaluation_settings.clone().unwrap_or_default();
            let sampler = RolloutSampler::new(
                self.env_builder.clone(),
                evaluation_settings.evaluation_execution_mode,
                RolloutMode::episode_bound(evaluation_settings.episodes_per_evaluation.into()),
                obs_normalizer.map(|on| on.with_mode(NormalizerMode::ReadOnly)),
                None,
            )?;
            let evaluator = BestPolicyEvaluator::new(sampler)?;
            let evaluator = ScheduledEvaluator::new(
                evaluator,
                evaluation_settings.rollouts_per_evaluation,
                progress,
            );
            Ok(evaluator)
        } else {
            Ok(ScheduledEvaluator::disabled())
        }
    }

    fn training_hooks(
        &self,
        progress: crate::hooks::progress::SharedTrainingProgress,
        obs_normalizer: Option<ObsNormalizer>,
        artifacts: ArtifactsWriter,
        on_policy_control_endpoint: Option<OnPolicyControlEndpoint>,
    ) -> Result<OnPolicyTrainingHooks<E>, Error> {
        let timing_recorder = if artifacts.records_timings() {
            TimingRecorder::create(progress.clone())
        } else {
            TimingRecorder::disabled()
        };
        let evaluator = self.build_evaluator(&artifacts, obs_normalizer, progress.clone())?;
        let command_handler = OnPolicyCommandHandler::new(on_policy_control_endpoint);
        let training_hooks = OnPolicyTrainingHooks::new(
            progress,
            evaluator,
            command_handler,
            timing_recorder,
            artifacts,
            self.spec.avg_reward_threshold,
        );
        Ok(training_hooks)
    }

    fn training_progress(&self) -> crate::SharedTrainingProgress {
        let limit = match self.spec.on_policy_learning_limit {
            OnPolicyLearningLimit::RolloutBound { total_rollouts } => {
                TrainingLimit::RolloutBound { total_rollouts }
            }
            OnPolicyLearningLimit::TotalStepBound { total_steps } => {
                TrainingLimit::TotalStepBound { total_steps }
            }
        };
        crate::TrainingProgress::shared(
            limit,
            self.spec.sampler_rollout_mode.to_legacy_mode(),
            NonZeroUsize::new(self.env_builder.num_envs()).unwrap(),
        )
    }

    fn build_sampler_and_training_hooks(
        &mut self,
        description: &EnvDescription<E::Tensor>,
        progress: crate::hooks::progress::SharedTrainingProgress,
        restored: Option<(CheckpointState, usize)>,
        artifacts: ArtifactsWriter,
    ) -> Result<(RolloutSampler<E>, OnPolicyTrainingHooks<E>), Error> {
        let shape = description.observation_shape();
        let mut reward_normalizer = self
            .spec
            .reward_normalizer_config
            .build(NonZeroUsize::new(self.env_builder.num_envs()).unwrap());
        let obs_normalizer = if let Some((state, rollout)) = restored {
            progress.borrow_mut().restore(state.progress, rollout)?;
            match (&mut reward_normalizer, state.rewards) {
                (Some(normalizer), Some(stats)) if stats.is_valid() => {
                    normalizer.return_rms = stats
                }
                (None, None) => (),
                _ => {
                    return Err(Error::invalid_state(
                        "resume training",
                        "reward statistics disagree with spec",
                    ));
                }
            }
            match (self.spec.obs_normalizer_config.enabled(), state.observation) {
                (true, Some(snapshot)) if snapshot.shape() == &shape => Some(
                    snapshot
                        .into_normalizer()?
                        .with_mode(NormalizerMode::Update),
                ),
                (false, None) => None,
                _ => {
                    return Err(Error::invalid_state(
                        "resume training",
                        "observation statistics disagree with spec or environment shape",
                    ));
                }
            }
        } else {
            self.spec.obs_normalizer_config.build(shape)
        };
        let sampler = RolloutSampler::new(
            self.env_builder.clone(),
            self.spec.sampler_execution_mode,
            self.spec.sampler_rollout_mode.to_legacy_mode(),
            obs_normalizer.clone(),
            reward_normalizer,
        )?;
        let on_policy_control_endpoint = self.resources.on_policy_control_endpoint();
        let training_hooks = self.training_hooks(
            progress,
            obs_normalizer,
            artifacts,
            on_policy_control_endpoint,
        )?;
        Ok((sampler, training_hooks))
    }
}

/// PPO builder, initially using Candle on CPU.
pub type PPOBuilder<E> = OnPolicyBuilder<E, CandlePPO>;

/// A2C builder, initially using Candle on CPU.
pub type A2CBuilder<E> = OnPolicyBuilder<E, CandleA2C>;

impl<E: Env, ALG> OnPolicyBuilder<E, ALG> {
    /// Attaches the training-side endpoint for on-policy commands.
    /// Keep the corresponding handle to issue commands during training.
    pub fn with_control(mut self, endpoint: OnPolicyControlEndpoint) -> Self {
        self.resources.on_policy_control_endpoint = Some(endpoint);
        self
    }

    /// Enables the evaluation, training-timing, and inference artifacts selected by `config`.
    ///
    /// # Arguments
    ///
    /// * `config` - The artifact output directory and the artifacts to produce, or `None`
    ///   to clear the artifact configuration.
    pub fn with_training_artifacts(
        mut self,
        config: impl Into<Option<TrainingArtifactsConfig>>,
    ) -> Self {
        let config = config.into();
        self.spec.evaluation_settings = config.as_ref().map(|c| c.evaluation_settings.clone());
        self.with_artifact_settings(config)
    }

    /// Selects the run directory and optional outputs, preserving the evaluation schedule.
    ///
    /// # Arguments
    ///
    /// * `settings` - Run directory and outputs to enable, or `None` to disable writing.
    pub fn with_artifact_settings(
        mut self,
        settings: impl Into<Option<TrainingArtifactsConfig>>,
    ) -> Self {
        self.resources.artifacts_settings = settings.into();
        self
    }

    /// Sets the schedule that determines when training stops.
    ///
    /// # Arguments
    ///
    /// * `training_limit` - The rollout or sampled-step limit for the training run.
    pub fn with_training_limit(mut self, training_limit: TrainingLimit) -> Self {
        self.spec.on_policy_learning_limit = match training_limit {
            TrainingLimit::RolloutBound { total_rollouts } => {
                OnPolicyLearningLimit::RolloutBound { total_rollouts }
            }
            TrainingLimit::TotalStepBound { total_steps } => {
                OnPolicyLearningLimit::TotalStepBound { total_steps }
            }
        };
        self
    }

    /// Stops training when an evaluation's average episode reward reaches the threshold.
    ///
    /// Enabling this condition also enables evaluation without requiring training artifacts.
    /// By default, evaluation uses modal actions for five episodes per environment after every
    /// training rollout. If training artifacts are configured, their evaluation settings apply.
    /// The configured training limit still applies when the threshold has not been reached.
    ///
    /// # Arguments
    ///
    /// * `avg_reward_threshold` - Stop when the mean episode reward is at least this value, or
    ///   `None` to disable reward-based stopping. Evaluation uses unnormalized environment rewards.
    ///
    /// # Panics
    ///
    /// Panics if a supplied threshold is not finite.
    pub fn with_avg_reward_threshold(mut self, avg_reward_threshold: Option<f32>) -> Self {
        assert!(
            avg_reward_threshold.is_none_or(f32::is_finite),
            "average reward threshold must be finite"
        );
        self.spec.avg_reward_threshold = avg_reward_threshold;
        self
    }

    /// Sets the learning-rate schedule applied as training progresses.
    ///
    /// Defaults to `Constant(3e-4)`. Updates every optimizer configuration, including
    /// both policy and value configurations in split mode.
    ///
    /// # Arguments
    ///
    /// * `learning_rate_schedule` - Schedule applied to every optimizer before learning.
    pub fn with_learning_rate_schedule(
        mut self,
        learning_rate_schedule: LearningRateSchedule,
    ) -> Self {
        self.spec.learner_config.optimizer.for_each_mut(|config| {
            config.learning_rate = learning_rate_schedule;
        });
        self
    }

    /// Sets the random seed used when the algorithm is built.
    ///
    /// # Arguments
    ///
    /// * `seed` - Seed used to initialize the random number generators, or `None` to
    ///   clear the configured seed.
    pub fn with_seed(mut self, seed: Option<u64>) -> Self {
        self.spec.seed = seed;
        self
    }

    /// Selects single-threaded or multi-threaded environment execution.
    ///
    /// # Arguments
    ///
    /// * `execution_mode` - How sampler environment workers should be executed.
    pub fn with_execution_mode(mut self, execution_mode: SamplerExecutionMode) -> Self {
        self.spec.sampler_execution_mode = execution_mode;
        self
    }

    /// Selects the policy architecture. CNN construction currently requires Burn.
    /// CNNs reshape flat observations using the environment's `[channels, height, width]` shape.
    ///
    /// # Arguments
    ///
    /// * `network` - Hidden architecture; observation shape and action-space outputs are inferred.
    pub fn with_policy_network(mut self, network: NetworkConfig) -> Self {
        self.spec.learner_config.policy_config.network = network;
        self
    }

    /// Selects the value architecture independently of the policy. CNNs currently require Burn.
    /// CNNs reshape flat observations using the environment's `[channels, height, width]` shape.
    ///
    /// # Arguments
    ///
    /// * `network` - Hidden architecture; observation shape is inferred and output width is one.
    pub fn with_value_network(mut self, network: NetworkConfig) -> Self {
        self.spec.learner_config.value_network = network;
        self
    }

    /// Sets the hidden-layer widths of the policy network.
    ///
    /// # Arguments
    ///
    /// * `policy_hidden_layers` - Dense hidden-layer widths, including the dense layers after a CNN.
    pub fn with_policy_hidden_layers(mut self, policy_hidden_layers: Vec<usize>) -> Self {
        self.spec
            .learner_config
            .policy_config
            .network
            .mlp_config_mut()
            .hidden_layers = policy_hidden_layers;
        self
    }

    /// Sets dense hidden-layer activation for both networks, preserving explicit CNN activations.
    ///
    /// # Arguments
    ///
    /// * `activation_function` - Activation function applied by hidden layers.
    pub fn with_activation_function(mut self, activation_function: ActivationFunction) -> Self {
        self.spec
            .learner_config
            .policy_config
            .network
            .mlp_config_mut()
            .activation = activation_function;
        self.spec
            .learner_config
            .value_network
            .mlp_config_mut()
            .activation = activation_function;
        self
    }

    /// Sets the initial log standard deviation for continuous-action policies.
    ///
    /// # Arguments
    ///
    /// * `log_std_init` - Initial logarithm of the action distribution's standard deviation.
    pub fn with_log_std_init(mut self, log_std_init: f32) -> Self {
        self.spec.learner_config.policy_config.log_std_init = log_std_init;
        self
    }

    /// Configures generalized state-dependent exploration for continuous Box actions.
    ///
    /// Each environment gets independent noise at each rollout boundary. Evaluation
    /// uses the policy mean. With gSDE, `log_std_init` initializes the noise weights
    /// for each hidden feature and action, rather than the action's marginal scale.
    ///
    /// # Arguments
    ///
    /// * `config` - Enables or disables gSDE and controls noise refreshes within a rollout.
    pub fn with_sde(mut self, config: crate::SdeConfig) -> Self {
        self.spec.learner_config.policy_config.sde = config;
        self
    }

    /// Sets every optimizer's learning rate and selects a constant schedule.
    ///
    /// # Arguments
    ///
    /// * `learning_rate` - Constant learning rate applied to every optimizer.
    pub fn with_learning_rate(self, learning_rate: f64) -> Self {
        self.with_learning_rate_schedule(LearningRateSchedule::Constant(learning_rate))
    }

    /// Sets the Adam first-moment decay for every optimizer.
    ///
    /// # Arguments
    ///
    /// * `beta1` - First-moment exponential decay coefficient.
    pub fn with_beta1(mut self, beta1: f64) -> Self {
        self.spec
            .learner_config
            .optimizer
            .for_each_mut(|config| config.beta1 = beta1);
        self
    }

    /// Sets the Adam second-moment decay for every optimizer.
    ///
    /// # Arguments
    ///
    /// * `beta2` - Second-moment exponential decay coefficient.
    pub fn with_beta2(mut self, beta2: f64) -> Self {
        self.spec
            .learner_config
            .optimizer
            .for_each_mut(|config| config.beta2 = beta2);
        self
    }

    /// Sets the Adam numerical-stability term for every optimizer.
    ///
    /// # Arguments
    ///
    /// * `epsilon` - Small value added to the optimizer denominator for numerical stability.
    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.spec
            .learner_config
            .optimizer
            .for_each_mut(|config| config.eps = epsilon);
        self
    }

    /// Sets the decoupled weight decay for every Adam optimizer.
    ///
    /// # Arguments
    ///
    /// * `weight_decay` - Decoupled weight-decay coefficient.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Self {
        self.spec
            .learner_config
            .optimizer
            .for_each_mut(|config| config.weight_decay = weight_decay);
        self
    }

    /// Replaces the complete optimizer configuration.
    ///
    /// Later optimizer setters update this configuration. In split mode, shared
    /// setters update both optimizers; use `OptimizerConfig::Split` for independent settings.
    ///
    /// # Arguments
    ///
    /// * `config` - Joint or split Adam optimizers, including schedules and gradient clipping.
    pub fn with_optimizer(mut self, config: crate::OptimizerConfig) -> Self {
        self.spec.learner_config.optimizer = config;
        self
    }

    /// Sets the hidden-layer widths of the value network.
    ///
    /// # Arguments
    ///
    /// * `value_hidden_layers` - Dense hidden-layer widths, including the dense layers after a CNN.
    pub fn with_value_hidden_layers(mut self, value_hidden_layers: Vec<usize>) -> Self {
        self.spec
            .learner_config
            .value_network
            .mlp_config_mut()
            .hidden_layers = value_hidden_layers;
        self
    }

    /// Enables or disables advantage normalization before learning.
    ///
    /// # Arguments
    ///
    /// * `normalize_advantage` - Whether to normalize advantages before optimizer updates.
    pub fn with_normalize_advantage(mut self, normalize_advantage: bool) -> Self {
        self.spec.learning_hook_config.normalize_advantage = normalize_advantage;
        self
    }

    /// Sets the entropy term coefficient in the training loss.
    ///
    /// # Arguments
    ///
    /// * `entropy_coeff` - Multiplier applied to the entropy term.
    pub fn with_entropy_coefficient(mut self, entropy_coeff: f32) -> Self {
        self.spec.learning_hook_config.entropy_coeff = entropy_coeff;
        self
    }

    /// Sets the value-function loss coefficient, which defaults to `1.0`.
    ///
    /// # Arguments
    ///
    /// * `vf_coeff` - Value-loss multiplier; `1.0` uses the unscaled loss.
    pub fn with_value_loss_coefficient(mut self, vf_coeff: f32) -> Self {
        self.spec.learning_hook_config.vf_coeff = vf_coeff;
        self
    }

    /// Sets gradient clipping for every optimizer.
    ///
    /// Clipping is configured at build time and applied to gradients during updates.
    /// In split mode, both optimizers receive this setting and clip independently.
    /// The default is [`GradientClippingConfig::Disabled`].
    ///
    /// # Arguments
    ///
    /// * `gradient_clipping` - Clipping mode; `Disabled` clears the optimizer's clipping.
    pub fn with_gradient_clipping(mut self, gradient_clipping: GradientClippingConfig) -> Self {
        self.spec.learner_config.optimizer.for_each_mut(|config| {
            config.gradient_clipping = gradient_clipping;
        });
        self
    }

    /// Enables or disables progress output from the learning hook.
    ///
    /// # Arguments
    ///
    /// * `log_progress` - Whether to print training progress.
    pub fn with_log_progress(mut self, log_progress: bool) -> Self {
        self.resources.log_progress = log_progress;
        self
    }

    /// Sets the reward discount factor.
    ///
    /// # Arguments
    ///
    /// * `gamma` - Discount factor used to compute returns.
    pub fn with_gamma(mut self, gamma: f32) -> Self {
        self.spec.on_policy_params.gamma = gamma;
        self
    }

    /// Sets the generalized advantage-estimation lambda.
    ///
    /// # Arguments
    ///
    /// * `lambda` - Bias-variance tradeoff used by generalized advantage estimation.
    pub fn with_lambda(mut self, lambda: f32) -> Self {
        self.spec.on_policy_params.lambda = lambda;
        self
    }

    /// Sets the minibatch size used by learning updates.
    ///
    /// # Arguments
    ///
    /// * `sample_size` - Maximum number of transitions in each learning minibatch.
    ///
    /// # Panics
    ///
    /// Panics if `sample_size` is zero.
    pub fn with_sample_size(mut self, sample_size: usize) -> Self {
        let sample_size =
            NonZeroUsize::new(sample_size).expect("sample size must be greater than zero");
        self.spec.on_policy_params.sample_size = sample_size;
        self
    }

    /// Sets the number of steps collected per environment and rollout.
    ///
    /// # Arguments
    ///
    /// * `rollout_steps` - Number of steps collected from each environment per rollout.
    ///
    /// # Panics
    ///
    /// Panics if `rollout_steps` is zero.
    pub fn with_rollout_steps(mut self, rollout_steps: usize) -> Self {
        self.spec.sampler_rollout_mode = SamplerRolloutMode::StepBound {
            n_steps: NonZeroUsize::new(rollout_steps)
                .expect("rollout steps must be greater than zero"),
        };
        self
    }

    /// Configures reward normalization using discounted returns and clipping.
    /// Works with both step-bound and episode-bound collection.
    ///
    /// # Arguments
    ///
    /// * `config` - Whether to normalize rewards, with the discount factor and clipping limit
    ///   used when enabled.
    pub fn with_reward_normalizer(
        mut self,
        config: crate::normalizer::RewardNormalizerConfig,
    ) -> Self {
        self.spec.reward_normalizer_config = match config {
            crate::normalizer::RewardNormalizerConfig::Disabled => {
                spec::RewardNormalizerConfig::Disabled
            }
            crate::normalizer::RewardNormalizerConfig::Enabled { gamma, clip_reward } => {
                spec::RewardNormalizerConfig::Enabled { gamma, clip_reward }
            }
        };
        self
    }

    /// Configures observation normalization and selects the collection strategy.
    ///
    /// Enabled normalization can optionally clip the normalized values. Disabled
    /// normalization selects direct collection without a normalizer.
    ///
    /// # Arguments
    ///
    /// * `config` - Whether to normalize observations and the optional absolute clipping limit.
    pub fn with_observation_normalizer(
        mut self,
        config: crate::normalizer::NormalizerConfig,
    ) -> Self {
        self.spec.obs_normalizer_config = match config {
            crate::normalizer::NormalizerConfig::Disabled => spec::NormalizerConfig::Disabled,
            crate::normalizer::NormalizerConfig::Enabled { clip } => {
                spec::NormalizerConfig::Enabled { clip }
            }
        };
        self
    }

    /// Collects complete episodes per environment, retaining observation and reward normalization.
    ///
    /// # Arguments
    ///
    /// * `rollout_episodes` - Number of completed episodes collected from each environment per
    ///   rollout.
    ///
    /// # Panics
    ///
    /// Panics if `rollout_episodes` is zero.
    pub fn with_rollout_episodes(mut self, rollout_episodes: usize) -> Self {
        self.spec.sampler_rollout_mode = SamplerRolloutMode::EpisodeBound {
            n_episodes: NonZeroUsize::new(rollout_episodes)
                .expect("rollout episodes must be greater than zero"),
        };
        self
    }

    fn select_backend<Next>(
        mut self,
        backend: BackendConfig,
        marker: Next,
    ) -> OnPolicyBuilder<E, Next> {
        self.spec.backend = backend;
        OnPolicyBuilder {
            spec: self.spec,
            env_builder: self.env_builder,
            resources: self.resources,
            initial_weights: None,
            _algorithm: marker,
        }
    }
}

impl<E: Env> OnPolicyBuilder<E, CandlePPO> {
    /// Builds from a saved specification and caller-provided environment factories.
    ///
    /// # Arguments
    ///
    /// * `spec` - Settings for the selected algorithm and backend.
    /// * `env_builder` - Factories for training and evaluation environments.
    ///
    /// # Errors
    ///
    /// Returns an error when the spec selects a different algorithm or backend.
    pub fn from_spec(spec: AlgorithmSpec, env_builder: EnvBuilderType<E>) -> Result<Self, Error> {
        if !matches!(spec.agent_config, AgentConfig::PPO(_))
            || !matches!(spec.backend, BackendConfig::Candle(_))
        {
            return Err(Error::invalid_state(
                "build from spec",
                "expected Candle PPO",
            ));
        }
        Ok(Self {
            spec,
            env_builder,
            resources: Resources {
                rollout_reporter: RolloutReporter::PPO(None),
                artifacts_settings: None,
                log_progress: true,
                on_policy_control_endpoint: None,
            },
            initial_weights: None,
            _algorithm: CandlePPO,
        })
    }

    /// Creates a PPO builder with homogeneous environments.
    ///
    /// # Arguments
    ///
    /// * `env_builder` - Factory shared by the environment workers.
    /// * `num_envs` - Number of training environments to construct.
    ///
    /// # Errors
    ///
    /// Returns an error if `num_envs` is zero.
    pub fn new<EB: EnvBuilder<Env = E>>(env_builder: EB, num_envs: usize) -> Result<Self, Error> {
        Ok(Self {
            spec: AlgorithmSpec::fresh(AgentConfig::PPO(spec::PPOConfig {
                total_epochs: const { NonZeroUsize::new(10).unwrap() },
                clip_range_schedule: ClipRangeSchedule::Constant(0.2),
                target_kl: None,
            })),
            env_builder: EnvBuilderType::homogeneous(env_builder, num_envs)?,
            resources: Resources {
                rollout_reporter: RolloutReporter::PPO(None),
                artifacts_settings: None,
                log_progress: true,
                on_policy_control_endpoint: None,
            },
            initial_weights: None,
            _algorithm: CandlePPO,
        })
    }

    /// Sends PPO rollout statistics independently of console logging.
    pub fn with_rollout_reporter(mut self, sender: Sender<PPORolloutStats>) -> Self {
        self.resources.rollout_reporter = RolloutReporter::PPO(Some(sender));
        self
    }

    /// Selects the Candle device, preserving the algorithm configuration.
    pub fn with_candle(self, device: CandleDeviceConfig) -> OnPolicyBuilder<E, CandlePPO> {
        self.select_backend(BackendConfig::Candle(device), CandlePPO)
    }

    /// Selects Burn, preserving the algorithm configuration.
    pub fn with_burn(self) -> OnPolicyBuilder<E, BurnPPO> {
        self.select_backend(BackendConfig::Burn(BurnBackendConfig), BurnPPO)
    }

    /// Sets the maximum PPO epochs performed for each rollout.
    ///
    /// # Arguments
    ///
    /// * `total_epochs` - Maximum optimization epochs performed over each rollout.
    ///
    /// # Panics
    ///
    /// Panics if `total_epochs` is zero.
    pub fn with_total_epochs(mut self, total_epochs: usize) -> Self {
        self.spec.ppo_settings_mut().total_epochs =
            NonZeroUsize::new(total_epochs).expect("total epochs must be greater than zero");
        self
    }

    /// Sets the optional KL-divergence threshold for stopping PPO epochs early.
    ///
    /// # Arguments
    ///
    /// * `target_kl` - KL-divergence threshold, or `None` to disable early stopping.
    pub fn with_target_kl(mut self, target_kl: Option<f32>) -> Self {
        self.spec.ppo_settings_mut().target_kl = target_kl;
        self
    }

    /// Sets the PPO policy-ratio clipping range.
    ///
    /// # Arguments
    ///
    /// * `clip_range` - Maximum allowed deviation of the policy ratio from `1.0`.
    pub fn with_clip_range(self, clip_range: f32) -> Self {
        self.with_clip_range_schedule(ClipRangeSchedule::Constant(clip_range))
    }

    /// Sets the PPO policy-ratio clipping schedule.
    ///
    /// # Arguments
    ///
    /// * `clip_range_schedule` - Schedule applied to the clipping range as training progresses.
    pub fn with_clip_range_schedule(mut self, clip_range_schedule: ClipRangeSchedule) -> Self {
        self.spec.ppo_settings_mut().clip_range_schedule = clip_range_schedule;
        self
    }

    /// Builds the configured Candle PPO training run.
    ///
    /// # Errors
    ///
    /// Returns an error if the learner, environments, training hooks, or requested artifact outputs cannot be initialized.
    pub fn build(mut self) -> Result<Training<E, crate::PPOCandle>, Error> {
        let progress = self.training_progress();
        let description = self.env_builder.env_description()?;
        let learner = self.spec.try_candle_learner(&description)?;
        let (sampler, hooks) = self.build_sampler_and_training_hooks(
            &description,
            progress.clone(),
            None,
            self.artifacts(&description)?,
        )?;
        let log_progress = self.resources.log_progress;
        let rollout_sender = self.resources.ppo_rollout_sender();
        let agent = self
            .spec
            .ppo_algorithm(learner, progress, log_progress, rollout_sender)?;
        Ok(Training {
            spec: self.spec,
            algorithm: OnPolicyAlgorithm::new(agent, sampler, hooks),
        })
    }
}

impl<E: Env> OnPolicyBuilder<E, BurnPPO> {
    /// Builds from a saved specification and caller-provided environment factories.
    ///
    /// # Arguments
    ///
    /// * `spec` - Settings for the selected algorithm and backend.
    /// * `env_builder` - Factories for training and evaluation environments.
    ///
    /// # Errors
    ///
    /// Returns an error when the spec selects a different algorithm or backend.
    pub fn from_spec(spec: AlgorithmSpec, env_builder: EnvBuilderType<E>) -> Result<Self, Error> {
        if !matches!(spec.agent_config, AgentConfig::PPO(_))
            || !matches!(spec.backend, BackendConfig::Burn(_))
        {
            return Err(Error::invalid_state("build from spec", "expected Burn PPO"));
        }
        Ok(Self {
            spec,
            env_builder,
            resources: Resources {
                rollout_reporter: RolloutReporter::PPO(None),
                artifacts_settings: None,
                log_progress: true,
                on_policy_control_endpoint: None,
            },
            initial_weights: None,
            _algorithm: BurnPPO,
        })
    }

    /// Sends PPO rollout statistics independently of console logging.
    pub fn with_rollout_reporter(mut self, sender: Sender<PPORolloutStats>) -> Self {
        self.resources.rollout_reporter = RolloutReporter::PPO(Some(sender));
        self
    }

    /// Selects the Candle device, preserving the algorithm configuration.
    pub fn with_candle(self, device: CandleDeviceConfig) -> OnPolicyBuilder<E, CandlePPO> {
        self.select_backend(BackendConfig::Candle(device), CandlePPO)
    }

    /// Selects Burn, preserving the algorithm configuration.
    pub fn with_burn(self) -> OnPolicyBuilder<E, BurnPPO> {
        self
    }

    /// Sets the maximum PPO epochs performed for each rollout.
    ///
    /// # Arguments
    ///
    /// * `total_epochs` - Maximum optimization epochs performed over each rollout.
    ///
    /// # Panics
    ///
    /// Panics if `total_epochs` is zero.
    pub fn with_total_epochs(mut self, total_epochs: usize) -> Self {
        self.spec.ppo_settings_mut().total_epochs =
            NonZeroUsize::new(total_epochs).expect("total epochs must be greater than zero");
        self
    }

    /// Sets the optional KL-divergence threshold for stopping PPO epochs early.
    ///
    /// # Arguments
    ///
    /// * `target_kl` - KL-divergence threshold, or `None` to disable early stopping.
    pub fn with_target_kl(mut self, target_kl: Option<f32>) -> Self {
        self.spec.ppo_settings_mut().target_kl = target_kl;
        self
    }

    /// Sets the PPO policy-ratio clipping range.
    ///
    /// # Arguments
    ///
    /// * `clip_range` - Maximum allowed deviation of the policy ratio from `1.0`.
    pub fn with_clip_range(self, clip_range: f32) -> Self {
        self.with_clip_range_schedule(ClipRangeSchedule::Constant(clip_range))
    }

    /// Sets the PPO policy-ratio clipping schedule.
    ///
    /// # Arguments
    ///
    /// * `clip_range_schedule` - Schedule applied to the clipping range as training progresses.
    pub fn with_clip_range_schedule(mut self, clip_range_schedule: ClipRangeSchedule) -> Self {
        self.spec.ppo_settings_mut().clip_range_schedule = clip_range_schedule;
        self
    }

    /// Initializes a fresh run with the policy and value parameters from a Burn checkpoint.
    /// The optimizer, learning rate, normalizers, and progress use the new run's settings.
    ///
    /// # Arguments
    ///
    /// * `path` - Path to a checkpoint's `model.bpk` file with matching policy and value networks.
    pub fn with_initial_weights(mut self, path: impl Into<PathBuf>) -> Self {
        self.initial_weights = Some(path.into());
        self
    }

    /// Builds the configured Burn PPO training run.
    ///
    /// # Errors
    ///
    /// Returns an error if the learner, environments, training hooks, or requested artifact outputs cannot be initialized.
    pub fn build(self) -> Result<Training<E, crate::PPOBurn>, Error> {
        self.build_or_resume(None)
    }

    /// Continues a checkpoint with the saved training limit and caller-configured resources.
    ///
    /// # Arguments
    ///
    /// * `run` - Run containing a matching specification and environment description.
    /// * `rollout` - Completed rollout number of the checkpoint to restore.
    ///
    /// # Errors
    ///
    /// Returns an error if initial weights were also requested, or if restoration or environment construction fails.
    pub fn resume(
        self,
        run: &TrainingArtifacts,
        rollout: usize,
    ) -> Result<Training<E, crate::PPOBurn>, Error> {
        if self.initial_weights.is_some() {
            return Err(Error::invalid_state(
                "resume training",
                "initial weights apply only to a fresh run",
            ));
        }
        self.build_or_resume(Some((run, rollout)))
    }

    fn build_or_resume(
        mut self,
        checkpoint: Option<(&TrainingArtifacts, usize)>,
    ) -> Result<Training<E, crate::PPOBurn>, Error> {
        let progress = self.training_progress();
        let description = self.env_builder.env_description()?;
        let (learner, restored, artifacts) = self.burn_inputs(&description, checkpoint)?;
        let (sampler, hooks) = self.build_sampler_and_training_hooks(
            &description,
            progress.clone(),
            restored,
            artifacts,
        )?;
        let log_progress = self.resources.log_progress;
        let rollout_sender = self.resources.ppo_rollout_sender();
        let agent = self
            .spec
            .ppo_algorithm(learner, progress, log_progress, rollout_sender)?;
        Ok(Training {
            spec: self.spec,
            algorithm: OnPolicyAlgorithm::new(agent, sampler, hooks),
        })
    }
}

impl<E: Env> OnPolicyBuilder<E, CandleA2C> {
    /// Builds from a saved specification and caller-provided environment factories.
    ///
    /// # Arguments
    ///
    /// * `spec` - Settings for the selected algorithm and backend.
    /// * `env_builder` - Factories for training and evaluation environments.
    ///
    /// # Errors
    ///
    /// Returns an error when the spec selects a different algorithm or backend.
    pub fn from_spec(spec: AlgorithmSpec, env_builder: EnvBuilderType<E>) -> Result<Self, Error> {
        if !matches!(spec.agent_config, AgentConfig::A2C)
            || !matches!(spec.backend, BackendConfig::Candle(_))
        {
            return Err(Error::invalid_state(
                "build from spec",
                "expected Candle A2C",
            ));
        }
        Ok(Self {
            spec,
            env_builder,
            resources: Resources {
                rollout_reporter: RolloutReporter::A2C(None),
                artifacts_settings: None,
                log_progress: true,
                on_policy_control_endpoint: None,
            },
            initial_weights: None,
            _algorithm: CandleA2C,
        })
    }

    /// Creates an A2C builder with homogeneous environments.
    ///
    /// # Arguments
    ///
    /// * `env_builder` - Factory shared by the environment workers.
    /// * `num_envs` - Number of training environments to construct.
    ///
    /// # Errors
    ///
    /// Returns an error if `num_envs` is zero.
    pub fn new<EB: EnvBuilder<Env = E>>(env_builder: EB, num_envs: usize) -> Result<Self, Error> {
        Ok(Self {
            spec: AlgorithmSpec::fresh(AgentConfig::A2C),
            env_builder: EnvBuilderType::homogeneous(env_builder, num_envs)?,
            resources: Resources {
                rollout_reporter: RolloutReporter::A2C(None),
                artifacts_settings: None,
                log_progress: true,
                on_policy_control_endpoint: None,
            },
            initial_weights: None,
            _algorithm: CandleA2C,
        })
    }

    /// Sends A2C rollout statistics independently of console logging.
    pub fn with_rollout_reporter(mut self, sender: Sender<A2CRolloutStats>) -> Self {
        self.resources.rollout_reporter = RolloutReporter::A2C(Some(sender));
        self
    }

    /// Selects the Candle device, preserving the algorithm configuration.
    pub fn with_candle(self, device: CandleDeviceConfig) -> OnPolicyBuilder<E, CandleA2C> {
        self.select_backend(BackendConfig::Candle(device), CandleA2C)
    }

    /// Selects Burn, preserving the algorithm configuration.
    pub fn with_burn(self) -> OnPolicyBuilder<E, BurnA2C> {
        self.select_backend(BackendConfig::Burn(BurnBackendConfig), BurnA2C)
    }

    /// Builds the configured Candle A2C training run.
    ///
    /// # Errors
    ///
    /// Returns an error if the learner, environments, training hooks, or requested artifact outputs cannot be initialized.
    pub fn build(mut self) -> Result<Training<E, crate::A2CCandle>, Error> {
        let progress = self.training_progress();
        let description = self.env_builder.env_description()?;
        let learner = self.spec.try_candle_learner(&description)?;
        let (sampler, hooks) = self.build_sampler_and_training_hooks(
            &description,
            progress.clone(),
            None,
            self.artifacts(&description)?,
        )?;
        let log_progress = self.resources.log_progress;
        let rollout_sender = self.resources.a2c_rollout_sender();
        let agent = self
            .spec
            .a2c_algorithm(learner, progress, log_progress, rollout_sender);
        Ok(Training {
            spec: self.spec,
            algorithm: OnPolicyAlgorithm::new(agent, sampler, hooks),
        })
    }
}

impl<E: Env> OnPolicyBuilder<E, BurnA2C> {
    /// Builds from a saved specification and caller-provided environment factories.
    ///
    /// # Arguments
    ///
    /// * `spec` - Settings for the selected algorithm and backend.
    /// * `env_builder` - Factories for training and evaluation environments.
    ///
    /// # Errors
    ///
    /// Returns an error when the spec selects a different algorithm or backend.
    pub fn from_spec(spec: AlgorithmSpec, env_builder: EnvBuilderType<E>) -> Result<Self, Error> {
        if !matches!(spec.agent_config, AgentConfig::A2C)
            || !matches!(spec.backend, BackendConfig::Burn(_))
        {
            return Err(Error::invalid_state("build from spec", "expected Burn A2C"));
        }
        Ok(Self {
            spec,
            env_builder,
            resources: Resources {
                rollout_reporter: RolloutReporter::A2C(None),
                artifacts_settings: None,
                log_progress: true,
                on_policy_control_endpoint: None,
            },
            initial_weights: None,
            _algorithm: BurnA2C,
        })
    }

    /// Sends A2C rollout statistics independently of console logging.
    pub fn with_rollout_reporter(mut self, sender: Sender<A2CRolloutStats>) -> Self {
        self.resources.rollout_reporter = RolloutReporter::A2C(Some(sender));
        self
    }

    /// Selects the Candle device, preserving the algorithm configuration.
    pub fn with_candle(self, device: CandleDeviceConfig) -> OnPolicyBuilder<E, CandleA2C> {
        self.select_backend(BackendConfig::Candle(device), CandleA2C)
    }

    /// Selects Burn, preserving the algorithm configuration.
    pub fn with_burn(self) -> OnPolicyBuilder<E, BurnA2C> {
        self.select_backend(BackendConfig::Burn(BurnBackendConfig), BurnA2C)
    }

    /// Builds the configured Burn A2C training run.
    ///
    /// # Errors
    ///
    /// Returns an error if the learner, environments, training hooks, or requested artifact outputs cannot be initialized.
    pub fn build(self) -> Result<Training<E, crate::A2CBurn>, Error> {
        self.build_or_resume(None)
    }

    /// Continues a checkpoint with the saved training limit and caller-configured resources.
    ///
    /// # Arguments
    ///
    /// * `run` - Run containing a matching specification and environment description.
    /// * `rollout` - Completed rollout number of the checkpoint to restore.
    ///
    /// # Errors
    ///
    /// Returns an error if restoration or environment construction fails.
    pub fn resume(
        self,
        run: &TrainingArtifacts,
        rollout: usize,
    ) -> Result<Training<E, crate::A2CBurn>, Error> {
        self.build_or_resume(Some((run, rollout)))
    }

    fn build_or_resume(
        mut self,
        checkpoint: Option<(&TrainingArtifacts, usize)>,
    ) -> Result<Training<E, crate::A2CBurn>, Error> {
        let progress = self.training_progress();
        let description = self.env_builder.env_description()?;
        let (learner, restored, artifacts) = self.burn_inputs(&description, checkpoint)?;
        let (sampler, hooks) = self.build_sampler_and_training_hooks(
            &description,
            progress.clone(),
            restored,
            artifacts,
        )?;
        let log_progress = self.resources.log_progress;
        let rollout_sender = self.resources.a2c_rollout_sender();
        let agent = self
            .spec
            .a2c_algorithm(learner, progress, log_progress, rollout_sender);
        Ok(Training {
            spec: self.spec,
            algorithm: OnPolicyAlgorithm::new(agent, sampler, hooks),
        })
    }
}

#[cfg(feature = "gym")]
impl PPOBuilder<GymEnv> {
    /// Creates a PPO builder for a Gymnasium environment.
    ///
    /// # Arguments
    ///
    /// * `env_builder` - The Gymnasium environment name or configured [`GymEnvBuilder`] used to
    ///   create each environment instance.
    /// * `num_envs` - The number of independent environment instances used to collect rollouts.
    ///   Each environment collects the configured number of rollout steps, so the default 1,024
    ///   steps with four environments produces 4,096 transitions per rollout.
    ///
    /// # Errors
    ///
    /// Returns an error if `num_envs` is zero.
    pub fn gym<EB: Into<GymEnvBuilder>>(env_builder: EB, num_envs: usize) -> Result<Self, Error> {
        Self::new(env_builder.into(), num_envs)
    }
}

#[cfg(feature = "gym")]
impl A2CBuilder<GymEnv> {
    /// Creates an A2C builder for a Gymnasium environment.
    ///
    /// # Arguments
    ///
    /// * `env_builder` - The Gymnasium environment name or configured [`GymEnvBuilder`] used to
    ///   create each environment instance.
    /// * `num_envs` - The number of independent environment instances used to collect rollouts.
    ///   Each environment collects the configured number of rollout steps, so the default 1,024
    ///   steps with four environments produces 4,096 transitions per rollout.
    ///
    /// # Errors
    ///
    /// Returns an error if `num_envs` is zero.
    pub fn gym<EB: Into<GymEnvBuilder>>(env_builder: EB, num_envs: usize) -> Result<Self, Error> {
        Self::new(env_builder.into(), num_envs)
    }
}
