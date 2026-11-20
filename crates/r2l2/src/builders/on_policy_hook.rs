use std::{num::NonZeroUsize, path::PathBuf};

use r2l_core::{
    env::{Env, EnvBuilderType},
    error::Error,
};
use serde::{Deserialize, Serialize};

use crate::{
    OnPolicyTrainingHooks, RolloutMode, SamplerExecutionMode, TrainingLimit,
    hooks::{
        on_policy::{
            commands::OnPolicyCommandHandler,
            evaluation::{BestPolicyEvaluator, ScheduledEvaluator},
            timing::TimingRecorder,
        },
        progress::SharedTrainingProgress,
    },
    inference::{InferenceConfig, InferenceObservationMode},
};
use crate::{
    normalizer::{NormalizerMode, ObsNormalizer},
    sampler::RolloutSampler,
};

// This is the next thing
pub enum TimingRecorderConfig {
    Disabled,
    File(PathBuf),
    StdOut,
    FileAndStdOut(PathBuf),
}

// // better eval settings
// struct OnPolicySettings {
//     output_dir: Option<PathBuf>, // base dir where everything should be. The questions is,
//     episodes_per_evaluation: Option<NonZeroUsize>, // if enabled, evaluates
// }
//
// impl OnPolicyHookConfig {
//     pub(crate) fn build2<E: Env>(
//         self,
//         progress: SharedTrainingProgress,
//         evlaluation_settings: OnPolicySettings,
//         construction: crate::training::Construction,
//     ) -> Result<OnPolicyTrainingHooks<E>, Error> {
//         let command_handler = OnPolicyCommandHandler::new(None);
//         let hooks = OnPolicyTrainingHooks::new(
//             progress,
//             evaluator,
//             command_handler,
//             timing_recorder,
//             construction,
//         );
//         todo!()
//     }
// }

/// Configures how policies are evaluated during training.
#[derive(Clone, Serialize, Deserialize)]
pub struct EvaluationSettings {
    pub(crate) episodes_per_evaluation: NonZeroUsize,
    pub(crate) evaluation_execution_mode: SamplerExecutionMode,
    pub(crate) rollouts_per_evaluation: NonZeroUsize,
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

/// Selects the artifacts produced during training and where they are written.
#[derive(Clone, Serialize, Deserialize)]
pub struct TrainingArtifactsConfig {
    pub(crate) output_dir: PathBuf,
    pub(crate) evaluation_results: bool,
    pub(crate) training_timings: bool,
    pub(crate) inference_artifacts: bool,
    pub(crate) evaluation_settings: EvaluationSettings,
}

impl TrainingArtifactsConfig {
    /// Creates a configuration that writes all supported training artifacts.
    ///
    /// # Arguments
    ///
    /// * `output_dir` - Directory in which training artifacts will be written.
    pub fn new(output_dir: impl Into<PathBuf>) -> Self {
        Self {
            output_dir: Self::resolve_and_validate_output_dir(output_dir.into()),
            evaluation_results: true,
            training_timings: true,
            inference_artifacts: true,
            evaluation_settings: EvaluationSettings::default(),
        }
    }

    /// Sets whether evaluation results are written during training.
    ///
    /// # Arguments
    ///
    /// * `enabled` - Whether to write evaluation results.
    #[must_use]
    pub fn with_evaluation_results(mut self, enabled: bool) -> Self {
        self.evaluation_results = enabled;
        self
    }

    /// Sets whether training timing measurements are written.
    ///
    /// # Arguments
    ///
    /// * `enabled` - Whether to write training timing measurements.
    #[must_use]
    pub fn with_training_timings(mut self, enabled: bool) -> Self {
        self.training_timings = enabled;
        self
    }

    /// Sets whether the best policy is saved as inference-ready artifacts.
    ///
    /// # Arguments
    ///
    /// * `enabled` - Whether to save inference-ready artifacts for the best policy.
    #[must_use]
    pub fn with_inference_artifacts(mut self, enabled: bool) -> Self {
        self.inference_artifacts = enabled;
        self
    }

    /// Sets the evaluation behavior used by artifacts and average-reward stopping.
    ///
    /// # Arguments
    ///
    /// * `evaluation_settings` - Settings that control evaluation frequency and execution.
    #[must_use]
    pub fn with_evaluation_settings(mut self, evaluation_settings: EvaluationSettings) -> Self {
        self.evaluation_settings = evaluation_settings;
        self
    }

    fn needs_evaluator(&self) -> bool {
        self.evaluation_results || self.inference_artifacts
    }

    fn resolve_and_validate_output_dir(path: PathBuf) -> PathBuf {
        let path = if path.is_absolute() {
            path
        } else {
            std::env::current_dir().unwrap().join(path)
        };
        assert!(!path.is_file());
        path
    }
}

/// Evaluation and artifact settings for training lifecycle hooks.
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct OnPolicyHookConfig {
    /// Schedule determining when training stops.
    pub training_limit: TrainingLimit,
    /// Optional evaluation reward threshold for stopping training.
    pub avg_reward_threshold: Option<f32>,
    /// Optional artifact output and evaluation configuration.
    pub training_artifacts: Option<TrainingArtifactsConfig>,
}

impl OnPolicyHookConfig {
    fn needs_evaluator(&self) -> bool {
        self.avg_reward_threshold.is_some()
            || self
                .training_artifacts
                .as_ref()
                .is_some_and(TrainingArtifactsConfig::needs_evaluator)
    }

    pub(crate) fn build<E: Env>(
        self,
        env_builder: &EnvBuilderType<E>,
        obs_normalizer: Option<ObsNormalizer>,
        progress: SharedTrainingProgress,
        construction: crate::training::Construction,
    ) -> Result<OnPolicyTrainingHooks<E>, Error> {
        if let Some(config) = &self.training_artifacts
            && config.inference_artifacts
        {
            let observation_mode = if obs_normalizer.is_some() {
                InferenceObservationMode::Normalized
            } else {
                InferenceObservationMode::Raw
            };
            // TODO: ehm, are we sure about this? We create an InferenceConfig just instantly
            // conssume it
            InferenceConfig::new(
                construction
                    .recipe
                    .config
                    .learner_builder
                    .policy_config
                    .clone(),
                construction.description.clone(),
                observation_mode,
                construction.recipe.backend,
            )
            .write_to_dir(&config.output_dir)?;
        }
        let evaluator = if self.needs_evaluator() {
            let defaults = EvaluationSettings::default();
            let settings = self
                .training_artifacts
                .as_ref()
                .map_or(&defaults, |config| &config.evaluation_settings);
            let obs_normalizer = obs_normalizer.map(|n| n.with_mode(NormalizerMode::ReadOnly));
            let sampler = RolloutSampler::new(
                env_builder.clone(),
                settings.evaluation_execution_mode,
                RolloutMode::EpisodeBound {
                    n_episodes: settings.episodes_per_evaluation,
                },
                obs_normalizer,
                None,
            )?;
            let artifacts = self
                .training_artifacts
                .as_ref()
                .filter(|config| config.needs_evaluator());
            ScheduledEvaluator::new(
                BestPolicyEvaluator::new(
                    sampler,
                    artifacts.map(|config| config.output_dir.clone()),
                    artifacts.is_some_and(|config| config.evaluation_results),
                    artifacts.is_some_and(|config| config.inference_artifacts),
                )?,
                settings.rollouts_per_evaluation,
                progress.clone(),
                self.avg_reward_threshold,
            )
        } else {
            ScheduledEvaluator::disabled()
        };
        let timing_recorder = if let Some(config) = &self.training_artifacts
            && config.training_timings
        {
            TimingRecorder::create(&config.output_dir, progress.clone())?
        } else {
            TimingRecorder::disabled()
        };
        let command_handler = OnPolicyCommandHandler::new(None);
        let hooks = OnPolicyTrainingHooks::new(
            progress,
            evaluator,
            command_handler,
            timing_recorder,
            construction,
        );
        Ok(hooks)
    }
}
