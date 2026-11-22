//! Sketch of ownership before construction, during training, and at a checkpoint.
pub mod resources;
pub mod training_specs;

use std::num::NonZeroUsize;

use r2l_agents::on_policy_algorithms::ppo::PPO;
use r2l_core::{
    env::{Env, EnvBuilderType, EnvDescription},
    error::Error,
    models::ToSafetensors,
    on_policy::algorithm::{Agent, OnPolicyAlgorithm, OnPolicyRuntime},
};
use r2l_distributions::learning_modules::candle_lm::PolicyValueLearner as CandlePolicyValueLearner;
use training_specs::AlgorithmSpec;

use crate::{
    LearningHook, OnPolicyTrainingHooks, PPOSettings, RolloutMode,
    builders2::resources::{Resources, TrainingProgress, shared_progress_to_legacy},
    hooks::on_policy::{
        Artifacts,
        commands::OnPolicyCommandHandler,
        evaluation::{BestPolicyEvaluator, ScheduledEvaluator},
        timing::TimingRecorder,
    },
    inference::{InferenceConfig, InferenceObservationMode},
    normalizer::{NormalizerMode, ObsNormalizer},
    sampler::RolloutSampler,
};

struct CandlePPO;
struct BurnPPO;
struct CandleA2C;
struct BurnA2C;

struct OnPolicyBuilder<E: Env + 'static, ALG> {
    spec: AlgorithmSpec,
    env_builder: EnvBuilderType<E>,
    resources: Resources,
    algorithm: ALG,
}

impl<E: Env + 'static, ALG> OnPolicyBuilder<E, ALG> {
    fn artifacts(
        &self,
        description: &EnvDescription<E::Tensor>,
        observation_mode: InferenceObservationMode,
    ) -> Result<Artifacts, Error> {
        let Some(artifact_settings) = self.resources.artifacts_settings.as_ref() else {
            return Ok(Artifacts::default());
        };
        if artifact_settings.save_best_policy {
            let policy_builder = self.spec.learner_config.policy_config.to_legacy();
            let backend = self.spec.backend.to_legacy();
            let description = description.convert();
            let config = InferenceConfig {
                policy_builder,
                description,
                backend,
                observation_mode,
            };
            config.write_to_dir(&artifact_settings.output_dir)?;
        }
        artifact_settings.to_artifacts()
    }

    fn build_evaluator(
        &self,
        artifacts: &Artifacts,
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
        description: &EnvDescription<E::Tensor>,
    ) -> Result<OnPolicyTrainingHooks<E>, Error> {
        let obesrvation_mode = obs_normalizer
            .as_ref()
            .and_then(|_| Some(InferenceObservationMode::Normalized))
            .unwrap_or(InferenceObservationMode::Raw);
        let artifacts = self.artifacts(description, obesrvation_mode)?;
        let timing_recorder = if artifacts.timing_records_writer.is_some() {
            TimingRecorder::create(progress.clone())
        } else {
            TimingRecorder::disabled()
        };
        let evaluator = self.build_evaluator(&artifacts, obs_normalizer, progress.clone())?;
        let command_handler = OnPolicyCommandHandler::new(None);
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

    fn training_progress(&self) -> crate::builders2::resources::SharedTrainingProgress {
        let n_envs = self.env_builder.num_envs();
        TrainingProgress::shared(
            self.spec.on_policy_learning_limit,
            self.spec.sampler_rollout_mode.clone(),
            NonZeroUsize::new(n_envs).unwrap(),
        )
    }

    fn build_sampler_and_training_hooks(
        &self,
        description: &EnvDescription<E::Tensor>,
        progress: crate::hooks::progress::SharedTrainingProgress,
    ) -> Result<(RolloutSampler<E>, OnPolicyTrainingHooks<E>), Error> {
        let n_envs = self.env_builder.num_envs();
        let observation_shape = description.observation_shape();
        let obs_normalizer = self.spec.obs_normalizer_config.build(observation_shape);
        let reward_normalizer = self
            .spec
            .reward_normalizer_config
            .build(NonZeroUsize::new(n_envs).unwrap());
        let sampler = RolloutSampler::new(
            self.env_builder.clone(),
            self.spec.sampler_execution_mode,
            self.spec.sampler_rollout_mode.to_legacy_mode(),
            obs_normalizer.clone(),
            reward_normalizer,
        )?;
        let training_hooks = self.training_hooks(progress, obs_normalizer, description)?;
        Ok((sampler, training_hooks))
    }
}

impl<E: Env + 'static> OnPolicyBuilder<E, CandlePPO> {
    fn build(
        self,
    ) -> Result<BuiltAlgorithm<E, PPO<CandlePolicyValueLearner, LearningHook<PPOSettings>>>, Error>
    {
        let progress = self.training_progress();
        let progress = shared_progress_to_legacy(progress);
        let description = self.env_builder.env_description()?;
        let (sampler, hooks) =
            self.build_sampler_and_training_hooks(&description, progress.clone())?;
        let learner = self.spec.try_candle_learner(&description)?;
        let log_progress = self.resources.log_progress;
        let agent = self.spec.ppo_algorithm(learner, progress, log_progress)?;
        let algorithm = OnPolicyAlgorithm {
            runtime: OnPolicyRuntime { agent, sampler },
            hooks,
        };
        Ok(BuiltAlgorithm {
            spec: self.spec,
            algorithm,
        })
    }
}

pub struct BuiltAlgorithm<E: Env + 'static, A: Agent<Actor: ToSafetensors>> {
    spec: AlgorithmSpec,
    algorithm: OnPolicyAlgorithm<A, RolloutSampler<E>, OnPolicyTrainingHooks<E>>,
}
