use std::num::{NonZero, NonZeroUsize};
use std::path::{Path, PathBuf};

use r2l_core::on_policy::algorithm::{Agent, OnPolicyRuntime};
use r2l_core::{HookResult, ModeActorWrapper};
use r2l_core::{
    buffers::{TrajectoryBatch, buffer::TrajectoryView},
    env::{Env, EnvBuilderType, normalizer::Normalizer},
    error::{Error, Result},
    models::{Actor, ToSafetensors},
    on_policy::algorithm::Sampler,
    tensor::R2lTensor,
};
use r2l_sampler::{RolloutMode, SamplerExecutionMode};
use serde::{Deserialize, Serialize};
use yaml_serde::to_string;

use crate::TrainingArtifactsConfig;
use crate::{
    OnPolicySampler, SamplerHook,
    constants::{ACTOR_FILE, EVALUATIONS_FILE, NORMALIZER_FILE},
    csv_artifact::CsvArtifact,
    hooks::progress::SharedTrainingProgress,
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct EvaluationResult {
    average_reward: f32,
    #[serde(rename = "total_episodes")]
    num_episodes: NonZeroUsize,
}

impl EvaluationResult {
    pub(crate) fn new(total_reward: f32, num_episodes: usize) -> Self {
        let num_episodes = NonZeroUsize::new(num_episodes).expect("Results cannot be empty");
        Self {
            average_reward: total_reward / num_episodes.get() as f32,
            num_episodes,
        }
    }

    pub(crate) fn avg_reward(&self) -> f32 {
        self.average_reward
    }
}

struct BestPolicyArtifacts<T: R2lTensor> {
    best_reward: Option<f32>,
    normalizer: Option<Normalizer<T>>,
}

impl<T: R2lTensor> BestPolicyArtifacts<T> {
    fn new(normalizer: Option<Normalizer<T>>) -> Self {
        Self {
            best_reward: None,
            normalizer,
        }
    }

    fn write<A: ToSafetensors>(&mut self, folder: &Path, actor: &A, avg_reward: f32) -> Result<()> {
        if self.best_reward.is_none_or(|r| avg_reward > r) {
            let bytes = actor.to_safetensors()?;
            let normalizer = if let Some(normalizer) = &self.normalizer {
                Some(to_string(&normalizer.snapshot()?).map_err(Error::wrap)?)
            } else {
                None
            };
            std::fs::write(folder.join(ACTOR_FILE), bytes)?;
            if let Some(normalizer) = normalizer {
                std::fs::write(folder.join(NORMALIZER_FILE), normalizer)?;
            }
            self.best_reward = Some(avg_reward);
        }
        Ok(())
    }
}

struct Artifacts<T: R2lTensor> {
    folder: PathBuf,
    evaluation_results: Option<CsvArtifact<EvaluationResult>>,
    best_policy: Option<BestPolicyArtifacts<T>>,
}

impl<T: R2lTensor> Artifacts<T> {
    fn new(
        folder: PathBuf,
        evaluation_results: bool,
        inference_artifacts: bool,
        normalizer: Option<Normalizer<T>>,
    ) -> Result<Self> {
        std::fs::create_dir_all(&folder)?;
        let evaluation_results = evaluation_results
            .then(|| CsvArtifact::open(&folder.join(EVALUATIONS_FILE)))
            .transpose()?;
        let best_policy = inference_artifacts.then_some(BestPolicyArtifacts::new(normalizer));
        Ok(Self {
            folder,
            evaluation_results,
            best_policy,
        })
    }

    fn write<A: ToSafetensors>(&mut self, actor: &A, eval_result: EvaluationResult) -> Result<()> {
        let avg_reward = eval_result.avg_reward();
        if let Some(file) = &mut self.evaluation_results {
            file.write(&eval_result)?;
        }
        if let Some(best_policy) = &mut self.best_policy {
            best_policy.write(&self.folder, actor, avg_reward)?;
        }
        Ok(())
    }
}

pub(crate) struct EvaluationSampler<E: Env + 'static> {
    sampler: OnPolicySampler<E>,
}

impl<E: Env> EvaluationSampler<E> {
    pub(crate) fn build(
        env_builder: &EnvBuilderType<E>,
        n_episodes: NonZeroUsize,
        execution_mode: SamplerExecutionMode,
        obs_normalizer: Option<Normalizer<E::Tensor>>,
    ) -> Result<Self> {
        let hook = SamplerHook::new(RolloutMode::EpisodeBound { n_episodes }, None);
        let sampler = match obs_normalizer {
            Some(normalizer) => {
                OnPolicySampler::build_staged(env_builder, hook, execution_mode, normalizer)?
            }
            None => OnPolicySampler::build_direct(env_builder, hook, execution_mode)?,
        };
        Ok(Self { sampler })
    }

    fn evaluate<A: Actor<Tensor = E::Tensor> + Clone>(
        &mut self,
        actor: A,
    ) -> Result<EvaluationResult> {
        self.sampler.reset_all_envs()?;
        self.sampler.collect_rollouts(actor)?;
        let trajectories = self.sampler.trajectory_views();
        let total_reward = trajectories
            .as_ref()
            .iter()
            .map(|trajectory| trajectory.rewards().iter().sum::<f32>())
            .sum();
        let num_episodes: usize = trajectories
            .as_ref()
            .iter()
            .map(TrajectoryView::episode_terminations)
            .sum();
        Ok(EvaluationResult::new(total_reward, num_episodes))
    }

    fn normalizer(&self) -> Option<Normalizer<E::Tensor>> {
        self.sampler.obs_normalizer()
    }
}

pub(crate) struct BestPolicyEvaluator<E: Env + 'static> {
    sampler: EvaluationSampler<E>,
    artifacts: Option<Artifacts<E::Tensor>>,
}

impl<E: Env> BestPolicyEvaluator<E> {
    pub(crate) fn best_reward(&self) -> Option<f32> {
        self.artifacts.as_ref()?.best_policy.as_ref()?.best_reward
    }

    pub(crate) fn restore_best_reward(&mut self, best_reward: Option<f32>) {
        if let Some(best_policy) = self.artifacts.as_mut().and_then(|a| a.best_policy.as_mut()) {
            best_policy.best_reward = best_reward;
        }
    }

    pub(crate) fn new(
        sampler: EvaluationSampler<E>,
        output_dir: Option<PathBuf>,
        evaluation_results: bool,
        inference_artifacts: bool,
    ) -> Result<Self> {
        let artifacts = output_dir
            .map(|output_dir| {
                Artifacts::new(
                    output_dir,
                    evaluation_results,
                    inference_artifacts,
                    sampler.normalizer(),
                )
            })
            .transpose()?;
        Ok(Self { sampler, artifacts })
    }

    pub(crate) fn evaluate<AG: Agent<Actor: ToSafetensors>, TS: Sampler<Tensor = E::Tensor>>(
        &mut self,
        rt: &mut OnPolicyRuntime<AG, TS>,
    ) -> Result<EvaluationResult> {
        let actor = rt.actor();
        let adapted_actor = ModeActorWrapper::new(actor.clone());
        let evaluation_result = self.sampler.evaluate(adapted_actor)?;
        if let Some(artifacts) = &mut self.artifacts {
            artifacts.write(&actor, evaluation_result)?;
        }
        Ok(evaluation_result)
    }

    pub(crate) fn inference_artifacts(&self) -> bool {
        self.artifacts
            .as_ref()
            .map(|s| s.best_policy.is_some())
            .unwrap_or_default()
    }

    pub(crate) fn evaluation_result(&self) -> bool {
        self.artifacts
            .as_ref()
            .map(|s| s.evaluation_results.is_some())
            .unwrap_or_default()
    }
}

/// Configures how policies are evaluated during training.
#[derive(Serialize, Deserialize)]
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

pub(crate) enum ScheduledEvaluator<E: Env + 'static> {
    Disabled,
    Enabled {
        evaluator: Box<BestPolicyEvaluator<E>>,
        rollouts_per_evaluation: NonZeroUsize,
        progress: SharedTrainingProgress,
        avg_reward_threshold: Option<f32>,
    },
}

impl<E: Env> ScheduledEvaluator<E> {
    pub(crate) fn disabled() -> Self {
        Self::Disabled
    }

    /// Creates an evaluator scheduled using shared training progress.
    ///
    /// # Arguments
    ///
    /// * `evaluator` - Evaluates and tracks the best policy.
    /// * `rollouts_per_evaluation` - Number of training rollouts between evaluations.
    /// * `progress` - Training progress used to determine when evaluation is due.
    /// * `avg_reward_threshold` - Stop when the average episode reward reaches this value, or
    ///   `None` to evaluate without a reward-based stop condition.
    pub(crate) fn new(
        evaluator: BestPolicyEvaluator<E>,
        rollouts_per_evaluation: NonZeroUsize,
        progress: SharedTrainingProgress,
        avg_reward_threshold: Option<f32>,
    ) -> Self {
        Self::Enabled {
            evaluator: Box::new(evaluator),
            rollouts_per_evaluation,
            progress,
            avg_reward_threshold,
        }
    }

    pub(super) fn evaluate<AG: Agent<Actor: ToSafetensors>, S: Sampler<Tensor = E::Tensor>>(
        &mut self,
        runtime: &mut OnPolicyRuntime<AG, S>,
    ) -> Result<HookResult> {
        let Self::Enabled {
            evaluator,
            rollouts_per_evaluation,
            progress,
            avg_reward_threshold,
        } = self
        else {
            return Ok(HookResult::Continue);
        };
        let completed_rollouts = progress.borrow().completed_rollouts();
        if !completed_rollouts.is_multiple_of(rollouts_per_evaluation.get()) {
            return Ok(HookResult::Continue);
        }
        let evaluation_result = evaluator.evaluate(runtime)?;
        progress.borrow_mut().increase_evaluations();
        if avg_reward_threshold.is_some_and(|t| t <= evaluation_result.avg_reward()) {
            Ok(HookResult::Break)
        } else {
            Ok(HookResult::Continue)
        }
    }

    pub(super) fn finish_training<
        AG: Agent<Actor: ToSafetensors>,
        S: Sampler<Tensor = E::Tensor>,
    >(
        &mut self,
        runtime: &mut OnPolicyRuntime<AG, S>,
    ) -> Result<()> {
        let Self::Enabled {
            evaluator,
            progress,
            ..
        } = self
        else {
            return Ok(());
        };
        if progress.borrow().n_evaluations() == 0 {
            evaluator.evaluate(runtime)?;
            progress.borrow_mut().increase_evaluations();
        }
        Ok(())
    }

    pub(crate) fn avg_reward_threshold(&self) -> Option<f32> {
        match self {
            Self::Disabled => None,
            Self::Enabled {
                avg_reward_threshold,
                ..
            } => avg_reward_threshold.clone(),
        }
    }

    pub(crate) fn inference_artifacts(&self) -> bool {
        match self {
            Self::Disabled => false,
            Self::Enabled { evaluator, .. } => evaluator.inference_artifacts(),
        }
    }

    pub(crate) fn evaluation_result(&self) -> bool {
        match self {
            Self::Disabled => false,
            Self::Enabled { evaluator, .. } => evaluator.evaluation_result(),
        }
    }

    pub(crate) fn episodes_per_evaluation(&self) -> NonZero<usize> {
        todo!()
    }
}
