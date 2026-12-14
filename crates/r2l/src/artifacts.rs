//! Files belonging to one persisted training run.
use std::{
    collections::BTreeMap,
    fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

use r2l_core::{
    env::EnvDescription,
    error::{Error, Result},
    models::ToSafetensors,
    tensor::{R2lTensor, VecTensor},
};
use r2l_distributions::learning_modules::{
    SnapshotableLearningModule, burn_lm::PolicyValueLearner,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::{
    InferencePolicy, TrainingProgress,
    training::spec::{AlgorithmSpec, BackendConfig, EvaluationSettings, NormalizerConfig},
};
use crate::{
    csv_artifact::CsvArtifact,
    hooks::on_policy::{evaluation::EvaluationResult, timing::TimingRecord},
    normalizer::{NormalizerSnapshot, ObsNormalizer},
};

const EVALUATIONS_FILE: &str = "evaluations.csv";
const ACTOR_FILE: &str = "actor.safetensors";
const NORMALIZER_FILE: &str = "normalizer.yaml";

#[derive(Serialize, Deserialize)]
pub(crate) struct CheckpointState {
    pub progress: TrainingProgress,
    pub observation: Option<NormalizerSnapshot>,
    pub rewards: Option<r2l_core::running_mean::RunningMeanStdF32>,
}

const CHECKPOINTS: &str = "checkpoints";
const MODEL: &str = "model.bpk";
const BEST: &str = "best_policy";
const SCORE: &str = "score.yaml";

/// Selects the artifacts produced during training and where they are written.
#[derive(Clone, Serialize, Deserialize)]
pub struct TrainingArtifactsConfig {
    pub(crate) output_dir: PathBuf,
    pub(crate) evaluation_results: bool,
    pub(crate) training_timings: bool,
    pub(crate) inference_artifacts: bool,
    checkpoint_interval: Option<NonZeroUsize>,
    pub(crate) evaluation_settings: EvaluationSettings,
}

impl TrainingArtifactsConfig {
    /// Enables evaluation results, timing records, and best-policy output.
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
            checkpoint_interval: None,
            evaluation_settings: EvaluationSettings::default(),
        }
    }

    /// Saves a Burn learner checkpoint after every `rollouts` completed training rollouts.
    /// Checkpointing is disabled by default.
    ///
    /// # Panics
    ///
    /// Panics if `rollouts` is zero.
    #[must_use]
    pub fn with_checkpoint_interval(mut self, rollouts: usize) -> Self {
        self.checkpoint_interval =
            Some(NonZeroUsize::new(rollouts).expect("checkpoint interval must be positive"));
        self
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

/// One evaluated actor and the observation statistics used with it.
pub struct BestPolicyArtifacts {
    /// Mean evaluation reward that selected this policy.
    pub best_reward: f32,
    /// Serialized actor weights in safetensors format.
    pub safetensor: Vec<u8>,
    /// Observation statistics paired with the actor when normalization was enabled.
    pub normalizer_snapshot: Option<NormalizerSnapshot>,
}

impl BestPolicyArtifacts {
    fn open(dir: PathBuf, normalizer_config: &NormalizerConfig) -> Result<Option<Self>> {
        if !dir.try_exists()? {
            return Ok(None);
        }
        let best_reward: f32 = TrainingArtifacts::read_yaml(dir.join(SCORE))?;
        let safetensor = fs::read(dir.join(ACTOR_FILE))?;
        let normalizer_snapshot = if normalizer_config.enabled() {
            Some(TrainingArtifacts::read_yaml(dir.join(NORMALIZER_FILE))?)
        } else {
            None
        };
        Ok(Some(Self {
            best_reward,
            safetensor,
            normalizer_snapshot,
        }))
    }
}

/// Construction metadata and available checkpoint rollout numbers for one run.
pub struct TrainingArtifacts {
    root: PathBuf,
    spec: AlgorithmSpec,
    description: EnvDescription<VecTensor>,
    checkpoints: BTreeMap<usize, PathBuf>,
}

impl TrainingArtifacts {
    /// Creates a new run under an existing parent. An existing destination is an error.
    ///
    /// # Arguments
    ///
    /// * `path` - New run directory under an existing parent.
    /// * `spec` - Training specification written to `spec.yaml`.
    /// * `description` - Environment spaces written to `env.yaml`.
    ///
    /// # Errors
    ///
    /// Returns an error if metadata serialization fails or the directory or files cannot be created or accessed.
    pub fn create(
        path: impl AsRef<Path>,
        spec: &AlgorithmSpec,
        description: &EnvDescription<VecTensor>,
    ) -> Result<Self> {
        let path = path.as_ref();
        let spec_yaml = yaml_serde::to_string(spec).map_err(Error::wrap)?;
        let env_yaml = yaml_serde::to_string(description).map_err(Error::wrap)?;
        fs::create_dir(path)?;
        fs::write(path.join("env.yaml"), env_yaml)?;
        fs::write(path.join("spec.yaml"), spec_yaml)?;
        Ok(Self {
            root: path.canonicalize()?,
            spec: spec.clone(),
            description: description.clone(),
            checkpoints: BTreeMap::new(),
        })
    }

    /// Opens the run metadata and indexes checkpoint directories without reading model weights.
    ///
    /// # Arguments
    ///
    /// * `path` - Run directory containing `spec.yaml` and `env.yaml`.
    ///
    /// # Errors
    ///
    /// Returns an error if the metadata cannot be read or decoded, the checkpoint directory cannot be indexed,
    /// or multiple checkpoint directories identify the same rollout.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let root = path.as_ref().canonicalize()?;
        Ok(Self {
            spec: Self::read_yaml(root.join("spec.yaml"))?,
            description: Self::read_yaml(root.join("env.yaml"))?,
            checkpoints: Self::discover_checkpoints(&root)?,
            root,
        })
    }

    fn discover_checkpoints(root: &Path) -> Result<BTreeMap<usize, PathBuf>> {
        let mut checkpoints = BTreeMap::new();
        let entries = match fs::read_dir(root.join(CHECKPOINTS)) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(checkpoints),
            Err(err) => return Err(err.into()),
        };
        for entry in entries {
            let entry = entry?;
            let name = entry.file_name();
            let Some(number) = name.to_str().and_then(|s| s.strip_prefix("rollout-")) else {
                continue;
            };
            let Ok(rollout) = number.parse::<usize>() else {
                continue;
            };
            if !entry.file_type()?.is_dir() || !entry.path().join(MODEL).try_exists()? {
                continue;
            }
            if checkpoints.insert(rollout, entry.path()).is_some() {
                return Err(Error::invalid_state(
                    "open checkpoints",
                    format!("duplicate rollout {rollout}"),
                ));
            }
        }
        Ok(checkpoints)
    }

    fn read_yaml<T: DeserializeOwned>(path: PathBuf) -> Result<T> {
        yaml_serde::from_reader(fs::File::open(path)?).map_err(Error::wrap)
    }

    fn write_yaml(path: PathBuf, value: &impl Serialize) -> Result<()> {
        fs::write(path, yaml_serde::to_string(value).map_err(Error::wrap)?)?;
        Ok(())
    }

    /// Returns the training specification stored with the run.
    pub fn spec(&self) -> &AlgorithmSpec {
        &self.spec
    }

    /// Returns the saved observation and action spaces.
    pub fn description(&self) -> &EnvDescription<VecTensor> {
        &self.description
    }

    /// Returns the canonical path to the run directory.
    pub fn path(&self) -> &Path {
        &self.root
    }

    /// Opens the selected outputs in this run’s directory.
    ///
    /// # Arguments
    ///
    /// * `settings` - Selects which outputs to write and the checkpoint interval.
    ///
    /// # Errors
    ///
    /// Returns an error if existing artifacts cannot be opened or validated, or if checkpointing is enabled for Candle.
    pub fn into_writer(self, settings: &TrainingArtifactsConfig) -> Result<ArtifactsWriter> {
        ArtifactsWriter::open(&self, settings)
    }

    /// Saved rollout numbers in ascending order as of the last load.
    pub fn checkpoint_rollouts(&self) -> impl Iterator<Item = usize> + '_ {
        self.checkpoints.keys().copied()
    }

    /// Loads the winning actor and its observation statistics for inference.
    ///
    /// # Errors
    ///
    /// Returns an error if the run has no saved best policy, its files are unreadable, or the actor cannot be reconstructed.
    pub fn load_best_policy<T: R2lTensor>(&self) -> Result<InferencePolicy<T>> {
        let policy =
            BestPolicyArtifacts::open(self.root.join(BEST), &self.spec.obs_normalizer_config)?
                .ok_or_else(|| {
                    Error::invalid_state("load inference policy", "no best policy saved")
                })?;
        InferencePolicy::from_artifacts(self, policy)
    }

    /// Rebuilds the Burn learner and restores its policy, value network, and optimizer.
    ///
    /// # Arguments
    ///
    /// * `rollout` - Saved rollout number returned by `checkpoint_rollouts`.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend is not Burn, the rollout is unavailable, or the learner or its records cannot be restored.
    pub fn load_burn_learner(&self, rollout: usize) -> Result<PolicyValueLearner> {
        self.spec
            .try_burn_learner(&self.description)?
            .load_weights(self.checkpoint_dir(rollout)?.join(MODEL))
    }

    pub(crate) fn checkpoint_state(&self, rollout: usize) -> Result<CheckpointState> {
        Self::read_yaml(self.checkpoint_dir(rollout)?.join("state.yaml"))
    }

    fn checkpoint_dir(&self, rollout: usize) -> Result<&Path> {
        let dir = self.checkpoints.get(&rollout).ok_or_else(|| {
            Error::invalid_state(
                "load Burn learner",
                format!("no checkpoint for rollout {rollout}"),
            )
        })?;
        Ok(dir)
    }
}

struct BestPolicyWriter {
    directory: PathBuf,
    normalized: bool,
    best_reward: Option<f32>,
}

impl BestPolicyWriter {
    fn write(
        &mut self,
        score: f32,
        actor: impl ToSafetensors,
        normalizer: Option<ObsNormalizer>,
    ) -> Result<()> {
        if !score.is_finite() || self.best_reward.is_some_and(|best| score <= best) {
            return Ok(());
        }
        // TODO: probably redundant check!
        if self.normalized != normalizer.is_some() {
            return Err(Error::invalid_state(
                "write best policy",
                "normalizer presence disagrees with run specification",
            ));
        }
        let actor_bytes = actor.to_safetensors()?;
        let normalizer_yaml = normalizer
            .map(|n| yaml_serde::to_string(&n.snapshot()?).map_err(Error::wrap))
            .transpose()?;
        fs::create_dir_all(&self.directory)?;
        fs::write(self.directory.join(ACTOR_FILE), actor_bytes)?;
        if let Some(yaml) = normalizer_yaml {
            fs::write(self.directory.join(NORMALIZER_FILE), yaml)?;
        }
        TrainingArtifacts::write_yaml(self.directory.join(SCORE), &score)?;
        self.best_reward = Some(score);
        Ok(())
    }
}

struct CheckpointWriter {
    dir: PathBuf,
    interval: NonZeroUsize,
}

impl CheckpointWriter {
    fn write<E: r2l_core::env::Env + 'static>(
        &self,
        module: &impl SnapshotableLearningModule,
        state: &TrainingProgress,
        sampler: &crate::OnPolicySampler<E>,
    ) -> Result<()> {
        let rollout = state.completed_rollouts();
        if !rollout.is_multiple_of(self.interval.get()) {
            return Ok(());
        }
        fs::create_dir_all(&self.dir)?;
        let staging = tempfile::tempdir_in(&self.dir)?;
        module.save_records(&staging.path().to_owned())?;
        let checkpoint = CheckpointState {
            progress: state.clone(),
            observation: sampler.obs_normalizer().map(|n| n.snapshot()).transpose()?,
            rewards: sampler
                .reward_normalizer
                .as_ref()
                .map(|n| n.return_rms.clone()),
        };
        TrainingArtifacts::write_yaml(staging.path().join("state.yaml"), &checkpoint)?;
        fs::rename(staging.path(), self.dir.join(format!("rollout-{rollout}")))?;
        Ok(())
    }
}

/// A single writer for a run directory.
#[derive(Default)]
pub struct ArtifactsWriter {
    checkpoint_writer: Option<CheckpointWriter>,
    best_policy: Option<BestPolicyWriter>,
    evaluations: Option<CsvArtifact<EvaluationResult>>,
    timings: Option<CsvArtifact<TimingRecord>>,
}

impl ArtifactsWriter {
    pub(crate) fn open(
        run: &TrainingArtifacts,
        settings: &TrainingArtifactsConfig,
    ) -> Result<Self> {
        let checkpoint_writer = if let Some(interval) = settings.checkpoint_interval {
            if !matches!(run.spec.backend, BackendConfig::Burn(_)) {
                return Err(Error::invalid_state(
                    "enable checkpoints",
                    "checkpoint writing currently requires Burn",
                ));
            }
            Some(CheckpointWriter {
                dir: run.root.join(CHECKPOINTS),
                interval,
            })
        } else {
            None
        };
        let best_policy = if settings.inference_artifacts {
            let directory = run.root.join(BEST);
            let best_reward = if directory.try_exists()? {
                Some(TrainingArtifacts::read_yaml(directory.join(SCORE))?)
            } else {
                None
            };
            Some(BestPolicyWriter {
                directory,
                normalized: run.spec.obs_normalizer_config.enabled(),
                best_reward,
            })
        } else {
            None
        };
        let evaluations = settings
            .evaluation_results
            .then(|| CsvArtifact::open(&run.root.join(EVALUATIONS_FILE)))
            .transpose()?;
        let timings = settings
            .training_timings
            .then(|| CsvArtifact::open(&run.root.join("timings.csv")))
            .transpose()?;
        Ok(Self {
            best_policy,
            evaluations,
            timings,
            checkpoint_writer,
        })
    }

    pub(crate) fn needs_evaluator(&self) -> bool {
        self.evaluations.is_some() || self.best_policy.is_some()
    }

    pub(crate) fn records_timings(&self) -> bool {
        self.timings.is_some()
    }

    pub(crate) fn write_timing(&mut self, record: Option<TimingRecord>) -> Result<()> {
        let Some(csv) = &mut self.timings else {
            return Ok(());
        };
        let Some(record) = record else {
            return Ok(());
        };
        csv.write(&record)
    }

    pub(crate) fn write_evaluation(
        &mut self,
        record: EvaluationResult,
        actor: impl ToSafetensors,
        normalizer: Option<ObsNormalizer>,
    ) -> Result<()> {
        if let Some(csv) = &mut self.evaluations {
            csv.write(&record)?;
        }
        let score = record.avg_reward();
        if let Some(output) = &mut self.best_policy {
            output.write(score, actor, normalizer)?;
        };
        Ok(())
    }

    pub(crate) fn write_checkpoint<
        E: r2l_core::env::Env + 'static,
        M: SnapshotableLearningModule,
    >(
        &mut self,
        module: &M,
        state: &TrainingProgress,
        sampler: &crate::OnPolicySampler<E>,
    ) -> Result<()> {
        if let Some(checkpoint_writer) = &self.checkpoint_writer {
            checkpoint_writer.write(module, state, sampler)?;
        }
        Ok(())
    }
}
