//! Files belonging to one persisted training run.
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Write},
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
    training::spec::{AlgorithmSpec, BackendConfig, NormalizerConfig},
};
use crate::{
    RolloutReport,
    normalizer::{NormalizerSnapshot, ObsNormalizer},
};

const RESULTS_FILE: &str = "results.jsonl";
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
    serialize_results: bool,
    pub(crate) inference_artifacts: bool,
    checkpoint_interval: Option<NonZeroUsize>,
}

impl TrainingArtifactsConfig {
    /// Enables training results and best-policy output.
    ///
    /// # Arguments
    ///
    /// * `output_dir` - Directory in which training artifacts will be written.
    pub fn new(output_dir: impl Into<PathBuf>) -> Self {
        Self {
            output_dir: Self::resolve_and_validate_output_dir(output_dir.into()),
            serialize_results: true,
            inference_artifacts: true,
            checkpoint_interval: None,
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

    /// Controls persistence of the same training results delivered to live consumers.
    ///
    /// # Arguments
    ///
    /// * `enabled` - Append one JSON object per completed update to `results.jsonl`.
    #[must_use]
    pub fn with_serialize_results(mut self, enabled: bool) -> Self {
        self.serialize_results = enabled;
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

    /// Returns the path to the Burn checkpoint containing the policy and value weights.
    /// Pass it to `with_initial_weights` to initialize a fresh PPO run.
    ///
    /// # Arguments
    ///
    /// * `rollout` - Saved rollout number returned by [`Self::checkpoint_rollouts`].
    ///
    /// # Errors
    ///
    /// Returns an error if the rollout was absent when the run was loaded.
    pub fn checkpoint_weights(&self, rollout: usize) -> Result<PathBuf> {
        Ok(self.checkpoint_dir(rollout)?.join(MODEL))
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
            .load_weights(self.checkpoint_weights(rollout)?)
    }

    pub(crate) fn checkpoint_state(&self, rollout: usize) -> Result<CheckpointState> {
        Self::read_yaml(self.checkpoint_dir(rollout)?.join("state.yaml"))
    }

    fn checkpoint_dir(&self, rollout: usize) -> Result<&Path> {
        let dir = self.checkpoints.get(&rollout).ok_or_else(|| {
            Error::invalid_state(
                "locate checkpoint",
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
    results: Option<fs::File>,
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
        let results = settings
            .serialize_results
            .then(|| Self::open_results(&run.root.join(RESULTS_FILE)))
            .transpose()?;
        Ok(Self {
            checkpoint_writer,
            best_policy,
            results,
        })
    }

    fn open_results(path: &Path) -> Result<fs::File> {
        let file = fs::OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(path)?;
        let mut reader = BufReader::new(&file);
        let mut line = String::new();
        while reader.read_line(&mut line)? != 0 {
            serde_json::from_str::<RolloutReport>(&line).map_err(Error::wrap)?;
            if !line.ends_with('\n') {
                return Err(Error::invalid_state(
                    "append training results",
                    "incomplete JSONL record",
                ));
            }
            line.clear();
        }
        Ok(file)
    }

    pub(crate) fn needs_evaluator(&self) -> bool {
        self.best_policy.is_some()
    }

    pub(crate) fn records_results(&self) -> bool {
        self.results.is_some()
    }

    pub(crate) fn write_result(&mut self, result: &RolloutReport) -> Result<()> {
        if let Some(file) = &mut self.results {
            let mut line = serde_json::to_vec(result).map_err(Error::wrap)?;
            line.push(b'\n');
            file.write_all(&line)?;
        }
        Ok(())
    }

    pub(crate) fn write_best_policy(
        &mut self,
        score: f32,
        actor: impl ToSafetensors,
        normalizer: Option<ObsNormalizer>,
    ) -> Result<()> {
        if let Some(output) = &mut self.best_policy {
            output.write(score, actor, normalizer)?;
        }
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
