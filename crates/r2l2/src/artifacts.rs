//! Files belonging to one persisted training run.
use std::{
    fs,
    path::{Path, PathBuf},
};

use r2l_core::{
    env::EnvDescription,
    error::{Error, Result},
    models::ToSafetensors,
    tensor::VecTensor,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::training::spec::{AlgorithmSpec, EvaluationSettings, NormalizerConfig};
use crate::{
    constants::{ACTOR_FILE, EVALUATIONS_FILE, NORMALIZER_FILE},
    csv_artifact::CsvArtifact,
    hooks::on_policy::{evaluation::EvaluationResult, timing::TimingRecord},
    normalizer::{NormalizerSnapshot, ObsNormalizer},
};

const BEST: &str = "best_policy";
const SCORE: &str = "score.yaml";

fn read_yaml<T: DeserializeOwned>(path: PathBuf) -> Result<T> {
    yaml_serde::from_reader(fs::File::open(path)?).map_err(Error::wrap)
}

/// One evaluated actor and the observation statistics used with it.
pub struct BestPolicyArtifacts {
    pub best_reward: f32,
    pub safetensor: Vec<u8>,
    pub normalizer_snapshot: Option<NormalizerSnapshot>,
}

impl BestPolicyArtifacts {
    fn open(dir: PathBuf, normalizer_config: &NormalizerConfig) -> Result<Option<Self>> {
        if !dir.try_exists()? {
            return Ok(None);
        }
        let best_reward: f32 = read_yaml(dir.join(SCORE))?;
        let safetensor = fs::read(dir.join(ACTOR_FILE))?;
        let normalizer_snapshot = if normalizer_config.enabled() {
            Some(read_yaml(dir.join(NORMALIZER_FILE))?)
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

/// An existing run directory and its immutable construction metadata.
/// Includes the saved best policy when one exists.
pub struct TrainingArtifacts {
    root: PathBuf,
    spec: AlgorithmSpec,
    description: EnvDescription<VecTensor>,
    pub best_policy: Option<BestPolicyArtifacts>,
}

impl TrainingArtifacts {
    /// Creates a new run under an existing parent. An existing destination is an error.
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
            best_policy: None,
            root: path.canonicalize()?,
            spec: spec.clone(),
            description: description.clone(),
        })
    }

    /// Reads the metadata and any saved best policy.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let root = path.as_ref().canonicalize()?;
        let spec: AlgorithmSpec = Self::read_yaml(root.join("spec.yaml"))?;
        let dir = root.join(BEST);
        let best_policy = BestPolicyArtifacts::open(dir, &spec.obs_normalizer_config)?;
        Ok(Self {
            best_policy,
            spec,
            description: Self::read_yaml(root.join("env.yaml"))?,
            root,
        })
    }

    fn read_yaml<T: DeserializeOwned>(path: PathBuf) -> Result<T> {
        yaml_serde::from_reader(fs::File::open(path)?).map_err(Error::wrap)
    }

    fn write_yaml(path: PathBuf, value: &impl Serialize) -> Result<()> {
        fs::write(path, yaml_serde::to_string(value).map_err(Error::wrap)?)?;
        Ok(())
    }

    pub fn spec(&self) -> &AlgorithmSpec {
        &self.spec
    }

    pub fn description(&self) -> &EnvDescription<VecTensor> {
        &self.description
    }

    pub fn path(&self) -> &Path {
        &self.root
    }

    pub fn into_writer(self, settings: WriterSettings) -> Result<ArtifactsWriter> {
        ArtifactsWriter::open(self, settings)
    }
}

/// Run directory and optional outputs.
#[derive(Debug, Clone)]
pub struct ArtifactSettings {
    pub output_dir: PathBuf,
    pub writer_settings: WriterSettings,
}

impl ArtifactSettings {
    pub fn new(output_dir: impl Into<PathBuf>) -> Self {
        Self {
            output_dir: output_dir.into(),
            writer_settings: WriterSettings::default(),
        }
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

/// Outputs to enable on a new or reopened run.
#[derive(Debug, Clone, Copy, Default)]
pub struct WriterSettings {
    pub write_evaluations: bool,
    pub write_timings: bool,
    pub save_best_policy: bool,
}

impl From<&crate::TrainingArtifactsConfig> for WriterSettings {
    fn from(config: &crate::TrainingArtifactsConfig) -> Self {
        Self {
            write_evaluations: config.evaluation_results,
            write_timings: config.training_timings,
            save_best_policy: config.inference_artifacts,
        }
    }
}

/// A single writer for a run directory.
#[derive(Default)]
pub struct ArtifactsWriter {
    best_policy: Option<PolicyOutput>,
    evaluations: Option<CsvArtifact<EvaluationResult>>,
    timings: Option<CsvArtifact<TimingRecord>>,
}

struct PolicyOutput {
    directory: PathBuf,
    normalized: bool,
    best_reward: Option<f32>,
}

impl ArtifactsWriter {
    fn open(run: TrainingArtifacts, settings: WriterSettings) -> Result<Self> {
        let best_policy = settings.save_best_policy.then(|| PolicyOutput {
            directory: run.root.join(BEST),
            normalized: run.spec.obs_normalizer_config.enabled(),
            best_reward: run.best_policy.map(|policy| policy.best_reward),
        });
        let evaluations = settings
            .write_evaluations
            .then(|| CsvArtifact::open(&run.root.join(EVALUATIONS_FILE)))
            .transpose()?;
        let timings = settings
            .write_timings
            .then(|| CsvArtifact::open(&run.root.join("timings.csv")))
            .transpose()?;
        Ok(Self {
            best_policy,
            evaluations,
            timings,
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
        let Some(output) = &mut self.best_policy else {
            return Ok(());
        };
        if !score.is_finite() || output.best_reward.is_some_and(|best| score <= best) {
            return Ok(());
        }
        if output.normalized != normalizer.is_some() {
            return Err(Error::invalid_state(
                "write best policy",
                "normalizer presence disagrees with run specification",
            ));
        }
        let actor_bytes = actor.to_safetensors()?;
        let normalizer_yaml = normalizer
            .map(|n| yaml_serde::to_string(&n.snapshot()?).map_err(Error::wrap))
            .transpose()?;
        fs::create_dir_all(&output.directory)?;
        fs::write(output.directory.join(ACTOR_FILE), actor_bytes)?;
        if let Some(yaml) = normalizer_yaml {
            fs::write(output.directory.join(NORMALIZER_FILE), yaml)?;
        }
        TrainingArtifacts::write_yaml(output.directory.join(SCORE), &score)?;
        output.best_reward = Some(score);
        Ok(())
    }
}
