//! Files belonging to one persisted training run.
mod writer;
use std::{
    ffi::OsString,
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
};

use r2l_core::{
    env::EnvDescription,
    error::{Error, Result},
    tensor::VecTensor,
};
use serde::{Serialize, de::DeserializeOwned};
pub use writer::{ArtifactsWriter, WriterSettings};

use super::spec::AlgorithmSpec;
use crate::{
    constants::{ACTOR_FILE, NORMALIZER_FILE},
    normalizer::NormalizerSnapshot,
};

const BEST: &str = "best_policy";
const PREVIOUS: &str = ".best_policy.previous";
const SCORE: &str = "score.yaml";

/// One evaluated actor and the observation statistics used with it.
pub struct BestPolicyArtifacts {
    pub safetensor: Vec<u8>,
    pub normalizer_snapshot: Option<NormalizerSnapshot>,
}

/// An existing run directory and its immutable construction metadata.
/// Policy and checkpoint payloads are read only when requested.
pub struct TrainingArtifacts {
    root: PathBuf,
    spec: AlgorithmSpec,
    description: EnvDescription<VecTensor>,
}

impl TrainingArtifacts {
    /// Creates a new run under an existing parent. An existing destination is an error.
    pub fn create(
        path: impl AsRef<Path>,
        spec: AlgorithmSpec,
        description: EnvDescription<VecTensor>,
    ) -> Result<Self> {
        let path = path.as_ref();
        let spec_yaml = yaml_serde::to_string(&spec).map_err(Error::wrap)?;
        let env_yaml = yaml_serde::to_string(&description).map_err(Error::wrap)?;
        fs::create_dir(path)?;
        fs::write(path.join("env.yaml"), env_yaml)?;
        fs::write(path.join("spec.yaml"), spec_yaml)?;
        Ok(Self {
            root: path.canonicalize()?,
            spec,
            description,
        })
    }

    /// Reads the run metadata independently of which optional outputs exist.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let root = path.as_ref().canonicalize()?;
        Ok(Self {
            spec: Self::read_yaml(root.join("spec.yaml"))?,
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

    fn best_directory(&self) -> Result<Option<PathBuf>> {
        for name in [BEST, PREVIOUS] {
            let path = self.root.join(name);
            if path.try_exists()? {
                return Ok(Some(path));
            }
        }
        Ok(None)
    }

    pub fn load_best_policy(&self) -> Result<BestPolicyArtifacts> {
        let dir = self
            .best_directory()?
            .ok_or_else(|| Error::invalid_state("load best policy", "no best policy saved"))?;
        let normalizer_snapshot = if self.normalized() {
            Some(Self::read_yaml(dir.join(NORMALIZER_FILE))?)
        } else {
            None
        };
        Ok(BestPolicyArtifacts {
            safetensor: fs::read(dir.join(ACTOR_FILE))?,
            normalizer_snapshot,
        })
    }

    fn normalized(&self) -> bool {
        matches!(
            self.spec.obs_normalizer_config,
            super::spec::NormalizerConfig::Enabled { .. }
        )
    }

    pub fn into_writer(self, settings: WriterSettings) -> Result<ArtifactsWriter> {
        ArtifactsWriter::open(self, settings)
    }
}
