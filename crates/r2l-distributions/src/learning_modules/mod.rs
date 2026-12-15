use std::path::{Path, PathBuf};

use r2l_core::error::Result;
use r2l_core::on_policy::learning_module::OnPolicyLearner;

use crate::learning_modules::burn_lm::{
    BurnPolicy, PolicyValueLearner, PolicyValueLearnerSnapshot,
};
pub mod burn_lm;
pub mod candle_lm;

/// Persists and restores the trainable state of a learning module.
pub trait SnapshotableLearningModule: OnPolicyLearner + Sized {
    /// Writes learner and optimizer records to a checkpoint directory.
    ///
    /// # Arguments
    ///
    /// * `directory` - Directory in which to write the records.
    ///
    /// # Errors
    ///
    /// Returns an error if the records cannot be serialized or written.
    ///
    /// # Panics
    ///
    /// The Candle implementation is currently unimplemented and panics.
    fn save_records(&self, directory: &PathBuf) -> Result<()>;

    /// Restores learner and optimizer records into this module.
    ///
    /// # Arguments
    ///
    /// * `file` - Checkpoint file containing the saved records.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or decoded, or the records are incompatible with the learner.
    ///
    /// # Panics
    ///
    /// The Candle implementation is currently unimplemented and panics.
    fn load_weights(self, file: impl AsRef<Path>) -> Result<Self>;
}

impl<P: BurnPolicy> SnapshotableLearningModule for PolicyValueLearner<P> {
    fn save_records(&self, directory: &PathBuf) -> Result<()> {
        let file = directory.join("model.bpk");
        let snapshot = self.to_snapshot();
        snapshot.to_file(file)
    }

    fn load_weights(self, file: impl AsRef<Path>) -> Result<Self> {
        let snapshot = PolicyValueLearnerSnapshot::from_file(file)?;
        self.load_snapshot(snapshot)
    }
}

impl<P, N> SnapshotableLearningModule for candle_lm::PolicyValueLearner<P, N>
where
    Self: OnPolicyLearner,
{
    fn save_records(&self, _directory: &PathBuf) -> Result<()> {
        todo!("saving Candle learner checkpoints")
    }

    fn load_weights(self, _file: impl AsRef<Path>) -> Result<Self> {
        todo!("loading Candle learner checkpoints")
    }
}
