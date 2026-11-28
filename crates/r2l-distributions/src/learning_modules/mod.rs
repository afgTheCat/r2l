use std::path::{Path, PathBuf};

use r2l_core::error::Result;
use r2l_core::on_policy::learning_module::OnPolicyLearner;

use crate::learning_modules::burn_lm::{
    BurnPolicy, PolicyValueLearner, PolicyValueLearnerSnapshot,
};
pub mod burn_lm;
pub mod candle_lm;

// highly experimental, also kinda stupid name
pub trait SnapshotableLearningModule: OnPolicyLearner + Sized {
    fn save_records(&self, directory: &PathBuf) -> Result<()>;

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
