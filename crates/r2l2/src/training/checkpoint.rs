use r2l_agents::on_policy_algorithms::{
    a2c::{A2C, A2CHook},
    ppo::{PPO, PPOHook},
};
use r2l_distributions::learning_modules::SnapshotableLearningModule;

pub(crate) trait CheckpointAgent {
    fn learner(&self) -> &impl SnapshotableLearningModule;
}

impl<M: SnapshotableLearningModule, H: PPOHook<M>> CheckpointAgent for PPO<M, H> {
    fn learner(&self) -> &impl SnapshotableLearningModule {
        &self.lm
    }
}

impl<M: SnapshotableLearningModule, H: A2CHook<M>> CheckpointAgent for A2C<M, H> {
    fn learner(&self) -> &impl SnapshotableLearningModule {
        &self.lm
    }
}
