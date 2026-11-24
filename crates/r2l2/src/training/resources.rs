use std::sync::mpsc::Sender;

use crate::{
    A2CRolloutStats, OnPolicyControlEndpoint, PPORolloutStats, artifacts::ArtifactSettings,
};

pub(super) enum RolloutReporter {
    PPO(Option<Sender<PPORolloutStats>>),
    A2C(Option<Sender<A2CRolloutStats>>),
}

pub(super) struct Resources {
    pub artifacts_settings: Option<ArtifactSettings>,
    pub log_progress: bool,
    pub rollout_reporter: RolloutReporter,
    pub on_policy_control_endpoint: Option<OnPolicyControlEndpoint>,
}

impl Resources {
    pub(super) fn ppo_rollout_sender(self) -> Option<Sender<PPORolloutStats>> {
        match self.rollout_reporter {
            RolloutReporter::PPO(sender) => sender,
            _ => unreachable!("PPO builder always holds a PPO reporter"),
        }
    }

    pub(super) fn a2c_rollout_sender(self) -> Option<Sender<A2CRolloutStats>> {
        match self.rollout_reporter {
            RolloutReporter::A2C(sender) => sender,
            _ => unreachable!("A2C builder always holds a A2C reporter"),
        }
    }

    pub fn on_policy_control_endpoint(&mut self) -> Option<OnPolicyControlEndpoint> {
        self.on_policy_control_endpoint.take()
    }
}
