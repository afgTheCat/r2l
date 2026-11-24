use std::{cell::RefCell, num::NonZeroUsize, path::PathBuf, rc::Rc, sync::mpsc::Sender};

use super::artifacts::WriterSettings;
use super::spec::{OnPolicyLearningLimit, SamplerRolloutMode};
use crate::{A2CRolloutStats, OnPolicyControlEndpoint, PPORolloutStats};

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

#[derive(Debug, Clone, Default)]
pub struct TrainingCounters {
    pub completed_rollouts: usize,
    pub steps_taken: usize,
    pub n_evaluations: usize,
}

// TODO: stupid name tbh
#[derive(Debug, Clone)]
pub struct TrainingProgress {
    pub counters: TrainingCounters,
    pub training_limit: OnPolicyLearningLimit,
    pub total_rollouts: Option<usize>,
    pub n_envs: NonZeroUsize,
}

pub type SharedTrainingProgress = Rc<RefCell<TrainingProgress>>;

// TODO: eventually we will replace the old impl with the new one
pub fn shared_progress_to_legacy(
    progress: SharedTrainingProgress,
) -> crate::hooks::progress::SharedTrainingProgress {
    todo!()
}

impl TrainingProgress {
    pub fn shared(
        training_limit: OnPolicyLearningLimit,
        rollout_mode: SamplerRolloutMode,
        n_envs: NonZeroUsize,
    ) -> SharedTrainingProgress {
        let total_rollouts = match training_limit {
            OnPolicyLearningLimit::RolloutBound { total_rollouts } => Some(total_rollouts.get()),
            OnPolicyLearningLimit::TotalStepBound { total_steps } => match rollout_mode {
                SamplerRolloutMode::StepBound { n_steps } => n_steps
                    .checked_mul(n_envs)
                    .map(|steps| total_steps.get().div_ceil(steps.get())),
                SamplerRolloutMode::EpisodeBound { .. } => None,
            },
        };
        let progress = Self {
            counters: TrainingCounters::default(),
            training_limit,
            total_rollouts,
            n_envs,
        };
        Rc::new(RefCell::new(progress))
    }
}

pub enum RolloutReporter {
    PPO(Option<Sender<PPORolloutStats>>),
    A2C(Option<Sender<A2CRolloutStats>>),
}

pub struct Resources {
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
