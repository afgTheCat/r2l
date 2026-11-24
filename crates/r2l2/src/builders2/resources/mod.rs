use std::{cell::RefCell, num::NonZeroUsize, path::PathBuf, rc::Rc, sync::mpsc::Sender};

use r2l_core::error::Error;

use crate::{
    A2CRolloutStats, OnPolicyControlEndpoint, PPORolloutStats,
    builders2::training_specs::{OnPolicyLearningLimit, SamplerRolloutMode},
    training2::artifacts::WriterSettings,
};

#[derive(Debug, Clone)]
pub struct ArtifactSettings {
    pub output_dir: PathBuf,
    pub write_evaluations: bool,
    pub write_timings: bool,
    pub save_best_policy: bool,
}

impl ArtifactSettings {
    pub(super) fn writer_settings(&self) -> WriterSettings {
        WriterSettings {
            write_evaluations: self.write_evaluations,
            write_timings: self.write_timings,
            save_best_policy: self.save_best_policy,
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
    pub fn ppo_rollout_sender(self) -> Result<Option<Sender<PPORolloutStats>>, Error> {
        match self.rollout_reporter {
            RolloutReporter::PPO(ppo) => Ok(ppo),
            _ => todo!(),
        }
    }

    pub fn a2c_rollout_sender(self) -> Result<Option<Sender<A2CRolloutStats>>, Error> {
        match self.rollout_reporter {
            RolloutReporter::A2C(a2c) => Ok(a2c),
            _ => todo!(),
        }
    }

    pub fn on_policy_control_endpoint(&mut self) -> Option<OnPolicyControlEndpoint> {
        self.on_policy_control_endpoint.take()
    }
}
