use std::{cell::RefCell, fs, num::NonZeroUsize, path::PathBuf, rc::Rc, sync::mpsc::Sender};

use r2l_core::error::Error;

use super::spec::{OnPolicyLearningLimit, SamplerRolloutMode};
use crate::{
    A2CRolloutStats, OnPolicyControlEndpoint, PPORolloutStats,
    constants::{EVALUATIONS_FILE, TRAINING_TIMINGS_FILE},
    csv_artifact::CsvArtifact,
    hooks::on_policy::{ArtifactsWriter, BestPolicyWriter},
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
    pub fn to_artifacts(&self) -> Result<ArtifactsWriter, Error> {
        let dir = &self.output_dir;
        if self.save_best_policy || self.write_evaluations || self.write_timings {
            fs::create_dir_all(dir)?;
        }
        Ok(ArtifactsWriter {
            policy_writer: self.save_best_policy.then(|| BestPolicyWriter {
                output_dir: dir.clone(),
                best_reward: None,
            }),
            evaluation_results_writer: self
                .write_evaluations
                .then(|| CsvArtifact::open(&dir.join(EVALUATIONS_FILE)))
                .transpose()?,
            timing_records_writer: self
                .write_timings
                .then(|| CsvArtifact::open(&dir.join(TRAINING_TIMINGS_FILE)))
                .transpose()?,
        })
    }
}

struct ArtifactSettings2 {
    pub output_dir: PathBuf,
    pub writer_settings: WriterSettings,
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
    pub artifacts_settings: Option<ArtifactSettings2>,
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
