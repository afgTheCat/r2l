use std::{cell::RefCell, fs, num::NonZeroUsize, path::PathBuf, rc::Rc};

use r2l_core::error::Error;

use crate::{
    builders2::training_specs::{OnPolicyLearningLimit, SamplerRolloutMode},
    constants::{EVALUATIONS_FILE, TRAINING_TIMINGS_FILE},
    csv_artifact::CsvArtifact,
    hooks::on_policy::{Artifacts, BestPolicyWriter},
};

#[derive(Debug, Clone)]
pub struct ArtifactSettings {
    pub output_dir: PathBuf,
    pub write_evaluations: bool,
    pub write_timings: bool,
    pub save_best_policy: bool,
}

impl ArtifactSettings {
    fn to_artifacts(&self) -> Result<Artifacts, Error> {
        let dir = &self.output_dir;
        if self.save_best_policy || self.write_evaluations || self.write_timings {
            fs::create_dir_all(dir)?;
        }
        Ok(Artifacts {
            policy_writer: self.save_best_policy.then(|| BestPolicyWriter {
                output_dir: dir.clone(),
                best_reward: None,
            }),
            evaluation_results_writer: self
                .save_best_policy
                .then(|| CsvArtifact::open(&dir.join(EVALUATIONS_FILE)))
                .transpose()?,
            timing_records_writer: self
                .write_timings
                .then(|| CsvArtifact::open(&dir.join(TRAINING_TIMINGS_FILE)))
                .transpose()?,
        })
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

pub struct Resources {
    artifacts_settings: Option<ArtifactSettings>,
}

impl Resources {
    pub fn artifacts(&self) -> Result<Artifacts, Error> {
        if let Some(artifact_settings) = self.artifacts_settings.as_ref() {
            artifact_settings.to_artifacts()
        } else {
            Ok(Artifacts::default())
        }
    }

    pub fn needs_evaluator(&self) -> bool {
        self.artifacts_settings
            .as_ref()
            .is_some_and(|x| x.write_evaluations || x.save_best_policy)
    }
}
