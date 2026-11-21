use std::{cell::RefCell, num::NonZeroUsize, path::PathBuf, rc::Rc};

use crate::builders2::training_specs::{OnPolicyLearningLimit, SamplerRolloutMode};

#[derive(Debug, Clone)]
pub struct ArtifactSettings {
    pub output_dir: PathBuf,
    pub write_evaluations: bool,
    pub write_timings: bool,
    pub save_best_policy: bool,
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
    pub fn needs_evaluator(&self) -> bool {
        self.artifacts_settings
            .as_ref()
            .is_some_and(|x| x.write_evaluations || x.save_best_policy)
    }
}
