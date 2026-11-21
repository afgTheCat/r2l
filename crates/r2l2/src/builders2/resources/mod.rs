use std::{cell::RefCell, num::NonZeroUsize, path::PathBuf, rc::Rc};

use crate::builders2::training_specs::{OnPolicyLearningLimit, SamplerRolloutMode};

#[derive(Debug, Clone)]
pub(super) struct ArtifactSettings {
    output_dir: PathBuf,
    write_evaluations: bool,
    write_timings: bool,
    save_best_policy: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct TrainingCounters {
    completed_rollouts: usize,
    steps_taken: usize,
    n_evaluations: usize,
}

#[derive(Debug, Clone)]
pub struct TrainingProgress {
    counters: TrainingCounters,
    training_limit: OnPolicyLearningLimit,
    total_rollouts: Option<usize>,
    n_envs: NonZeroUsize,
}

pub type SharedTrainingProgress = Rc<RefCell<TrainingProgress>>;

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
