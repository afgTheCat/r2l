use std::path::PathBuf;

use r2l_core::{
    env::normalizer::NormalizerSnapshot, error::Result, running_mean::RunningMeanStdF32,
};
use r2l_distributions::learning_modules::burn_lm::PolicyValueLearnerSnapshot;
use serde::{Deserialize, Serialize};

use crate::{AlgorithmConfig, OnPolicyConfig, OnPolicyRecipe, hooks::progress::TrainingCounters};

const RECIPE_FILE: &str = "recipe.yaml";
const STATE_FILE: &str = "state.yaml";
const LEARNER_FILE: &str = "learner.bpk";

#[derive(Serialize, Deserialize)]
struct TrainingState {
    progress: TrainingCounters,
    observation_normalizer: Option<NormalizerSnapshot>,
    reward_statistics: Option<RunningMeanStdF32>,
    best_reward: Option<f32>,
}

struct BurnSnapshot {
    on_policy_config: OnPolicyConfig,
    algo_config: AlgorithmConfig,
    snapshot: PolicyValueLearnerSnapshot,
}

impl BurnSnapshot {
    fn read(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        let builder_path = path.join(RECIPE_FILE);
        let recipe = OnPolicyRecipe::try_from_path(builder_path)?;
        todo!()
    }
}
