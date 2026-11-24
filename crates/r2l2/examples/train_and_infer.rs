//! Train a Burn policy and run the best evaluated policy in a fresh environment.
mod support;

use r2l2::{
    Error, InferenceRunner, PPOBuilder, SamplerExecutionMode, TrainingArtifactsConfig,
    TrainingLimit, normalizer::NormalizerConfig,
};

fn main() -> Result<(), Error> {
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("run");
    let mut training = PPOBuilder::new(support::environment, 1)?
        .with_burn()
        .with_seed(Some(42))
        .with_execution_mode(SamplerExecutionMode::SingleThreaded)
        .with_policy_hidden_layers(vec![4])
        .with_value_hidden_layers(vec![4])
        .with_sample_size(2)
        .with_rollout_steps(2)
        .with_total_epochs(1)
        .with_training_limit(TrainingLimit::rollouts(2))
        .with_observation_normalizer(NormalizerConfig::Enabled { clip: Some(5.0) })
        .with_avg_reward_threshold(Some(1000.0))
        .with_log_progress(false)
        .with_training_artifacts(TrainingArtifactsConfig::new(&path))
        .build()?;
    training.train()?;
    InferenceRunner::load_from_env(path, support::environment()?)?.mode_run_episode()
}
