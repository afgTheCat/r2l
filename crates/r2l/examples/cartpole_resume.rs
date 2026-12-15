//! Exercise Burn PPO checkpoint restoration with Gymnasium's `CartPole`.
use r2l::{
    EnvBuilderType, Error, GymEnv, GymEnvBuilder, InferenceRunner, OnPolicyBuilder, PPOBuilder,
    TrainingArtifacts, TrainingArtifactsConfig, TrainingLimit,
    normalizer::{NormalizerConfig, RewardNormalizerConfig},
    training::builder::BurnPPO,
};

fn main() -> Result<(), Error> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("run");
    let config = |path| TrainingArtifactsConfig::new(path).with_checkpoint_interval(2);
    let mut training = PPOBuilder::gym("CartPole-v1", 2)?
        .with_burn()
        .with_seed(Some(42))
        .with_total_epochs(1)
        .with_rollout_steps(8)
        .with_sample_size(8)
        .with_reward_normalizer(RewardNormalizerConfig::Enabled {
            gamma: 0.99,
            clip_reward: 10.0,
        })
        .with_observation_normalizer(NormalizerConfig::Enabled { clip: Some(10.0) })
        .with_training_limit(TrainingLimit::rollouts(4))
        .with_training_artifacts(config(path.clone()))
        .build()?;
    training.train()?;
    let run = TrainingArtifacts::load(&path)?;
    assert_eq!(run.checkpoint_rollouts().collect::<Vec<_>>(), [2, 4]);
    let continued = directory.path().join("continued");
    let mut resumed = OnPolicyBuilder::<GymEnv, BurnPPO>::from_spec(
        run.spec().clone(),
        EnvBuilderType::homogeneous(GymEnvBuilder::new("CartPole-v1"), 2)?,
    )?
    .with_training_artifacts(config(continued.clone()))
    .resume(&run, 2)?;
    assert_eq!(resumed.progress().steps_taken(), 32);
    resumed.train()?;
    assert_eq!(resumed.progress().completed_rollouts(), 4);
    assert_eq!(resumed.progress().steps_taken(), 64);
    InferenceRunner::load_from_env(continued, GymEnv::new("CartPole-v1", None)?)?.mode_run_episode()
}
