#[path = "../examples/support/mod.rs"]
mod support;

use r2l2::{
    CandleDeviceConfig, TrainingLimit,
    builders2::{
        A2CBuilder, PPOBuilder,
        training_specs::{AgentConfig, BackendConfig, SamplerRolloutMode},
    },
};

#[test]
fn ppo_preserves_settings_across_backend_switches() {
    let builder = || {
        PPOBuilder::new(support::environment, 1)
            .unwrap()
            .with_total_epochs(1)
            .with_target_kl(Some(0.02))
            .with_seed(Some(42))
            .with_rollout_episodes(2)
            .with_rollout_steps(4)
            .with_log_progress(false)
            .with_sample_size(4)
            .with_training_limit(TrainingLimit::rollouts(1))
    };
    let mut burn = builder().with_burn().build().unwrap();
    burn.train().unwrap();
    let spec = burn.spec();
    assert!(matches!(spec.backend, BackendConfig::Burn(_)));
    assert!(
        matches!(&spec.agent_config, AgentConfig::PPO(p) if p.target_kl == Some(0.02) && p.total_epochs.get() == 1)
    );
    assert!(
        matches!(spec.sampler_rollout_mode, SamplerRolloutMode::StepBound { n_steps } if n_steps.get() == 4)
    );
    assert_eq!(spec.seed, Some(42));

    let mut candle = builder()
        .with_burn()
        .with_candle(CandleDeviceConfig::Cpu)
        .build()
        .unwrap();
    assert!(matches!(
        candle.spec().backend,
        BackendConfig::Candle(CandleDeviceConfig::Cpu)
    ));
    candle.train().unwrap();
}

#[test]
fn a2c_runs_on_both_backends() {
    let builder = || {
        A2CBuilder::new(support::environment, 1)
            .unwrap()
            .with_rollout_steps(4)
            .with_sample_size(4)
            .with_log_progress(false)
            .with_training_limit(TrainingLimit::rollouts(1))
    };
    let mut candle = builder().build().unwrap();
    assert!(matches!(candle.spec().agent_config, AgentConfig::A2C));
    candle.train().unwrap();
    builder().with_burn().build().unwrap().train().unwrap();
}

#[test]
fn builders_write_the_same_loadable_run_layout() {
    let parent = tempfile::tempdir().unwrap();
    let first = parent.path().join("builders");
    let second = parent.path().join("builders2");

    r2l2::PPOBuilder::new(support::environment, 1)
        .unwrap()
        .with_training_artifacts(r2l2::TrainingArtifactsConfig::new(&first))
        .with_rollout_steps(4)
        .with_sample_size(4)
        .with_training_limit(TrainingLimit::rollouts(1))
        .build()
        .unwrap()
        .into_algorithm()
        .train()
        .unwrap();
    PPOBuilder::new(support::environment, 1)
        .unwrap()
        .with_burn()
        .with_observation_normalizer(r2l2::normalizer::NormalizerConfig::Enabled {
            clip: Some(5.0),
        })
        .with_training_artifacts(r2l2::TrainingArtifactsConfig::new(&second))
        .with_rollout_steps(4)
        .with_sample_size(4)
        .with_training_limit(TrainingLimit::rollouts(1))
        .build()
        .unwrap()
        .train()
        .unwrap();

    for path in [first, second] {
        assert!(path.join("spec.yaml").is_file());
        assert!(path.join("env.yaml").is_file());
        assert!(path.join("best_policy/score.yaml").is_file());
        r2l2::InferencePolicy::<r2l2::VecTensor>::load(&path).unwrap();
        assert!(path.join("timings.csv").metadata().unwrap().len() > 0);
        assert!(path.join("evaluations.csv").metadata().unwrap().len() > 0);
    }
}
