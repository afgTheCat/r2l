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
