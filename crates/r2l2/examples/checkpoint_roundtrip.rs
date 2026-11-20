//! Run with `cargo run --manifest-path crates/r2l2/Cargo.toml --example checkpoint_roundtrip`.
mod support;

use r2l_core::HookResult;
use r2l2::builders::on_policy_hook::EvaluationSettings;
use r2l2::normalizer::NormalizerConfig;
use r2l2::{
    Checkpoint, EnvBuilderType, Error, PPOBuilder, SamplerExecutionMode, Training, TrainingLimit,
};
use r2l2::{OnPolicyAlgorithmHooks, TrainingArtifactsConfig};

fn main() -> Result<(), Error> {
    let path = std::env::args_os()
        .nth(1)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!("r2l2-example-{}", std::process::id()))
        });
    let training_artifacts = TrainingArtifactsConfig::new(".")
        .with_evaluation_results(true)
        .with_training_timings(true)
        .with_inference_artifacts(true);
    let assembly = PPOBuilder::new(support::environment, 1)?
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
        .with_training_artifacts(training_artifacts)
        .build()?;

    // the question here is, should we hide the env type?
    // OnPolicyAlgorithm<PPO<PolicyValueLearner, LearningHook<PPOSettings>>, RolloutSampler<CounterEnv>, OnPolicyTrainingHooks<CounterEnv>>

    // Execute one complete iteration using the unchanged core lifecycle contract.
    // A production integration could instead stop at this boundary through control hooks.
    let mut algorithm = assembly.into_algorithm();
    assert!(matches!(
        algorithm.hooks.init_hook(&mut algorithm.runtime),
        HookResult::Continue
    ));
    algorithm.runtime.collect()?;
    assert!(matches!(
        algorithm.hooks.post_rollout_hook(&mut algorithm.runtime),
        HookResult::Continue
    ));
    algorithm.runtime.learn()?;
    assert!(matches!(
        algorithm.hooks.post_training_hook(&mut algorithm.runtime),
        HookResult::Continue
    ));

    let assembly = Training::from_algorithm(algorithm);
    assembly.save_checkpoint(&path)?;
    drop(assembly);

    // Supply environment factories again; workers and environment state are not persisted.
    let restored =
        Checkpoint::new(&path).restore(EnvBuilderType::homogeneous(support::environment, 1)?)?;
    let mut algorithm = restored.into_algorithm();
    algorithm.train()?;
    let _finished = Training::from_algorithm(algorithm);
    println!(
        "Completed two rollouts across a checkpoint restore: {}",
        path.display()
    );
    Ok(())
}
