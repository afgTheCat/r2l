use std::{
    fs,
    path::PathBuf,
    rc::Rc,
    sync::atomic::{AtomicUsize, Ordering},
};

use r2l_core::{
    HookResult, env::EnvBuilderType, models::ToSafetensors,
    on_policy::algorithm::OnPolicyAlgorithmHooks,
};

use super::*;
use crate::{
    A2CBuilder, ObsNormalizerConfig, PPOBuilder, RewardNormalizerConfig, SamplerExecutionMode,
    TrainingLimit,
};

#[path = "../../examples/support/mod.rs"]
mod support;
use support::{CounterEnv, environment};

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "r2l2-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn builder() -> crate::PPOBuilder<CounterEnv, crate::BurnBackendConfig> {
    PPOBuilder::new(environment, 1)
        .unwrap()
        .with_burn()
        .with_seed(Some(42))
        .with_execution_mode(SamplerExecutionMode::SingleThreaded)
        .with_rollout_steps(2)
        .with_sample_size(2)
        .with_total_epochs(1)
        .with_training_limit(TrainingLimit::rollouts(2))
        .with_policy_hidden_layers(vec![4])
        .with_value_hidden_layers(vec![4])
        .with_log_progress(false)
        .with_observation_normalizer(ObsNormalizerConfig::Enabled { clip: Some(5.0) })
        .with_reward_normalizer(RewardNormalizerConfig::Enabled {
            gamma: 0.98,
            clip_reward: 10.0,
        })
        .with_avg_reward_threshold(Some(1000.0))
}

#[test]
fn build_execute_save_restore_and_resume_preserves_shared_state() {
    let training = builder().build().unwrap();
    assert!(training.recipe().config.seed.is_none());
    let normalizer = training.sampler.obs_normalizer().unwrap();
    assert!(
        normalizer
            .shares_statistics_with(&training.hooks.evaluator.observation_normalizer().unwrap())
    );
    assert!(Rc::ptr_eq(
        &training.agent.hooks.progress,
        &training.hooks.progress
    ));

    // Pause at the completed-iteration boundary, halfway through the configured run.
    let mut algorithm = training.into_algorithm();
    assert!(matches!(
        algorithm.hooks.init_hook(&mut algorithm.runtime),
        HookResult::Continue
    ));
    algorithm.runtime.collect().unwrap();
    assert!(matches!(
        algorithm.hooks.post_rollout_hook(&mut algorithm.runtime),
        HookResult::Continue
    ));
    algorithm.runtime.learn().unwrap();
    assert!(matches!(
        algorithm.hooks.post_training_hook(&mut algorithm.runtime),
        HookResult::Continue
    ));
    let training = Training::from_algorithm(algorithm);
    assert_eq!(training.hooks.progress.borrow().completed_rollouts(), 1);
    assert!(normalizer.shares_statistics_with(&training.sampler.obs_normalizer().unwrap()));
    let expected_normalizer = yaml_serde::to_value(normalizer.snapshot().unwrap()).unwrap();
    let expected_policy = training.agent.actor().to_safetensors().unwrap();
    let expected_progress =
        yaml_serde::to_value(training.hooks.progress.borrow().counters()).unwrap();
    let expected_rewards = yaml_serde::to_value(
        training
            .sampler
            .hook()
            .reward_normalizer
            .as_ref()
            .unwrap()
            .statistics(),
    )
    .unwrap();

    let directory = Directory::new();
    let path = directory.0.join("checkpoint");
    training.save_checkpoint(&path).unwrap();
    assert!(training.save_checkpoint(&path).is_err());
    let state: yaml_serde::Value =
        yaml_serde::from_str(&fs::read_to_string(path.join("state.yaml")).unwrap()).unwrap();
    let saved_normalizer: crate::normalizer::NormalizerSnapshot =
        yaml_serde::from_value(state["observation_normalizer"].clone()).unwrap();
    assert_eq!(
        yaml_serde::to_value(saved_normalizer).unwrap(),
        expected_normalizer
    );
    let recipe = fs::read_to_string(path.join("builder.yaml")).unwrap();
    let recipe: yaml_serde::Value = yaml_serde::from_str(&recipe).unwrap();
    assert!(recipe["recipe"]["config"]["seed"].is_null());

    let checkpoint = Checkpoint::new(&path);
    assert!(
        checkpoint
            .restore(EnvBuilderType::homogeneous(environment, 2).unwrap())
            .is_err()
    );
    let restored = checkpoint
        .restore(EnvBuilderType::homogeneous(environment, 1).unwrap())
        .unwrap();
    let restored_normalizer = restored.sampler.obs_normalizer().unwrap();
    assert!(!normalizer.shares_statistics_with(&restored_normalizer));
    assert!(
        restored_normalizer
            .shares_statistics_with(&restored.hooks.evaluator.observation_normalizer().unwrap())
    );
    assert!(Rc::ptr_eq(
        &restored.agent.hooks.progress,
        &restored.hooks.progress
    ));
    assert_eq!(
        yaml_serde::to_value(restored_normalizer.snapshot().unwrap()).unwrap(),
        expected_normalizer
    );
    let restored_policy = restored.agent.actor().to_safetensors().unwrap();
    let expected_tensors = safetensors::SafeTensors::deserialize(&expected_policy).unwrap();
    let restored_tensors = safetensors::SafeTensors::deserialize(&restored_policy).unwrap();
    assert_eq!(expected_tensors.len(), restored_tensors.len());
    for (name, expected) in expected_tensors.tensors() {
        let actual = restored_tensors.tensor(&name).unwrap();
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.dtype(), expected.dtype());
        assert_eq!(actual.data(), expected.data(), "parameter {name}");
    }
    assert_eq!(
        yaml_serde::to_value(restored.hooks.progress.borrow().counters()).unwrap(),
        expected_progress
    );
    assert_eq!(
        yaml_serde::to_value(
            restored
                .sampler
                .hook()
                .reward_normalizer
                .as_ref()
                .unwrap()
                .statistics()
        )
        .unwrap(),
        expected_rewards
    );

    // Evaluation reads the saved statistics without changing them.
    let mut resumed = restored.into_algorithm();
    assert!(matches!(
        resumed.hooks.post_training_hook(&mut resumed.runtime),
        HookResult::Continue
    ));
    assert_eq!(
        yaml_serde::to_value(restored_normalizer.snapshot().unwrap()).unwrap(),
        expected_normalizer
    );
    resumed.train().unwrap();
    let finished = Training::from_algorithm(resumed);
    assert_eq!(finished.hooks.progress.borrow().completed_rollouts(), 2);
    assert!(
        restored_normalizer.shares_statistics_with(&finished.sampler.obs_normalizer().unwrap())
    );
}

#[test]
fn a2c_uses_the_same_assembly_with_candle() {
    let training = A2CBuilder::new(environment, 1)
        .unwrap()
        .with_execution_mode(SamplerExecutionMode::SingleThreaded)
        .with_rollout_steps(2)
        .with_sample_size(2)
        .with_training_limit(TrainingLimit::rollouts(1))
        .with_policy_hidden_layers(vec![4])
        .with_value_hidden_layers(vec![4])
        .with_log_progress(false)
        .build()
        .unwrap();
    let mut algorithm = training.into_algorithm();
    algorithm.train().unwrap();
    let training = Training::from_algorithm(algorithm);
    assert_eq!(training.hooks.progress.borrow().completed_rollouts(), 1);
}
