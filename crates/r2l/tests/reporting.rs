#[path = "../examples/support/mod.rs"]
mod support;

use std::{fs, path::Path, sync::mpsc};

use r2l::{
    A2CBuilder, EvaluationSettings, LearningStats, PPOBuilder, RolloutReport, SamplerExecutionMode,
    TrainingArtifactsConfig, TrainingLimit,
};

fn results(path: &Path) -> Vec<RolloutReport> {
    fs::read_to_string(path.join("results.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn evaluation(interval: usize) -> EvaluationSettings {
    EvaluationSettings::new()
        .with_execution_mode(SamplerExecutionMode::SingleThreaded)
        .with_episodes_per_evaluation(1)
        .with_rollouts_per_evaluation(interval)
}

#[test]
fn ppo_file_matches_live_results_across_epochs_and_episodes() -> r2l::error::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("run");
    let (tx, rx) = mpsc::channel();
    PPOBuilder::new(support::environment, 1)?
        .with_burn()
        .with_execution_mode(SamplerExecutionMode::SingleThreaded)
        .with_policy_hidden_layers(vec![4])
        .with_value_hidden_layers(vec![4])
        .with_sample_size(2)
        .with_rollout_steps(2)
        .with_total_epochs(2)
        .with_training_limit(TrainingLimit::rollouts(4))
        .with_evaluation_settings(evaluation(3))
        .with_training_artifacts(TrainingArtifactsConfig::new(&path))
        .with_log_progress(false)
        .with_result_sender(tx)
        .build()?
        .train()?;

    let live: Vec<_> = rx.try_iter().collect();
    assert_eq!(live.len(), 4);
    assert_eq!(results(&path), live);
    for (index, result) in live.iter().enumerate() {
        assert_eq!(result.rollout.rollout_idx, index + 1);
        assert_eq!(result.rollout.total_rollouts, Some(4));
        // Three-step episodes finish in rollouts two and three only.
        let finished = matches!(index, 1 | 2);
        assert_eq!(result.rollout.completed_episodes, usize::from(finished));
        assert_eq!(result.rollout.average_reward, finished.then_some(3.));
        let LearningStats::PPO(stats) = &result.learning else {
            panic!("expected PPO")
        };
        assert_eq!(stats.minibatch_stats.len(), 2);
        let timing = result.timing.unwrap();
        assert!(timing.collect_ms > 0. && timing.learn_ms > 0.);
        assert_eq!(timing.evaluate_ms > 0., index == 2);
        assert_eq!(
            result.evaluation.map(|e| e.average_reward),
            (index == 2).then_some(3.)
        );
    }
    assert!(path.join("best_policy/actor.safetensors").exists());
    Ok(())
}

#[test]
fn a2c_file_only_without_evaluation_or_timing() -> r2l::error::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("run");
    A2CBuilder::new(support::environment, 2)?
        .with_execution_mode(SamplerExecutionMode::SingleThreaded)
        .with_policy_hidden_layers(vec![4])
        .with_value_hidden_layers(vec![4])
        .with_sample_size(2)
        .with_rollout_steps(4)
        .with_training_limit(TrainingLimit::rollouts(1))
        .with_training_artifacts(
            TrainingArtifactsConfig::new(&path).with_inference_artifacts(false),
        )
        .with_training_timings(false)
        .with_log_progress(false)
        .build()?
        .train()?;
    let rows = results(&path);
    assert_eq!(rows.len(), 1);
    let LearningStats::A2C(stats) = &rows[0].learning else {
        panic!("expected A2C")
    };
    assert_eq!(stats.minibatch_stats.len(), 4);
    assert_eq!(rows[0].rollout.completed_episodes, 2);
    assert_eq!(rows[0].rollout.average_reward, Some(3.));
    assert!(rows[0].timing.is_none());
    assert!(rows[0].evaluation.is_none());
    Ok(())
}

#[test]
fn channel_only_includes_fallback_evaluation_on_last_update() -> r2l::error::Result<()> {
    let (tx, rx) = mpsc::channel();
    A2CBuilder::new(support::environment, 1)?
        .with_execution_mode(SamplerExecutionMode::SingleThreaded)
        .with_sample_size(2)
        .with_rollout_steps(2)
        .with_training_limit(TrainingLimit::rollouts(1))
        .with_evaluation_settings(evaluation(5))
        .with_log_progress(false)
        .with_result_sender(tx)
        .build()?
        .train()?;
    let result = rx.try_recv().unwrap();
    assert_eq!(result.evaluation.unwrap().average_reward, 3.);
    assert!(result.timing.unwrap().evaluate_ms > 0.);
    assert!(rx.try_recv().is_err());
    Ok(())
}

#[test]
fn resume_appends_results_without_replaying_the_checkpoint() -> r2l::error::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("run");
    let config = TrainingArtifactsConfig::new(&path)
        .with_inference_artifacts(false)
        .with_checkpoint_interval(1);
    let builder = || -> r2l::error::Result<_> {
        Ok(PPOBuilder::new(support::environment, 1)?
            .with_burn()
            .with_execution_mode(SamplerExecutionMode::SingleThreaded)
            .with_policy_hidden_layers(vec![4])
            .with_value_hidden_layers(vec![4])
            .with_sample_size(2)
            .with_rollout_steps(2)
            .with_total_epochs(1)
            .with_training_limit(TrainingLimit::rollouts(2))
            .with_evaluation_settings(evaluation(1))
            .with_avg_reward_threshold(Some(2.))
            .with_log_progress(false)
            .with_training_artifacts(config.clone()))
    };
    builder()?.build()?.train()?;
    let first = results(&path);
    assert_eq!(first.len(), 1);
    let run = r2l::TrainingArtifacts::load(&path)?;
    assert!(run.checkpoint_weights(2).is_err());
    let fresh = builder()?
        .with_training_artifacts(None)
        .with_initial_weights(run.checkpoint_weights(1)?)
        .build()?;
    assert_eq!(fresh.progress().completed_rollouts(), 0);
    builder()?.resume(&run, 1)?.train()?;
    let rows = results(&path);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0], first[0]);
    assert_eq!(rows[1].rollout.rollout_idx, 2);
    Ok(())
}

#[test]
fn best_policy_and_reward_stopping_work_without_reporting() -> r2l::error::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("run");
    let mut training = PPOBuilder::new(support::environment, 1)?
        .with_execution_mode(SamplerExecutionMode::SingleThreaded)
        .with_sample_size(2)
        .with_rollout_steps(2)
        .with_total_epochs(1)
        .with_training_limit(TrainingLimit::rollouts(2))
        .with_avg_reward_threshold(Some(2.))
        .with_training_artifacts(TrainingArtifactsConfig::new(&path).with_serialize_results(false))
        .with_log_progress(false)
        .build()?;
    training.train()?;
    assert_eq!(training.progress().completed_rollouts(), 1);
    assert!(path.join("best_policy/actor.safetensors").exists());
    assert!(!path.join("results.jsonl").exists());
    Ok(())
}
