use std::{num::NonZeroUsize, sync::mpsc::Sender};

use itertools::izip;
use r2l_core::{
    buffers::TrajectoryBatch,
    error::{Error, ResourceInterrupted, Result},
    tensor::R2lTensor,
};

use crate::{
    EvaluationResult, RolloutReport, RolloutStats, TimingStats, artifacts::ArtifactsWriter,
    hooks::progress::TrainingState,
};

pub(crate) struct RolloutReporter {
    tx: Option<Sender<RolloutReport>>,
    log_progress: bool,
    unfinished_episode_rewards: Vec<f32>,
    completed_episodes: usize,
    average_reward: Option<f32>,
}

impl RolloutReporter {
    pub(crate) fn new(
        log_progress: bool,
        tx: Option<Sender<RolloutReport>>,
        serialize_results: bool,
        n_envs: NonZeroUsize,
    ) -> Option<Self> {
        (log_progress || tx.is_some() || serialize_results).then(|| Self {
            tx,
            log_progress,
            unfinished_episode_rewards: vec![0.; n_envs.get()],
            completed_episodes: 0,
            average_reward: None,
        })
    }

    pub(super) fn update_average_reward<T: R2lTensor, B: TrajectoryBatch<T>>(
        &mut self,
        batches: &[B],
    ) {
        let mut total_reward = 0.;
        self.completed_episodes = 0;
        for (running_reward, batch) in self.unfinished_episode_rewards.iter_mut().zip(batches) {
            for (reward, done) in izip!(batch.iter_rewards(), batch.iter_dones()) {
                *running_reward += reward;
                if done {
                    total_reward += *running_reward;
                    self.completed_episodes += 1;
                    *running_reward = 0.;
                }
            }
        }
        self.average_reward =
            (self.completed_episodes > 0).then(|| total_reward / self.completed_episodes as f32);
    }

    pub(super) fn report(
        &self,
        state: &mut TrainingState,
        evaluation: Option<EvaluationResult>,
        timing: Option<TimingStats>,
        artifacts: &mut ArtifactsWriter,
    ) -> Result<()> {
        let learning = state.learning_stats.take().ok_or_else(|| {
            Error::invalid_state("report training result", "missing learning statistics")
        })?;
        let result = RolloutReport {
            rollout: RolloutStats {
                rollout_idx: state.progress.completed_rollouts(),
                total_rollouts: state.progress.total_rollouts(),
                completed_episodes: self.completed_episodes,
                average_reward: self.average_reward,
            },
            learning,
            evaluation,
            timing,
        };
        artifacts.write_result(&result)?;
        if self.log_progress {
            println!("{result}");
        }
        if let Some(tx) = &self.tx {
            tx.send(result).map_err(|error| {
                Error::ResourceInterrupted(ResourceInterrupted {
                    resource: "on-policy training results".into(),
                    details: error.to_string(),
                })
            })?;
        }
        Ok(())
    }
}
