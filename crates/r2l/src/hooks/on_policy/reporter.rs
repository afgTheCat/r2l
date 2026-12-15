use std::{num::NonZeroUsize, sync::mpsc::Sender};

use itertools::izip;
use r2l_core::{
    buffers::TrajectoryBatch,
    error::{Error, ResourceInterrupted, Result},
    tensor::R2lTensor,
    utils::slice_mean,
};

use crate::{
    EvaluationResult, RolloutStats, TimingRecord, TrainingResult, artifacts::ArtifactsWriter,
    hooks::progress::TrainingState,
};

pub(crate) struct TrainingReporter {
    tx: Option<Sender<TrainingResult>>,
    log_progress: bool,
    unfinished_episode_rewards: Vec<f32>,
    latest_average_reward: f32,
}

impl TrainingReporter {
    pub(crate) fn new(
        log_progress: bool,
        tx: Option<Sender<TrainingResult>>,
        serialize_results: bool,
        n_envs: NonZeroUsize,
    ) -> Option<Self> {
        (log_progress || tx.is_some() || serialize_results).then(|| Self {
            tx,
            log_progress,
            unfinished_episode_rewards: vec![0.; n_envs.get()],
            latest_average_reward: 0.,
        })
    }

    pub(super) fn update_average_reward<T: R2lTensor, B: TrajectoryBatch<T>>(
        &mut self,
        batches: &[B],
    ) {
        let mut completed_episode_rewards = vec![];
        for (running_reward, batch) in self.unfinished_episode_rewards.iter_mut().zip(batches) {
            for (reward, done) in izip!(batch.iter_rewards(), batch.iter_dones()) {
                *running_reward += reward;
                if done {
                    completed_episode_rewards.push(*running_reward);
                    *running_reward = 0.;
                }
            }
        }
        if !completed_episode_rewards.is_empty() {
            self.latest_average_reward = slice_mean(&completed_episode_rewards);
        }
    }

    pub(super) fn report(
        &self,
        state: &mut TrainingState,
        evaluation: Option<EvaluationResult>,
        timing: Option<TimingRecord>,
        artifacts: &mut ArtifactsWriter,
    ) -> Result<()> {
        let learning = state.learning_stats.take().ok_or_else(|| {
            Error::invalid_state("report training result", "missing learning statistics")
        })?;
        let result = TrainingResult {
            rollout: RolloutStats {
                rollout_idx: state.progress.completed_rollouts(),
                total_rollouts: state.progress.total_rollouts(),
                average_reward: self.latest_average_reward,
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
