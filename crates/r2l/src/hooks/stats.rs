use serde::{Deserialize, Serialize};

fn mean(numbers: impl ExactSizeIterator<Item = f32>) -> f32 {
    let count = numbers.len();
    numbers.sum::<f32>() / count as f32
}

fn fmt_stat(x: f32) -> String {
    if x == 0.0 {
        "0".to_string()
    } else if x.abs() < 0.001 {
        format!("{x:.2e}")
    } else {
        format!("{x:.4}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

fn fmt_rollout_stats(
    f: &mut std::fmt::Formatter<'_>,
    algorithm: &str,
    rollout_idx: usize,
    total_rollouts: Option<usize>,
    rows: &[(&str, String)],
) -> std::fmt::Result {
    let key_width = rows.iter().map(|(key, _)| key.len()).max().unwrap_or(0);
    match total_rollouts {
        Some(total_rollouts) => {
            writeln!(
                f,
                "{algorithm} stats (rollout {rollout_idx}/{total_rollouts})"
            )?;
        }
        None => writeln!(f, "{algorithm} stats (rollout {rollout_idx}/?)")?,
    }
    writeln!(f, "{:-<1$}", "", key_width + 15)?;
    for (key, value) in rows {
        writeln!(f, "{key:<key_width$} | {value}")?;
    }
    Ok(())
}

/// Training statistics for a single A2C optimization minibatch.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct A2CMinibatchStats {
    /// Entropy regularization term computed for the batch.
    pub entropy_loss: f32,
    /// Policy-gradient loss computed for the batch.
    pub policy_loss: f32,
    /// Value-function loss computed for the batch.
    pub value_loss: f32,
}

/// Learning statistics for one A2C update.
#[derive(Default, Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct A2CTrainingResult {
    /// Minibatch statistics collected during the most recent learning pass.
    pub minibatch_stats: Vec<A2CMinibatchStats>,
    /// Current action-distribution standard deviation when available.
    pub std: Option<f32>,
    /// Current policy optimizer learning rate.
    pub learning_rate: f64,
}

impl A2CTrainingResult {
    /// Returns the mean entropy loss across collected minibatches.
    #[must_use]
    pub fn entropy_loss(&self) -> f32 {
        mean(self.minibatch_stats.iter().map(|s| s.entropy_loss))
    }

    /// Returns the mean value loss across collected minibatches.
    #[must_use]
    pub fn value_loss(&self) -> f32 {
        mean(self.minibatch_stats.iter().map(|s| s.value_loss))
    }

    /// Returns the mean policy loss across collected minibatches.
    #[must_use]
    pub fn policy_loss(&self) -> f32 {
        mean(self.minibatch_stats.iter().map(|s| s.policy_loss))
    }
}

/// Training statistics for a single PPO optimization minibatch.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PPOMinibatchStats {
    /// Fraction of samples whose probability ratio exceeded the clip range.
    pub clip_fraction: f32,
    /// Entropy regularization term computed for the batch.
    pub entropy_loss: f32,
    /// Policy loss computed for the batch.
    pub policy_loss: f32,
    /// Approximate KL divergence tracked for early stopping and reporting.
    pub approx_kl: f32,
    /// Value-function loss computed for the batch.
    pub value_loss: f32,
}

/// Learning statistics for one PPO update.
#[derive(Default, Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PPOTrainingResult {
    /// Minibatch statistics collected across PPO epochs for the rollout.
    pub minibatch_stats: Vec<PPOMinibatchStats>,
    /// Current action-distribution standard deviation when available.
    pub std: Option<f32>,
    /// Current policy optimizer learning rate.
    pub learning_rate: f64,
    /// PPO clip range used during the rollout.
    pub clip_range: f32,
}

impl PPOTrainingResult {
    /// Returns the mean entropy loss across all collected batch stats.
    #[must_use]
    pub fn entropy_loss(&self) -> f32 {
        mean(self.minibatch_stats.iter().map(|s| s.entropy_loss))
    }

    /// Returns the mean value loss across all collected batch stats.
    #[must_use]
    pub fn value_loss(&self) -> f32 {
        mean(self.minibatch_stats.iter().map(|s| s.value_loss))
    }

    /// Returns the mean policy loss across all collected batch stats.
    #[must_use]
    pub fn policy_loss(&self) -> f32 {
        mean(self.minibatch_stats.iter().map(|s| s.policy_loss))
    }

    /// Returns the mean clip fraction across all collected batch stats.
    #[must_use]
    pub fn clip_fraction(&self) -> f32 {
        mean(self.minibatch_stats.iter().map(|s| s.clip_fraction))
    }
}

/// Training episodes and progress for one collection.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RolloutStats {
    /// One-based collection index.
    pub rollout_idx: usize,
    /// Planned number of collections, when known.
    pub total_rollouts: Option<usize>,
    /// Latest mean completed-episode reward, initially zero.
    pub average_reward: f32,
}

/// Statistics from the algorithm that learned from this rollout.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum LearningStats {
    /// All PPO epochs completed for this rollout.
    PPO(PPOTrainingResult),
    /// The A2C update for this rollout.
    A2C(A2CTrainingResult),
}

/// One completed training iteration, shared by live and persisted reporting.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainingResult {
    /// Statistics from the training environments.
    pub rollout: RolloutStats,
    /// Statistics from learning on the collected samples.
    pub learning: LearningStats,
    /// Evaluation of the updated policy, when performed.
    pub evaluation: Option<crate::EvaluationResult>,
    /// Phase durations and elapsed time, when enabled.
    pub timing: Option<crate::TimingRecord>,
}

impl std::fmt::Display for TrainingResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut rows = vec![("Average reward", fmt_stat(self.rollout.average_reward))];
        let (algorithm, policy, entropy, value, rate, std) = match &self.learning {
            LearningStats::A2C(s) => (
                "A2C",
                s.policy_loss(),
                s.entropy_loss(),
                s.value_loss(),
                s.learning_rate,
                s.std,
            ),
            LearningStats::PPO(s) => {
                rows.push(("Clip fraction", fmt_stat(s.clip_fraction())));
                (
                    "PPO",
                    s.policy_loss(),
                    s.entropy_loss(),
                    s.value_loss(),
                    s.learning_rate,
                    s.std,
                )
            }
        };
        rows.extend([
            ("Policy gradient loss", fmt_stat(policy)),
            ("Entropy loss", fmt_stat(entropy)),
            ("Value loss", fmt_stat(value)),
            ("Learning rate", fmt_stat(rate as f32)),
            (
                "Standard deviation",
                std.map_or("n/a".into(), |std| std.to_string()),
            ),
        ]);
        if let Some(evaluation) = self.evaluation {
            rows.push(("Evaluation reward", fmt_stat(evaluation.average_reward)));
        }
        if let Some(timing) = self.timing {
            rows.push(("Elapsed (ms)", format!("{:.3}", timing.total_ms)));
        }
        fmt_rollout_stats(
            f,
            algorithm,
            self.rollout.rollout_idx,
            self.rollout.total_rollouts,
            &rows,
        )
    }
}
