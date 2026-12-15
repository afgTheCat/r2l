use std::time::Instant;

use serde::{Deserialize, Serialize};

/// Phase durations in milliseconds for one training iteration.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct TimingRecord {
    /// Time spent collecting the rollout.
    pub collect_ms: f64,
    /// Time spent learning from the rollout.
    pub learn_ms: f64,
    /// Time spent evaluating the updated policy, zero when skipped.
    pub evaluate_ms: f64,
    /// Elapsed time since this training run started.
    pub total_ms: f64,
}

pub(crate) struct TimingRecorder {
    started: Instant,
    phase_started: Instant,
    collect_ms: f64,
    learn_ms: f64,
    evaluate_ms: f64,
}

impl TimingRecorder {
    pub(crate) fn new() -> Self {
        let started = Instant::now();
        Self {
            started,
            phase_started: started,
            collect_ms: 0.,
            learn_ms: 0.,
            evaluate_ms: 0.,
        }
    }

    pub(super) fn start_phase(&mut self) {
        self.phase_started = Instant::now();
    }

    pub(super) fn finish_collection(&mut self) {
        self.collect_ms = self.phase_started.elapsed().as_secs_f64() * 1000.;
    }

    pub(super) fn finish_learning(&mut self) {
        self.learn_ms = self.phase_started.elapsed().as_secs_f64() * 1000.;
        self.evaluate_ms = 0.;
    }

    pub(super) fn finish_evaluation(&mut self) {
        self.evaluate_ms = self.phase_started.elapsed().as_secs_f64() * 1000.;
    }

    pub(super) fn record(&self) -> TimingRecord {
        TimingRecord {
            collect_ms: self.collect_ms,
            learn_ms: self.learn_ms,
            evaluate_ms: self.evaluate_ms,
            total_ms: self.started.elapsed().as_secs_f64() * 1000.,
        }
    }
}
