use super::*;
use crate::{
    constants::EVALUATIONS_FILE,
    csv_artifact::CsvArtifact,
    hooks::on_policy::{evaluation::EvaluationResult, timing::TimingRecord},
};

/// Outputs to enable on a new or reopened run.
#[derive(Default)]
pub struct WriterSettings {
    pub write_evaluations: bool,
    pub write_timings: bool,
    pub save_best_policy: bool,
}

/// A single writer for a run directory.
pub struct ArtifactsWriter {
    run: TrainingArtifacts,
    evaluations: Option<CsvArtifact<EvaluationResult>>,
    timings: Option<CsvArtifact<TimingRecord>>,
    save_best_policy: bool,
    best_score: Option<f32>,
}

impl ArtifactsWriter {
    pub(super) fn open(run: TrainingArtifacts, settings: WriterSettings) -> Result<Self> {
        let best_score = if settings.save_best_policy {
            run.best_directory()?
                .map(|dir| TrainingArtifacts::read_yaml(dir.join(SCORE)))
                .transpose()?
        } else {
            None
        };
        let evaluations = settings
            .write_evaluations
            .then(|| CsvArtifact::open(&run.root.join(EVALUATIONS_FILE)))
            .transpose()?;
        let timings = settings
            .write_timings
            .then(|| CsvArtifact::open(&run.root.join("timings.csv")))
            .transpose()?;
        Ok(Self {
            run,
            evaluations,
            timings,
            best_score,
            save_best_policy: settings.save_best_policy,
        })
    }

    pub(crate) fn write_evaluation(&mut self, record: &EvaluationResult) -> Result<()> {
        if let Some(csv) = &mut self.evaluations {
            csv.write(record)?;
        }
        Ok(())
    }

    pub(crate) fn write_timing(&mut self, record: &TimingRecord) -> Result<()> {
        if let Some(csv) = &mut self.timings {
            csv.write(record)?;
        }
        Ok(())
    }

    /// Invokes the snapshot callback only for a new best score.
    pub fn consider_best_policy(
        &mut self,
        score: f32,
        snapshot: impl FnOnce() -> Result<BestPolicyArtifacts>,
    ) -> Result<()> {
        if !self.save_best_policy
            || !score.is_finite()
            || self.best_score.is_some_and(|best| score <= best)
        {
            return Ok(());
        }
        let policy = snapshot()?;
        if policy.normalizer_snapshot.is_some() != self.run.normalized() {
            return Err(Error::invalid_state(
                "write best policy",
                "normalizer presence disagrees with run specification",
            ));
        }
        let stage = tempfile::Builder::new()
            .prefix(".best_policy-")
            .tempdir_in(&self.run.root)?;
        fs::write(stage.path().join(ACTOR_FILE), policy.safetensor)?;
        if let Some(normalizer) = policy.normalizer_snapshot {
            TrainingArtifacts::write_yaml(stage.path().join(NORMALIZER_FILE), &normalizer)?;
        }
        TrainingArtifacts::write_yaml(stage.path().join(SCORE), &score)?;
        // Keep the previous complete bundle readable if publication is interrupted.
        let best = self.run.root.join(BEST);
        let previous = self.run.root.join(PREVIOUS);
        if best.try_exists()? {
            if previous.try_exists()? {
                fs::remove_dir_all(&previous)?;
            }
            fs::rename(&best, &previous)?;
        }
        fs::rename(stage.path(), &best)?;
        self.best_score = Some(score);
        if previous.try_exists()? {
            fs::remove_dir_all(previous)?;
        }
        Ok(())
    }
}
