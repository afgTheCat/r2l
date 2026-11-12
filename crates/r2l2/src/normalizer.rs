//! Shared observation normalization for training, evaluation, and inference.

use std::sync::{Arc, Mutex};

use itertools::izip;
use r2l_core::Shape;
use r2l_core::{
    error::TensorError,
    running_mean::RunningMeanStd,
    tensor::{R2lTensor, VecTensor},
};
use serde::{Deserialize, Serialize};

type Result<T> = std::result::Result<T, TensorError>;

/// Controls whether an observation normalizer mutates shared statistics.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum NormalizerMode {
    /// Update running statistics before normalizing each batch.
    Update,
    /// Normalize using existing statistics without updating them.
    ReadOnly,
}

const EPSILON: f32 = 1e-8;

#[derive(Clone, Serialize, Deserialize)]
struct RunningMean {
    rm: RunningMeanStd,
    clip: Option<f32>,
}

impl RunningMean {
    fn update<T: R2lTensor>(&mut self, obs: &[T]) -> Result<()> {
        self.rm.update(obs)
    }

    fn normalize_in_place<T: R2lTensor>(&self, obs: &mut [T]) -> Result<()> {
        let mean = self.rm.mean.to_vec()?;
        let var = self.rm.var.to_vec()?;
        for obs in obs {
            let (data, shape) = obs.to_vec_and_shape()?;
            let normalized = izip!(data, &mean, &var)
                .map(|(val, mean, var)| {
                    let normalized = (val - mean) / (var + EPSILON).sqrt();
                    if let Some(clip) = self.clip {
                        normalized.clamp(-clip, clip)
                    } else {
                        normalized
                    }
                })
                .collect();
            *obs = T::from_vec_and_shape(normalized, shape)?;
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct NormalizerInner(Arc<Mutex<RunningMean>>);

impl Clone for NormalizerInner {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

/// Shared observation normalizer with optional clipping, backed by running statistics.
#[derive(Clone, Serialize, Deserialize)]
pub struct Normalizer {
    normalizer_mode: NormalizerMode,
    inner: NormalizerInner,
}

impl Normalizer {
    #[cfg(test)]
    pub(crate) fn shares_statistics_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner.0, &other.inner.0)
    }

    /// Returns a handle to the same statistics using `normalizer_mode`.
    #[must_use]
    ///
    /// # Arguments
    ///
    /// * `normalizer_mode` - Whether this handle updates statistics before normalizing observations.
    pub fn with_mode(&self, normalizer_mode: NormalizerMode) -> Self {
        Self {
            normalizer_mode,
            inner: self.inner.clone(),
        }
    }

    /// Creates a normalizer from existing statistics, with optional clipping to `[-clip, clip]`.
    ///
    /// # Arguments
    ///
    /// * `normalizer_mode` - Whether observations update the shared statistics.
    /// * `rm` - Initial running observation statistics.
    /// * `clip` - Optional absolute bound on normalized observations.
    pub fn new(normalizer_mode: NormalizerMode, rm: RunningMeanStd, clip: Option<f32>) -> Self {
        let inner = RunningMean { rm, clip };
        Self {
            normalizer_mode,
            inner: NormalizerInner(Arc::new(Mutex::new(inner))),
        }
    }

    /// Creates a normalizer for observations of `shape`.
    ///
    /// # Panics
    ///
    /// Panics if [`VecTensor::zeros`] cannot create statistics for `shape`.
    ///
    /// # Arguments
    ///
    /// * `normalizer_mode` - Whether observations update the shared statistics.
    /// * `clip` - Optional absolute bound on normalized observations.
    /// * `shape` - Shape of each observation and its running statistics.
    pub fn build(
        normalizer_mode: NormalizerMode,
        clip: Option<f32>,
        shape: impl Into<Shape>,
    ) -> Self {
        let rm = RunningMeanStd::new(shape);
        let inner = RunningMean { rm, clip };
        Self {
            normalizer_mode,
            inner: NormalizerInner(Arc::new(Mutex::new(inner))),
        }
    }

    /// Optionally updates statistics, then normalizes `obs` in place, clipping when configured.
    ///
    /// # Panics
    ///
    /// Panics if the shared statistics lock is poisoned.
    ///
    /// # Errors
    ///
    /// Returns an error if observation shapes differ from the statistics or the statistics
    /// cannot be updated or applied to `obs`.
    ///
    /// # Arguments
    ///
    /// * `obs` - Observation batch to normalize, updating statistics when enabled.
    pub fn apply_slice_in_place<T: R2lTensor>(&self, obs: &mut [T]) -> Result<()> {
        let mut inner = self.inner.0.lock().unwrap();
        let shape = inner.rm.mean.to_shape();
        shape.ensure_equal(&inner.rm.var.to_shape(), "normalizer statistics")?;
        for observation in obs.iter() {
            shape.ensure_equal(&observation.to_shape(), "normalize observation")?;
        }
        match self.normalizer_mode {
            NormalizerMode::ReadOnly => inner.normalize_in_place(obs),
            NormalizerMode::Update => {
                inner.update(obs)?;
                inner.normalize_in_place(obs)
            }
        }
    }

    /// Optionally updates statistics, then normalizes `obs` in place, clipping when configured.
    ///
    /// # Errors
    ///
    /// Returns an error if observation shapes differ from the statistics or the statistics
    /// cannot be updated or applied to `obs`.
    ///
    /// # Arguments
    ///
    /// * `obs` - Observation to normalize, updating statistics when enabled.
    pub fn apply_tensor_in_place<T: R2lTensor>(&self, obs: &mut T) -> Result<()> {
        self.apply_slice_in_place(std::slice::from_mut(obs))
    }

    /// Restores statistics in place so existing handles observe the restored values.
    /// The update/read-only mode of each handle is preserved.
    ///
    /// # Errors
    /// Returns an error if the snapshot shape differs or its tensors cannot be reconstructed.
    ///
    /// # Panics
    /// Panics if the shared statistics lock is poisoned.
    ///
    /// # Arguments
    ///
    /// * `snapshot` - Saved statistics and clipping settings to install in all shared handles.
    pub fn load_snapshot(&self, snapshot: NormalizerSnapshot) -> Result<()> {
        let restored = snapshot.into_normalizer()?;
        let restored = restored.inner.0.lock().unwrap();
        let mut inner = self.inner.0.lock().unwrap();
        inner
            .rm
            .mean
            .to_shape()
            .ensure_equal(&restored.rm.mean.to_shape(), "restore normalizer")?;
        *inner = restored.clone();
        Ok(())
    }

    /// Captures the current statistics in a backend-independent form.
    ///
    /// # Panics
    ///
    /// Panics if the shared statistics lock is poisoned.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor statistics cannot be extracted.
    pub fn snapshot(&self) -> Result<NormalizerSnapshot> {
        let inner = self.inner.0.lock().unwrap();
        let (mean, obs_shape) = inner.rm.mean.to_vec_and_shape()?;
        Ok(NormalizerSnapshot {
            normalizer_mode: self.normalizer_mode,
            obs_shape,
            mean,
            var: inner.rm.var.to_vec()?,
            count: inner.rm.count,
            clip: inner.clip,
        })
    }

    /// Returns the optional absolute bound on normalized observations.
    pub fn clip(&self) -> Option<f32> {
        let inner = self.inner.0.lock().unwrap();
        inner.clip
    }
}

/// Serializable snapshot of a normalizer's statistics and optional clipping limit.
#[derive(Clone, Serialize, Deserialize)]
pub struct NormalizerSnapshot {
    normalizer_mode: NormalizerMode,
    obs_shape: Shape,
    mean: Vec<f32>,
    var: Vec<f32>,
    count: f32,
    clip: Option<f32>,
}

impl NormalizerSnapshot {
    /// Reconstructs a normalizer from this snapshot.
    ///
    /// # Errors
    ///
    /// Returns an error if the snapshot values are invalid or do not match the saved shape.
    pub fn into_normalizer(self) -> Result<Normalizer> {
        if !self.count.is_finite()
            || self.count < 0.0
            || self.mean.iter().any(|v| !v.is_finite())
            || self.var.iter().any(|v| !v.is_finite() || *v < 0.0)
            || self.clip.is_some_and(|v| !v.is_finite() || v < 0.0)
        {
            return Err(TensorError::invalid_argument(
                "restore normalizer",
                "invalid running statistics or clipping limit",
            ));
        }
        let mean = VecTensor::from_vec_and_shape(self.mean, self.obs_shape.clone())?;
        let var = VecTensor::from_vec_and_shape(self.var, self.obs_shape)?;
        let rm = RunningMeanStd::build(mean, var, self.count);
        Ok(Normalizer::new(self.normalizer_mode, rm, self.clip))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_mismatched_shapes_before_changing_observations_or_statistics() {
        for mode in [NormalizerMode::Update, NormalizerMode::ReadOnly] {
            let normalizer = Normalizer::build(mode, None, [2]);
            for shape in [Shape::from([1]), Shape::from([1, 2])] {
                let mut observations =
                    [VecTensor::from_vec(vec![1.0, 2.0]), VecTensor::zeros(shape)];
                assert!(normalizer.apply_slice_in_place(&mut observations).is_err());
                assert_eq!(observations[0].to_vec().unwrap(), vec![1.0, 2.0]);
                assert_eq!(normalizer.snapshot().unwrap().count, 0.0);
            }
        }
    }

    #[test]
    fn restoring_statistics_updates_existing_handles() {
        let source = Normalizer::build(NormalizerMode::Update, None, [2]);
        let mut samples = [
            VecTensor::from_vec(vec![1.0, 2.0]),
            VecTensor::from_vec(vec![3.0, 6.0]),
        ];
        source.apply_slice_in_place(&mut samples).unwrap();
        let restored = source.snapshot().unwrap().into_normalizer().unwrap();
        let target = Normalizer::build(NormalizerMode::Update, None, [2]);
        let reader = target.with_mode(NormalizerMode::ReadOnly);
        target.load_snapshot(restored.snapshot().unwrap()).unwrap();

        let mut observation = VecTensor::from_vec(vec![3.0, 6.0]);
        reader.apply_tensor_in_place(&mut observation).unwrap();
        assert_eq!(observation.to_vec().unwrap(), vec![1.0, 1.0]);
        assert_eq!(target.snapshot().unwrap().count, 2.0);
    }

    #[test]
    fn same_normalizer_accepts_different_tensor_backends() {
        let normalizer = Normalizer::build(NormalizerMode::Update, None, [2]);
        let mut samples = [
            VecTensor::from_vec(vec![1.0, 2.0]),
            VecTensor::from_vec(vec![3.0, 6.0]),
        ];
        normalizer.apply_slice_in_place(&mut samples).unwrap();
        let mut observation =
            candle_core::Tensor::new(&[3.0_f32, 6.0], &candle_core::Device::Cpu).unwrap();
        normalizer
            .with_mode(NormalizerMode::ReadOnly)
            .apply_tensor_in_place(&mut observation)
            .unwrap();
        assert_eq!(observation.to_vec().unwrap(), vec![1.0, 1.0]);
        assert_eq!(normalizer.snapshot().unwrap().count, 2.0);
    }
}
