//! Shared observation normalization for training, evaluation, and inference.

use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use itertools::izip;
use r2l_core::Shape;
use r2l_core::buffers::buffer::TrajectoryBuffer;
use r2l_core::running_mean::RunningMeanStdF32;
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
struct NormalizerState {
    rm: RunningMeanStd,
    clip: Option<f32>,
}

impl NormalizerState {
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

/// Shared observation normalizer with optional clipping, backed by running statistics.
#[derive(Clone, Serialize, Deserialize)]
pub struct ObsNormalizer {
    normalizer_mode: NormalizerMode,
    inner: Arc<Mutex<NormalizerState>>,
}

impl ObsNormalizer {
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
        let inner = NormalizerState { rm, clip };
        Self {
            normalizer_mode,
            inner: Arc::new(Mutex::new(inner)),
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
        let inner = NormalizerState { rm, clip };
        Self {
            normalizer_mode,
            inner: Arc::new(Mutex::new(inner)),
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
        let mut inner = self.inner.lock().unwrap();
        let shape = inner.rm.mean.to_shape();
        shape.ensure_equal(&inner.rm.var.to_shape(), "normalizer statistics")?;
        for observation in obs.iter() {
            shape.ensure_equal(&observation.to_shape(), "normalize observation")?;
        }
        match self.normalizer_mode {
            NormalizerMode::ReadOnly => inner.normalize_in_place(obs),
            NormalizerMode::Update => {
                inner.rm.update(obs)?;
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
        let restored = restored.inner.lock().unwrap();
        let mut inner = self.inner.lock().unwrap();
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
        let inner = self.inner.lock().unwrap();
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
        let inner = self.inner.lock().unwrap();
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
    pub fn into_normalizer(self) -> Result<ObsNormalizer> {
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
        Ok(ObsNormalizer::new(self.normalizer_mode, rm, self.clip))
    }
}

/// Controls observation normalization and optional clipping after normalization.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Default)]
pub enum NormalizerConfig {
    /// Leave observations unnormalized.
    #[default]
    Disabled,
    /// Normalize observations using running mean and variance.
    Enabled {
        /// Absolute limit on normalized values, or `None` to disable clipping.
        clip: Option<f32>,
    },
}

impl NormalizerConfig {
    /// Sets clipping for enabled normalization; leaves disabled normalization disabled.
    ///
    /// # Arguments
    ///
    /// * `clip` - Absolute limit on normalized observations, or `None` for no clipping.
    #[must_use]
    pub fn with_clip(self, clip: Option<f32>) -> Self {
        match self {
            Self::Disabled => Self::Disabled,
            Self::Enabled { .. } => Self::Enabled { clip },
        }
    }

    pub fn build(self, shape: Shape) -> Option<ObsNormalizer> {
        match self {
            NormalizerConfig::Disabled => None,
            NormalizerConfig::Enabled { clip } => {
                Some(ObsNormalizer::build(NormalizerMode::Update, clip, shape))
            }
        }
    }
}

/// Normalizes rewards using the running variance of discounted returns.
#[derive(Clone)]
pub(crate) struct RewardNormalizer {
    reward_accumulator: Vec<f32>,
    return_rms: RunningMeanStdF32,
    gamma: f32,
    clip_reward: f32,
}

impl RewardNormalizer {
    /// Creates a reward normalizer with the given discount and clipping bounds.
    ///
    /// # Arguments
    ///
    /// * `n_envs` - Number of independent environment return streams to track.
    /// * `gamma` - Discount factor used to accumulate returns.
    /// * `clip_reward` - Absolute limit applied to normalized rewards.
    pub(crate) fn new(n_envs: NonZeroUsize, gamma: f32, clip_reward: f32) -> Self {
        Self {
            reward_accumulator: vec![0.0; n_envs.get()],
            return_rms: RunningMeanStdF32::new(),
            gamma,
            clip_reward,
        }
    }

    /// Normalizes rewards in step order, updating statistics only from active environments.
    /// Buffers must remain in environment order across calls; their lengths may differ.
    pub(crate) fn normalize<T: R2lTensor>(&mut self, buffers: &mut [TrajectoryBuffer<T>]) {
        let n_steps = buffers.iter().map(TrajectoryBuffer::len).max().unwrap_or(0);
        let mut active_returns = Vec::with_capacity(buffers.len());
        for step in 0..n_steps {
            active_returns.clear();
            for (discounted_return, buffer) in
                self.reward_accumulator.iter_mut().zip(buffers.iter())
            {
                if let Some(&reward) = buffer.rewards().get(step) {
                    *discounted_return = *discounted_return * self.gamma + reward;
                    active_returns.push(*discounted_return);
                }
            }
            self.return_rms.update(&active_returns);
            let reward_scale = (self.return_rms.var + EPSILON).sqrt();
            for (env_idx, buffer) in buffers.iter_mut().enumerate() {
                if step >= buffer.len() {
                    continue;
                }
                let done = buffer.terminated()[step] || buffer.truncated()[step];
                let reward = buffer.rewards()[step];
                buffer.rewards_mut()[step] =
                    (reward / reward_scale).clamp(-self.clip_reward, self.clip_reward);
                if done {
                    self.reward_accumulator[env_idx] = 0.0;
                }
            }
        }
    }

    pub(crate) fn statistics(&self) -> RunningMeanStdF32 {
        self.return_rms.clone()
    }

    pub(crate) fn restore_statistics(&mut self, statistics: RunningMeanStdF32) {
        self.return_rms = statistics;
        self.reset_returns();
    }

    /// Clears environment-local discounted returns while preserving running statistics.
    pub(crate) fn reset_returns(&mut self) {
        self.reward_accumulator.fill(0.0);
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub enum RewardNormalizerConfig {
    /// Leave rewards unnormalized.
    #[default]
    Disabled,
    /// Normalize rewards using the running variance of discounted returns.
    Enabled {
        /// Discount factor used to track discounted returns.
        gamma: f32,
        /// Absolute limit applied to normalized rewards.
        clip_reward: f32,
    },
}

impl RewardNormalizerConfig {
    pub fn build(self, count: NonZeroUsize) -> Option<RewardNormalizer> {
        match self {
            Self::Disabled => None,
            Self::Enabled { gamma, clip_reward } => {
                Some(RewardNormalizer::new(count, gamma, clip_reward))
            }
        }
    }
}
