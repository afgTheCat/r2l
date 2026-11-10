use serde::{Deserialize, Serialize};

use crate::Shape;
use crate::{
    error::TensorError,
    tensor::{R2lTensor, VecTensor},
    utils::slice_mean,
};

type Result<T> = std::result::Result<T, TensorError>;

/// Online per-element mean and variance stored as CPU tensors.
#[derive(Clone, Serialize, Deserialize)]
pub struct RunningMeanStd {
    /// Current per-element mean.
    pub mean: VecTensor,
    /// Current per-element population variance.
    pub var: VecTensor,
    pub count: f32,
}

// mega simplified view
impl RunningMeanStd {
    /// Creates zero-count statistics for tensors with `shape`.
    ///
    /// # Panics
    ///
    /// Panics if [`VecTensor::zeros`] cannot create tensors with `shape`.
    pub fn new(shape: impl Into<Shape>) -> Self {
        let shape = shape.into();
        let mean = VecTensor::zeros(shape.clone());
        let var = VecTensor::zeros(shape);
        Self {
            mean,
            var,
            count: 0.,
        }
    }

    pub fn build(mean: VecTensor, var: VecTensor, count: f32) -> Self {
        Self { mean, var, count }
    }

    fn update_from_moments(
        &mut self,
        batch_mean: &VecTensor,
        batch_var: &VecTensor,
        batch_count: f32,
    ) -> Result<()> {
        if batch_count == 0.0 {
            return Ok(());
        }
        let tot_count = self.count + batch_count;
        let delta = batch_mean.sub(&self.mean)?;
        self.mean = self.mean.add(&delta.mul_scalar(batch_count / tot_count)?)?;
        let m_a = self.var.mul_scalar(self.count)?;
        let m_b = batch_var.mul_scalar(batch_count)?;
        let m_2 = m_a.add(&m_b)?.add(
            &delta
                .sqr()?
                .mul_scalar(self.count * batch_count / tot_count)?,
        )?;
        self.var = m_2.mul_scalar(1.0 / tot_count)?;
        self.count = tot_count;
        Ok(())
    }

    /// Updates the statistics after copying a batch of tensors to the CPU.
    ///
    /// # Errors
    ///
    /// Returns an error if the batch is empty or a tensor operation fails.
    pub fn update<T: R2lTensor>(&mut self, tensors: &[T]) -> Result<()> {
        let tensors = tensors
            .iter()
            .map(VecTensor::convert)
            .collect::<Result<Vec<_>>>()?;
        let sum = VecTensor::add_multiple(&tensors)?;
        let len = tensors.len();
        let [first, rest @ ..] = tensors.as_slice() else {
            unreachable!("Summation would have failed by now, if the tesnors are of length 0");
        };
        let mean = sum.mul_scalar(1f32 / len as f32)?;
        let sub_mean_sqr = |t: &VecTensor| t.sub(&mean)?.sqr();
        let diffs_sqr_sum = rest.iter().try_fold(sub_mean_sqr(first)?, |sum, tensor| {
            sum.add(&sub_mean_sqr(tensor)?)
        })?;
        let var = diffs_sqr_sum.mul_scalar(1f32 / tensors.len() as f32)?;
        self.update_from_moments(&mean, &var, tensors.len() as f32)
    }

    /// Converts flat samples to tensors and updates the statistics.
    ///
    /// # Errors
    ///
    /// Returns an error if a sample has an incompatible shape or the update fails.
    pub fn update_from_vec(&mut self, t: &[Vec<f32>]) -> Result<()> {
        let t = t
            .iter()
            .map(|t| VecTensor::from_slice_and_shape(t, self.mean.to_shape()))
            .collect::<Result<Vec<_>>>()?;
        self.update(&t)
    }
}

/// Running mean and variance for scalar `f32` samples.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunningMeanStdF32 {
    /// Current scalar mean.
    pub mean: f32,
    /// Current scalar population variance.
    pub var: f32,
    count: f32,
}

impl Default for RunningMeanStdF32 {
    fn default() -> Self {
        Self::new()
    }
}

impl RunningMeanStdF32 {
    /// Whether the statistics contain finite moments and a nonnegative count and variance.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.mean.is_finite()
            && self.var.is_finite()
            && self.var >= 0.0
            && self.count.is_finite()
            && self.count >= 0.0
    }

    /// Creates scalar running statistics with a small initial sample count.
    #[must_use]
    pub fn new() -> Self {
        Self::with_epsilon(1e-4)
    }

    /// Creates scalar running statistics with the provided initial sample count.
    ///
    /// # Panics
    ///
    /// Panics if `epsilon` is negative.
    #[must_use]
    pub fn with_epsilon(epsilon: f32) -> Self {
        assert!(epsilon >= 0.0);
        Self {
            mean: 0.0,
            var: 1.0,
            count: epsilon,
        }
    }

    fn update_from_moments(&mut self, batch_mean: f32, batch_var: f32, batch_count: f32) {
        if batch_count == 0.0 {
            return;
        }
        let total_count = self.count + batch_count;
        let delta = batch_mean - self.mean;
        self.mean += delta * batch_count / total_count;
        let m_a = self.var * self.count;
        let m_b = batch_var * batch_count;
        let m_2 = m_a + m_b + delta.powi(2) * self.count * batch_count / total_count;
        self.var = m_2 / total_count;
        self.count = total_count;
    }

    /// Updates the running statistics from a batch of scalar samples.
    pub fn update(&mut self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        let batch_count = samples.len() as f32;
        let batch_mean = slice_mean(samples);
        let batch_var = samples
            .iter()
            .map(|sample| (*sample - batch_mean).powi(2))
            .sum::<f32>()
            / batch_count;
        self.update_from_moments(batch_mean, batch_var, batch_count);
    }
}
