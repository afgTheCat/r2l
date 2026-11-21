//! Rollout collection with local or staged environment workers.
//! Policies belong to collection requests, while environments survive requests.

mod local_worker_pool;
mod staged_worker_pool;

use std::{
    num::NonZeroUsize,
    sync::Arc,
    thread::{self, JoinHandle},
};

use bimodal_array::{
    ArrayHandle, ArrayMap, ElementHandle, ElementInitializer, bimodal_array, bimodal_array_uninit,
};
use command_barrier::{Broadcaster, ReceiverId, Reply};
use local_worker_pool::*;
use r2l_core::{
    buffers::{
        Memory, MultiMemory,
        buffer::{TrajectoryBuffer, TrajectoryView},
    },
    env::{Env, EnvBuilderType, Snapshot},
    error::{Error, Result},
    models::Actor,
    on_policy::algorithm::Sampler,
    rng::{sample_u64, set_seed},
    tensor::R2lTensor,
};
use serde::{Deserialize, Serialize};
use staged_worker_pool::*;

use crate::{
    builders2::training_specs::SamplerRolloutMode,
    normalizer::{NormalizerMode, ObsNormalizer, RewardNormalizer},
};

/// Execution strategy used by the sampler.
///
/// This controls whether environment workers run inline in the current thread
/// or in dedicated background threads.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum SamplerExecutionMode {
    /// Run sampler workers inline in a local vector on the current thread.
    SingleThreaded,
    /// Run sampler workers in dedicated background threads.
    MultiThreaded,
}

/// Bound used for one rollout collection request per environment.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum RolloutMode {
    /// Collect until each selected environment completes `n_episodes`.
    EpisodeBound {
        /// Number of completed episodes required per environment.
        n_episodes: NonZeroUsize,
    },
    /// Collect a fixed number of steps from each selected environment.
    StepBound {
        /// Number of steps required per environment.
        n_steps: NonZeroUsize,
    },
}

impl RolloutMode {
    /// Collects a fixed number of completed episodes per environment.
    ///
    /// # Arguments
    ///
    /// * `n_episodes` - Number of completed episodes required from each environment.
    ///
    /// # Panics
    ///
    /// Panics if `n_episodes` is zero.
    #[must_use]
    pub fn episode_bound(n_episodes: usize) -> Self {
        Self::EpisodeBound {
            n_episodes: NonZeroUsize::new(n_episodes)
                .expect("rollout episodes must be greater than zero"),
        }
    }

    /// Collects a fixed number of steps per environment.
    ///
    /// # Arguments
    ///
    /// * `n_steps` - Number of steps required from each environment.
    ///
    /// # Panics
    ///
    /// Panics if `n_steps` is zero.
    #[must_use]
    pub fn step_bound(n_steps: usize) -> Self {
        Self::StepBound {
            n_steps: NonZeroUsize::new(n_steps).expect("rollout steps must be greater than zero"),
        }
    }

    /// Returns whether collection is bounded by a number of steps.
    #[must_use]
    pub fn is_step_bound(&self) -> bool {
        matches!(self, Self::StepBound { .. })
    }

    /// Returns whether collection is bounded by a number of episodes.
    #[must_use]
    pub fn is_episode_bound(&self) -> bool {
        matches!(self, Self::EpisodeBound { .. })
    }
}

impl RolloutMode {
    fn limit(self) -> usize {
        match self {
            Self::EpisodeBound { n_episodes } => n_episodes.get(),
            Self::StepBound { n_steps } => n_steps.get(),
        }
    }

    fn advance<T: R2lTensor>(self, memory: &Memory<T>) -> usize {
        match self {
            Self::StepBound { .. } => 1,
            Self::EpisodeBound { .. } => usize::from(memory.terminated || memory.truncated),
        }
    }
}

type Policy<T> = Arc<dyn Actor<Tensor = T>>;

struct OwnedState<T>(T);

struct Stepper<E: Env, S> {
    env: E,
    state: S,
}

impl<E: Env, S> Stepper<E, S> {
    fn transition(
        env: &mut E,
        state: &mut E::Tensor,
        actor: &dyn Actor<Tensor = E::Tensor>,
    ) -> Result<Memory<E::Tensor>> {
        let current_state = state.clone();
        let action = actor.action(state.clone())?;
        let Snapshot {
            state: next_state,
            reward,
            terminated,
            truncated,
        } = env.step(action.clone())?;
        *state = if terminated || truncated {
            env.reset(sample_u64())?
        } else {
            next_state.clone()
        };
        Ok(Memory {
            state: current_state,
            next_state,
            action,
            reward,
            terminated,
            truncated,
        })
    }
}

impl<E: Env<Tensor = T>, T: R2lTensor> Stepper<E, OwnedState<T>> {
    fn build(builder: &EnvBuilderType<E>, index: usize) -> Result<Self> {
        let mut env = builder.build_idx(index)?;
        let state = env.reset(sample_u64())?;
        Ok(Self {
            env,
            state: OwnedState(state),
        })
    }

    fn into_staged(self, slot: ElementInitializer<T>) -> Stepper<E, ElementHandle<T>> {
        Stepper {
            env: self.env,
            state: slot.initialize(self.state.0),
        }
    }

    fn reset(&mut self) -> Result<()> {
        self.state.0 = self.env.reset(sample_u64())?;
        Ok(())
    }

    fn step(&mut self, actor: &dyn Actor<Tensor = T>) -> Result<Memory<T>> {
        Self::transition(&mut self.env, &mut self.state.0, actor)
    }
}

impl<E: Env> Stepper<E, ElementHandle<E::Tensor>> {
    fn reset(&mut self) -> Result<()> {
        let mut state = self.state.lock().expect("coordinator released states");
        *state = self.env.reset(sample_u64())?;
        Ok(())
    }

    fn step(&mut self, actor: &dyn Actor<Tensor = E::Tensor>) -> Result<Memory<E::Tensor>> {
        let mut state = self.state.lock().expect("coordinator released states");
        Self::transition(&mut self.env, &mut *state, actor)
    }
}

struct WorkerHandler {
    id: ReceiverId,
    thread: Option<JoinHandle<()>>,
}

impl Drop for WorkerHandler {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

enum Pool<E: Env> {
    Local(LocalWorkerPool<E>),
    Staged(StagedWorkerPool<E>),
}

impl<E: Env + 'static> Pool<E> {
    fn build(
        builder: EnvBuilderType<E>,
        execution: SamplerExecutionMode,
        normalizer: Option<ObsNormalizer>,
    ) -> Result<Self> {
        let buffers = vec![TrajectoryBuffer::default(); builder.num_envs()];
        if let Some(obs_normalizer) = normalizer {
            let pool = StagedWorkerPool::new(builder, execution, buffers, obs_normalizer)?;
            Ok(Self::Staged(pool))
        } else {
            Ok(Self::Local(LocalWorkerPool::new(
                builder, execution, buffers,
            )?))
        }
    }

    fn with_buffers(&mut self, apply: impl FnOnce(&mut [TrajectoryBuffer<E::Tensor>])) {
        match self {
            Self::Local(pool) => pool.with_buffers(apply),
            Self::Staged(pool) => pool.with_buffers(apply),
        }
    }

    fn clear(&mut self) {
        self.with_buffers(|buffers| buffers.iter_mut().for_each(TrajectoryBuffer::clear))
    }
}

enum Views<'a, T: R2lTensor> {
    Local(ArrayMap<'a, TrajectoryView<'a, T>>),
    Staged(Vec<TrajectoryView<'a, T>>),
}

impl<'a, T: R2lTensor> AsRef<[TrajectoryView<'a, T>]> for Views<'a, T> {
    fn as_ref(&self) -> &[TrajectoryView<'a, T>] {
        match self {
            Self::Local(views) => views.as_ref(),
            Self::Staged(views) => views,
        }
    }
}

/// Rollout collector used by training assemblies.
pub struct RolloutSampler<E: Env> {
    pool: Pool<E>,
    mode: RolloutMode,
    pub(crate) reward_normalizer: Option<RewardNormalizer>,
}

impl<E: Env + 'static> RolloutSampler<E> {
    /// Builds workers and resets their environments once.
    ///
    /// # Arguments
    /// * `builder` - Factories used on the thread that owns each environment.
    /// * `execution` - Inline or dedicated-thread execution.
    /// * `mode` - Collection bound applied independently to each environment.
    /// * `obs_normalizer` - Shared statistics; enables staged collection when present.
    /// * `reward_normalization` - Optional (discount, clipping bound) for return-based normalization.
    pub(crate) fn new(
        builder: EnvBuilderType<E>,
        execution: SamplerExecutionMode,
        mode: RolloutMode,
        obs_normalizer: Option<ObsNormalizer>,
        reward_normalizer: Option<RewardNormalizer>,
    ) -> Result<Self> {
        Ok(Self {
            pool: Pool::build(builder, execution, obs_normalizer)?,
            mode,
            reward_normalizer,
        })
    }

    pub(crate) fn obs_normalizer(&self) -> Option<ObsNormalizer> {
        match &self.pool {
            Pool::Local(_) => None,
            Pool::Staged(pool) => Some(pool.normalizer()),
        }
    }

    pub(crate) fn restore_obs_normalizer(
        &mut self,
        snapshot: crate::normalizer::NormalizerSnapshot,
    ) -> Result<()> {
        let Pool::Staged(pool) = &mut self.pool else {
            return Err(Error::invalid_state(
                "restore normalizer",
                "observation normalization is disabled",
            ));
        };
        pool.restore_normalizer(snapshot)?;
        self.pool.clear();
        if let Some(normalizer) = &mut self.reward_normalizer {
            normalizer.reset_returns();
        }
        Ok(())
    }
}

impl<E: Env + 'static> Sampler for RolloutSampler<E> {
    type Tensor = E::Tensor;

    fn reset_all_envs(&mut self) -> Result<()> {
        self.pool.clear();
        match &mut self.pool {
            Pool::Local(pool) => pool.reset()?,
            Pool::Staged(pool) => pool.reset()?,
        }
        if let Some(normalizer) = &mut self.reward_normalizer {
            normalizer.reset_returns();
        }
        Ok(())
    }

    fn collect_rollouts<A: Actor<Tensor = E::Tensor> + Clone>(&mut self, actor: A) -> Result<()> {
        self.pool.clear();
        let actor: Policy<E::Tensor> = Arc::new(actor);
        match &mut self.pool {
            Pool::Local(pool) => pool.collect(&actor, self.mode),
            Pool::Staged(pool) => pool.collect(&actor, self.mode),
        }?;
        if let Some(normalizer) = &mut self.reward_normalizer {
            self.pool
                .with_buffers(|buffers| normalizer.normalize(buffers));
        }
        Ok(())
    }

    fn trajectory_views(&mut self) -> impl AsRef<[TrajectoryView<'_, E::Tensor>]> {
        match &mut self.pool {
            Pool::Local(pool) => Views::Local(pool.views()),
            Pool::Staged(pool) => Views::Staged(pool.views()),
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct SamplerBuilder {
    pub rollout_mode: RolloutMode,
    pub execution_mode: SamplerExecutionMode,
}

impl Default for SamplerBuilder {
    fn default() -> Self {
        Self {
            rollout_mode: RolloutMode::step_bound(1024),
            execution_mode: SamplerExecutionMode::MultiThreaded,
        }
    }
}

impl SamplerBuilder {
    pub fn build<E: Env + 'static>(
        self,
        env_builder: EnvBuilderType<E>,
        obs_normalizer: Option<ObsNormalizer>,
        reward_normalizer: Option<RewardNormalizer>,
    ) -> Result<RolloutSampler<E>> {
        let Self {
            rollout_mode,
            execution_mode,
        } = self;
        RolloutSampler::new(
            env_builder,
            execution_mode,
            rollout_mode,
            obs_normalizer,
            reward_normalizer,
        )
    }
}
