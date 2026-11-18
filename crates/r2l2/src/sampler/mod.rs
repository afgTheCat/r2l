//! Rollout collection with local or staged environment workers.
//! Policies belong to collection requests, while environments survive requests.

use std::{
    num::NonZeroUsize,
    sync::Arc,
    thread::{self, JoinHandle},
};

use bimodal_array::{
    ArrayHandle, ArrayMap, ElementHandle, ElementInitializer, bimodal_array, bimodal_array_uninit,
};
use command_barrier::{Broadcaster, ReceiverId, Reply};
use r2l_core::{
    buffers::{
        Memory, MultiMemory,
        buffer::{TrajectoryBuffer, TrajectoryView},
    },
    env::{Env, EnvBuilderType, Snapshot},
    error::{Error, Result},
    models::Actor,
    rng::{sample_u64, set_seed},
    tensor::R2lTensor,
};
use serde::{Deserialize, Serialize};

use crate::{
    normalizer::{Normalizer, NormalizerMode},
    utils::RewardNormalizer,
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

mod local_worker_pool;
mod staged_worker_pool;

use local_worker_pool::*;
use staged_worker_pool::*;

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
        normalizer: Option<Normalizer>,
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
        obs_normalizer: Option<Normalizer>,
        reward_normalization: Option<(f32, f32)>,
    ) -> Result<Self> {
        let count = NonZeroUsize::new(builder.num_envs()).expect("nonempty environment builder");
        let reward_normalizer =
            reward_normalization.map(|(gamma, clip)| RewardNormalizer::new(count, gamma, clip));
        Ok(Self {
            pool: Pool::build(builder, execution, obs_normalizer)?,
            mode,
            reward_normalizer,
        })
    }

    pub(crate) fn obs_normalizer(&self) -> Option<Normalizer> {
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

    pub(crate) fn reset_all_envs(&mut self) -> Result<()> {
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

    pub(crate) fn collect_rollouts<A: Actor<Tensor = E::Tensor>>(
        &mut self,
        actor: A,
    ) -> Result<()> {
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

    pub(crate) fn trajectory_views(&mut self) -> impl AsRef<[TrajectoryView<'_, E::Tensor>]> {
        match &mut self.pool {
            Pool::Local(pool) => Views::Local(pool.views()),
            Pool::Staged(pool) => Views::Staged(pool.views()),
        }
    }
}

impl<E: Env + 'static> r2l_core::on_policy::algorithm::Sampler for RolloutSampler<E> {
    type Tensor = E::Tensor;
    fn reset_all_envs(&mut self) -> Result<()> {
        self.reset_all_envs()
    }
    fn collect_rollouts<A: Actor<Tensor = E::Tensor> + Clone>(&mut self, actor: A) -> Result<()> {
        self.collect_rollouts(actor)
    }
    fn trajectory_views(&mut self) -> impl AsRef<[TrajectoryView<'_, E::Tensor>]> {
        self.trajectory_views()
    }
}

#[cfg(test)]
mod selection_tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use r2l_core::{
        env::{EnvDescription, Space},
        tensor::VecTensor,
    };

    use super::*;

    struct Counter {
        steps: Arc<AtomicUsize>,
        position: usize,
        limit: usize,
    }

    impl Env for Counter {
        type Tensor = VecTensor;
        fn reset(&mut self, _: u64) -> Result<VecTensor> {
            self.position = 0;
            Ok(VecTensor::from_vec(vec![0.0]))
        }
        fn step(&mut self, _: VecTensor) -> Result<Snapshot<VecTensor>> {
            self.steps.fetch_add(1, Ordering::SeqCst);
            self.position += 1;
            Ok(Snapshot::new(
                VecTensor::from_vec(vec![self.position as f32]),
                1.0,
                self.position == self.limit,
                false,
            ))
        }
        fn env_description(&self) -> EnvDescription<VecTensor> {
            EnvDescription::new(
                Space::Box {
                    min: None,
                    max: None,
                    shape: [1].into(),
                },
                Space::Discrete(2),
            )
        }
    }

    struct Policy;
    impl Actor for Policy {
        type Tensor = VecTensor;
        fn action(&self, observation: VecTensor) -> Result<VecTensor> {
            Ok(observation)
        }
        fn mode_action(&self, observation: VecTensor) -> Result<VecTensor> {
            Ok(observation)
        }
    }

    fn sampler_with(
        execution: SamplerExecutionMode,
        mode: RolloutMode,
        staged: bool,
    ) -> (RolloutSampler<Counter>, Vec<Arc<AtomicUsize>>) {
        let counts: Vec<_> = (0..2).map(|_| Arc::new(AtomicUsize::new(0))).collect();
        let factories: Vec<_> = counts
            .iter()
            .enumerate()
            .map(|(i, count)| {
                let count = Arc::clone(count);
                move || {
                    Ok(Counter {
                        steps: Arc::clone(&count),
                        position: 0,
                        limit: i * 2 + 1,
                    })
                }
            })
            .collect();
        let sampler = RolloutSampler::new(
            EnvBuilderType::heterogeneous(factories).unwrap(),
            execution,
            mode,
            staged.then(|| Normalizer::build(NormalizerMode::Update, None, [1])),
            None,
        )
        .unwrap();
        (sampler, counts)
    }

    fn sampler() -> (RolloutSampler<Counter>, Vec<Arc<AtomicUsize>>) {
        sampler_with(
            SamplerExecutionMode::MultiThreaded,
            RolloutMode::EpisodeBound {
                n_episodes: NonZeroUsize::new(1).unwrap(),
            },
            true,
        )
    }

    #[test]
    fn local_workers_collect_whole_bounds_and_reset() {
        for execution in [
            SamplerExecutionMode::SingleThreaded,
            SamplerExecutionMode::MultiThreaded,
        ] {
            for mode in [
                RolloutMode::StepBound {
                    n_steps: NonZeroUsize::new(4).unwrap(),
                },
                RolloutMode::EpisodeBound {
                    n_episodes: NonZeroUsize::new(2).unwrap(),
                },
            ] {
                let (mut sampler, counts) = sampler_with(execution, mode, false);
                let expected = match mode {
                    RolloutMode::StepBound { .. } => [4, 4],
                    RolloutMode::EpisodeBound { .. } => [2, 6],
                };
                for round in 1..=2 {
                    sampler.collect_rollouts(Policy).unwrap();
                    let views = sampler.trajectory_views();
                    for (index, view) in views.as_ref().iter().enumerate() {
                        assert_eq!(view.rewards.len(), expected[index]);
                        assert_eq!(
                            counts[index].load(Ordering::SeqCst),
                            round * expected[index]
                        );
                    }
                }
                sampler.reset_all_envs().unwrap();
                sampler.collect_rollouts(Policy).unwrap();
                assert!(
                    sampler
                        .trajectory_views()
                        .as_ref()
                        .iter()
                        .all(|view| view.states[0].to_vec().unwrap() == [0.0])
                );
            }
        }
    }

    #[test]
    fn completed_workers_are_not_stepped_and_rejoin_the_next_rollout() {
        let (mut sampler, counts) = sampler();
        for round in 1..=2 {
            sampler.collect_rollouts(Policy).unwrap();
            assert_eq!(counts[0].load(Ordering::SeqCst), round);
            assert_eq!(counts[1].load(Ordering::SeqCst), round * 3);
            let views = sampler.trajectory_views();
            assert_eq!(views.as_ref()[0].rewards.len(), 1);
            assert_eq!(views.as_ref()[1].rewards.len(), 3);
        }
        sampler.reset_all_envs().unwrap();
        sampler.collect_rollouts(Policy).unwrap();
        assert_eq!(counts[0].load(Ordering::SeqCst), 3);
        assert_eq!(counts[1].load(Ordering::SeqCst), 9);
    }

    #[test]
    fn missing_selection_returns_without_waiting_for_unpublished_results() {
        let (mut sampler, _) = sampler();
        let Pool::Staged(pool) = &mut sampler.pool else {
            unreachable!()
        };
        let StagedWorkers::MultiThreaded(threads) = &mut pool.workers else {
            unreachable!()
        };
        let missing = threads.missing_receiver_id();
        let original = threads.workers[0].id;
        threads.workers[0].id = missing;
        assert!(sampler.collect_rollouts(Policy).is_err());
        let Pool::Staged(pool) = &mut sampler.pool else {
            unreachable!()
        };
        let StagedWorkers::MultiThreaded(threads) = &mut pool.workers else {
            unreachable!()
        };
        threads.workers[0].id = original;
        sampler.reset_all_envs().unwrap();
        sampler.collect_rollouts(Policy).unwrap();
    }

    #[test]
    fn staged_initialization_populates_slots_without_extra_environments() {
        let builds = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&builds);
        let builder = EnvBuilderType::homogeneous(
            move || {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok(Counter {
                    steps: Arc::new(AtomicUsize::new(0)),
                    position: 99,
                    limit: 3,
                })
            },
            3,
        )
        .unwrap();
        let (_workers, mut states) = StagedThreads::build(&builder).unwrap();
        assert_eq!(builds.load(Ordering::SeqCst), 3);
        assert!(
            states
                .lock()
                .unwrap()
                .iter()
                .all(|state| state.to_vec().unwrap() == [0.0])
        );
    }

    #[test]
    fn initialization_propagates_failure_and_joins_other_workers() {
        for (staged, panic) in [(false, false), (false, true), (true, false), (true, true)] {
            let builds = Arc::new(AtomicUsize::new(0));
            let counter = Arc::clone(&builds);
            let builder = EnvBuilderType::homogeneous(
                move || {
                    if counter.fetch_add(1, Ordering::SeqCst) == 1 {
                        assert!(!panic, "injected construction panic");
                        return Err(Error::invalid_state(
                            "build environment",
                            "injected construction failure",
                        ));
                    }
                    Ok(Counter {
                        steps: Arc::new(AtomicUsize::new(0)),
                        position: 0,
                        limit: 3,
                    })
                },
                3,
            )
            .unwrap();
            let error = match RolloutSampler::new(
                builder,
                SamplerExecutionMode::MultiThreaded,
                RolloutMode::StepBound {
                    n_steps: NonZeroUsize::new(1).unwrap(),
                },
                staged.then(|| Normalizer::build(NormalizerMode::Update, None, [1])),
                None,
            ) {
                Ok(_) => panic!("construction should fail"),
                Err(error) => error,
            };
            if !panic {
                assert!(error.to_string().contains("injected construction failure"));
            }
            assert_eq!(builds.load(Ordering::SeqCst), 3);
        }
    }

    #[test]
    fn typed_step_replies_report_errors_and_panics_after_other_workers_finish() {
        struct FailingPolicy {
            calls: AtomicUsize,
            panic: bool,
        }
        impl Actor for FailingPolicy {
            type Tensor = VecTensor;
            fn action(&self, observation: VecTensor) -> Result<VecTensor> {
                if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    assert!(!self.panic, "injected inference panic");
                    return Err(Error::invalid_state(
                        "infer action",
                        "injected inference failure",
                    ));
                }
                Ok(observation)
            }
            fn mode_action(&self, observation: VecTensor) -> Result<VecTensor> {
                self.action(observation)
            }
        }
        for (staged, panic) in [(false, false), (false, true), (true, false), (true, true)] {
            let (mut sampler, counts) = sampler_with(
                SamplerExecutionMode::MultiThreaded,
                RolloutMode::StepBound {
                    n_steps: NonZeroUsize::new(2).unwrap(),
                },
                staged,
            );
            let error = sampler
                .collect_rollouts(FailingPolicy {
                    calls: AtomicUsize::new(0),
                    panic,
                })
                .unwrap_err();
            assert_eq!(
                counts
                    .iter()
                    .map(|count| count.load(Ordering::SeqCst))
                    .sum::<usize>(),
                if staged { 1 } else { 2 }
            );
            if panic {
                assert!(error.to_string().contains("without completing"));
            } else {
                assert!(error.to_string().contains("injected inference failure"));
                sampler.reset_all_envs().unwrap();
                sampler.collect_rollouts(Policy).unwrap();
            }
        }
    }
}
