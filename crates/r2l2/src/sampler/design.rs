//! Standalone sampler prototype; deliberately not wired into the builders yet.
//! Policies belong to collection requests, while environments survive requests.
#![allow(dead_code)]

use std::{
    num::NonZeroUsize,
    sync::Arc,
    thread::{self, JoinHandle},
};

use bimodal_array::{
    ArrayHandle, ArrayMap, ElementHandle, ElementInitializer, bimodal_array,
    try_bimodal_array_uninit,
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

use crate::{
    normalizer::{Normalizer, NormalizerMode},
    utils::RewardNormalizer,
};

#[derive(Debug, Clone, Copy)]
pub(crate) enum RolloutMode {
    EpisodeBound { n_episodes: NonZeroUsize },
    StepBound { n_steps: NonZeroUsize },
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

#[derive(Debug, Clone, Copy)]
pub(crate) enum ExecutionMode {
    SingleThreaded,
    MultiThreaded,
}

type Policy<T> = Arc<dyn Actor<Tensor = T> + Sync>;

struct Stepper<E: Env>(E);

impl<E: Env> Stepper<E> {
    fn build(builder: &EnvBuilderType<E>, index: usize) -> Result<(Self, E::Tensor)> {
        let mut env = builder.build_idx(index)?;
        let state = env.reset(sample_u64())?;
        Ok((Self(env), state))
    }

    fn reset(&mut self, state: &mut E::Tensor) -> Result<()> {
        *state = self.0.reset(sample_u64())?;
        Ok(())
    }

    fn step(
        &mut self,
        actor: &dyn Actor<Tensor = E::Tensor>,
        state: &mut E::Tensor,
    ) -> Result<Memory<E::Tensor>> {
        let current_state = state.clone();
        let action = actor.action(state.clone())?;
        let Snapshot {
            state: next_state,
            reward,
            terminated,
            truncated,
        } = self.0.step(action.clone())?;
        *state = if terminated || truncated {
            self.0.reset(sample_u64())?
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

enum LocalCommand<T: R2lTensor> {
    Initialize,
    Collect(Policy<T>, RolloutMode),
    Reset,
}

struct LocalWorker<E: Env> {
    env: Stepper<E>,
    state: E::Tensor,
    buffer: ElementHandle<TrajectoryBuffer<E::Tensor>>,
    commands: command_barrier::Receiver<LocalCommand<E::Tensor>, Result<()>>,
}

impl<E: Env> LocalWorker<E> {
    fn initialize(
        builder: &EnvBuilderType<E>,
        index: usize,
        buffer: ElementHandle<TrajectoryBuffer<E::Tensor>>,
        mut commands: command_barrier::Receiver<LocalCommand<E::Tensor>, Result<()>>,
    ) -> Option<Self> {
        let command = commands.recv().ok()?;
        let initial = match &*command {
            LocalCommand::Initialize => Stepper::build(builder, index),
            _ => Err(Error::invalid_state(
                "initialize local worker",
                "expected initialization command",
            )),
        };
        match initial {
            Ok((env, state)) => {
                command.complete(Ok(()));
                Some(Self {
                    env,
                    state,
                    buffer,
                    commands,
                })
            }
            Err(error) => {
                command.complete(Err(error));
                None
            }
        }
    }

    fn collect(
        env: &mut Stepper<E>,
        state: &mut E::Tensor,
        buffer: &mut ElementHandle<TrajectoryBuffer<E::Tensor>>,
        actor: &dyn Actor<Tensor = E::Tensor>,
        mode: RolloutMode,
    ) -> Result<()> {
        let mut buffer = buffer
            .lock()
            .map_err(|error| Error::invalid_state("sampler buffer access", format!("{error:?}")))?;
        let mut completed = 0;
        while completed < mode.limit() {
            let memory = env.step(actor, state)?;
            completed += mode.advance(&memory);
            buffer.push(memory);
        }
        Ok(())
    }

    fn work(mut self) {
        while let Ok(command) = self.commands.recv() {
            let result = match &*command {
                LocalCommand::Initialize => Err(Error::invalid_state(
                    "initialize local worker",
                    "worker is already initialized",
                )),
                LocalCommand::Collect(policy, mode) => Self::collect(
                    &mut self.env,
                    &mut self.state,
                    &mut self.buffer,
                    policy.as_ref(),
                    *mode,
                ),
                LocalCommand::Reset => self.env.reset(&mut self.state),
            };
            command.complete(result);
        }
    }
}

type InlineLocalWorker<E> = (
    Stepper<E>,
    <E as Env>::Tensor,
    ElementHandle<TrajectoryBuffer<<E as Env>::Tensor>>,
);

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

struct LocalThreads<E: Env> {
    // Close receivers before worker handlers join their threads.
    commands: Broadcaster<LocalCommand<E::Tensor>, Result<()>>,
    workers: Vec<WorkerHandler>,
}

impl<E: Env + 'static> LocalThreads<E> {
    fn build(
        builder: &EnvBuilderType<E>,
        buffers: Vec<ElementHandle<TrajectoryBuffer<E::Tensor>>>,
    ) -> Result<Self> {
        let mut pool = Self {
            commands: Broadcaster::new(),
            workers: Vec::new(),
        };
        for (index, buffer) in buffers.into_iter().enumerate() {
            let commands = pool.commands.receiver();
            let id = commands.id();
            let builder = builder.clone();
            let seed = sample_u64();
            let thread = thread::Builder::new()
                .spawn(move || {
                    set_seed(seed);
                    if let Some(worker) = LocalWorker::initialize(&builder, index, buffer, commands)
                    {
                        worker.work();
                    }
                })
                .map_err(Error::wrap)?;
            pool.workers.push(WorkerHandler {
                id,
                thread: Some(thread),
            });
        }
        pool.broadcast(LocalCommand::Initialize)?;
        Ok(pool)
    }

    fn broadcast(&mut self, command: LocalCommand<E::Tensor>) -> Result<()> {
        let ids: Vec<_> = self.workers.iter().map(|worker| worker.id).collect();
        let replies = self
            .commands
            .broadcast(command, Some(&ids))
            .map_err(Error::wrap)?;
        replies
            .into_iter()
            .try_for_each(|reply| reply.result.map_err(Error::wrap)?)
    }
}

enum LocalWorkers<E: Env> {
    SingleThreaded(Vec<InlineLocalWorker<E>>),
    MultiThreaded(LocalThreads<E>),
}

impl<E: Env + 'static> LocalWorkers<E> {
    fn collect(&mut self, actor: &Policy<E::Tensor>, mode: RolloutMode) -> Result<()> {
        match self {
            Self::SingleThreaded(workers) => {
                workers.iter_mut().try_for_each(|(env, state, buffer)| {
                    LocalWorker::collect(env, state, buffer, actor.as_ref(), mode)
                })
            }
            Self::MultiThreaded(pool) => {
                pool.broadcast(LocalCommand::Collect(Arc::clone(actor), mode))
            }
        }
    }

    fn reset(&mut self) -> Result<()> {
        match self {
            Self::SingleThreaded(workers) => workers
                .iter_mut()
                .try_for_each(|(env, state, _)| env.reset(state)),
            Self::MultiThreaded(pool) => pool.broadcast(LocalCommand::Reset),
        }
    }
}

struct LocalWorkerPool<E: Env> {
    workers: LocalWorkers<E>,
    buffers: ArrayHandle<TrajectoryBuffer<E::Tensor>>,
}

// A retained command owns the policy; repeated broadcasts execute one step.
enum StagedCommand<T: R2lTensor> {
    Initialize,
    Step(Policy<T>),
    Reset,
}

type StagedResult<T> = Result<Option<Memory<T>>>;

struct StagedWorker<E: Env> {
    env: Stepper<E>,
    state: ElementHandle<E::Tensor>,
    commands: command_barrier::Receiver<StagedCommand<E::Tensor>, StagedResult<E::Tensor>>,
}

impl<E: Env> StagedWorker<E> {
    fn initialize(
        builder: &EnvBuilderType<E>,
        index: usize,
        slot: ElementInitializer<E::Tensor>,
        mut commands: command_barrier::Receiver<StagedCommand<E::Tensor>, StagedResult<E::Tensor>>,
    ) -> Option<Self> {
        let command = commands.recv().ok()?;
        let initial = match &*command {
            StagedCommand::Initialize => Stepper::build(builder, index),
            _ => Err(Error::invalid_state(
                "initialize staged worker",
                "expected initialization command",
            )),
        };
        match initial {
            Ok((env, state)) => {
                let state = slot.initialize(state);
                command.complete(Ok(None));
                Some(Self {
                    env,
                    state,
                    commands,
                })
            }
            Err(error) => {
                command.complete(Err(error));
                None
            }
        }
    }

    fn work(mut self) {
        while let Ok(command) = self.commands.recv() {
            let result = (|| {
                let mut state = self.state.lock().map_err(|error| {
                    Error::invalid_state("sampler buffer access", format!("{error:?}"))
                })?;
                match &*command {
                    StagedCommand::Initialize => Err(Error::invalid_state(
                        "initialize staged worker",
                        "worker is already initialized",
                    )),
                    StagedCommand::Step(policy) => {
                        self.env.step(policy.as_ref(), &mut *state).map(Some)
                    }
                    StagedCommand::Reset => self.env.reset(&mut *state).map(|()| None),
                }
            })();
            command.complete(result);
        }
    }
}

struct StagedThreads<E: Env> {
    // Close receivers before worker handlers join their threads.
    commands: Broadcaster<StagedCommand<E::Tensor>, StagedResult<E::Tensor>>,
    workers: Vec<WorkerHandler>,
}

impl<E: Env + 'static> StagedThreads<E> {
    fn outputs(
        replies: Vec<Reply<StagedResult<E::Tensor>>>,
    ) -> Result<Vec<Option<Memory<E::Tensor>>>> {
        // Broadcast has already awaited every selected guard. Missing completions
        // and application failures can now be propagated without further draining.
        replies
            .into_iter()
            .map(|reply| reply.result.map_err(Error::wrap)?)
            .collect()
    }

    fn build(builder: &EnvBuilderType<E>) -> Result<(Self, ArrayHandle<E::Tensor>)> {
        let mut pool = Self {
            commands: Broadcaster::new(),
            workers: Vec::new(),
        };
        let (states, slots) = try_bimodal_array_uninit(builder.num_envs()).map_err(|error| {
            Error::invalid_state("initialize sampler states", format!("{error:?}"))
        })?;
        for (index, slot) in slots.into_iter().enumerate() {
            let commands = pool.commands.receiver();
            let id = commands.id();
            let builder = builder.clone();
            let seed = sample_u64();
            let thread = thread::Builder::new()
                .spawn(move || {
                    set_seed(seed);
                    if let Some(worker) = StagedWorker::initialize(&builder, index, slot, commands)
                    {
                        worker.work();
                    }
                })
                .map_err(Error::wrap)?;
            pool.workers.push(WorkerHandler {
                id,
                thread: Some(thread),
            });
        }
        let all: Vec<_> = (0..pool.workers.len()).collect();
        pool.broadcast(StagedCommand::Initialize, &all)?;
        let states = states.wait_ready().map_err(Error::wrap)?;
        Ok((pool, states))
    }

    fn broadcast(
        &mut self,
        command: StagedCommand<E::Tensor>,
        active: &[usize],
    ) -> Result<Vec<Option<Memory<E::Tensor>>>> {
        let ids: Vec<_> = active.iter().map(|&i| self.workers[i].id).collect();
        let replies = self
            .commands
            .broadcast(command, Some(&ids))
            .map_err(Error::wrap)?;
        Self::outputs(replies)
    }

    fn repeat(&mut self, active: &[usize]) -> Result<Vec<Option<Memory<E::Tensor>>>> {
        let ids: Vec<_> = active.iter().map(|&i| self.workers[i].id).collect();
        let replies = self.commands.repeat(Some(&ids)).map_err(Error::wrap)?;
        Self::outputs(replies)
    }
}

enum StagedWorkers<E: Env> {
    SingleThreaded(Vec<(Stepper<E>, ElementHandle<E::Tensor>)>),
    MultiThreaded(StagedThreads<E>),
}

impl<E: Env + 'static> StagedWorkers<E> {
    fn reset(&mut self) -> Result<()> {
        match self {
            Self::SingleThreaded(workers) => workers.iter_mut().try_for_each(|(env, state)| {
                let mut state = state.lock().map_err(|error| {
                    Error::invalid_state("sampler buffer access", format!("{error:?}"))
                })?;
                env.reset(&mut *state)
            }),
            Self::MultiThreaded(pool) => {
                let all: Vec<_> = (0..pool.workers.len()).collect();
                pool.broadcast(StagedCommand::Reset, &all).map(|_| ())
            }
        }
    }

    fn step(
        &mut self,
        actor: &Policy<E::Tensor>,
        active: &[usize],
        first: bool,
    ) -> Result<Vec<Memory<E::Tensor>>> {
        match self {
            Self::SingleThreaded(workers) => active
                .iter()
                .map(|&i| {
                    let (env, state) = &mut workers[i];
                    let mut state = state.lock().map_err(|error| {
                        Error::invalid_state("sampler buffer access", format!("{error:?}"))
                    })?;
                    env.step(actor.as_ref(), &mut *state)
                })
                .collect(),
            Self::MultiThreaded(pool) => {
                let memories = if first {
                    pool.broadcast(StagedCommand::Step(Arc::clone(actor)), active)?
                } else {
                    pool.repeat(active)?
                };
                memories
                    .into_iter()
                    .map(|memory| {
                        memory.ok_or_else(|| {
                            Error::invalid_state(
                                "staged collection",
                                "selected worker returned no transition",
                            )
                        })
                    })
                    .collect()
            }
        }
    }
}

struct StagedWorkerPool<E: Env> {
    states: ArrayHandle<E::Tensor>,
    workers: StagedWorkers<E>,
    buffers: Vec<TrajectoryBuffer<E::Tensor>>,
    obs_normalizer: Normalizer,
}

impl<E: Env + 'static> StagedWorkerPool<E> {
    fn normalize_states(
        states: &mut ArrayHandle<E::Tensor>,
        normalizer: &Normalizer,
        active: &[usize],
    ) -> Result<()> {
        let mut states = states
            .lock()
            .map_err(|error| Error::invalid_state("sampler buffer access", format!("{error:?}")))?;
        // Inactive episode-bound workers already hold normalized observations.
        let mut observations: Vec<_> = active.iter().map(|&i| states[i].clone()).collect();
        normalizer.apply_slice_in_place(&mut observations)?;
        for (&index, observation) in active.iter().zip(observations) {
            states[index] = observation;
        }
        Ok(())
    }

    fn collect(&mut self, actor: &Policy<E::Tensor>, mode: RolloutMode) -> Result<()> {
        let mut first = true;
        let read_only = self.obs_normalizer.with_mode(NormalizerMode::ReadOnly);
        let mut completed = vec![0; self.buffers.len()];
        loop {
            let active: Vec<_> = completed
                .iter()
                .enumerate()
                .filter_map(|(i, &n)| (n < mode.limit()).then_some(i))
                .collect();
            if active.is_empty() {
                return Ok(());
            }
            let memories = self.workers.step(actor, &active, first)?;
            first = false;
            Self::normalize_states(&mut self.states, &self.obs_normalizer, &active)?;
            let mut batch = MultiMemory::with_capacity(memories.len());
            for memory in memories {
                batch.push_memory(memory);
            }
            // Terminal observations differ from the reset observations in states.
            read_only.apply_slice_in_place(batch.next_states_mut())?;
            for (index, memory) in active.into_iter().zip(batch.into_stored_memories_iter()) {
                completed[index] += mode.advance(&memory);
                self.buffers[index].push(memory);
            }
        }
    }

    fn reset(&mut self) -> Result<()> {
        self.workers.reset()?;
        Self::normalize_states(
            &mut self.states,
            &self.obs_normalizer,
            &(0..self.buffers.len()).collect::<Vec<_>>(),
        )
    }
}

enum Pool<E: Env> {
    Local(LocalWorkerPool<E>),
    Staged(StagedWorkerPool<E>),
}

impl<E: Env + 'static> Pool<E> {
    fn build(
        builder: EnvBuilderType<E>,
        execution: ExecutionMode,
        normalizer: Option<Normalizer>,
    ) -> Result<Self> {
        let buffers = vec![TrajectoryBuffer::default(); builder.num_envs()];
        if let Some(obs_normalizer) = normalizer {
            let (workers, states) = match execution {
                ExecutionMode::SingleThreaded => {
                    let (states, slots) =
                        try_bimodal_array_uninit(builder.num_envs()).map_err(|error| {
                            Error::invalid_state("initialize sampler states", format!("{error:?}"))
                        })?;
                    let workers = slots
                        .into_iter()
                        .enumerate()
                        .map(|(index, slot)| {
                            let (env, state) = Stepper::build(&builder, index)?;
                            Ok((env, slot.initialize(state)))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let states = states.wait_ready().map_err(Error::wrap)?;
                    (StagedWorkers::SingleThreaded(workers), states)
                }
                ExecutionMode::MultiThreaded => {
                    let (workers, states) = StagedThreads::build(&builder)?;
                    (StagedWorkers::MultiThreaded(workers), states)
                }
            };
            let mut pool = StagedWorkerPool {
                states,
                workers,
                buffers,
                obs_normalizer,
            };
            StagedWorkerPool::<E>::normalize_states(
                &mut pool.states,
                &pool.obs_normalizer,
                &(0..builder.num_envs()).collect::<Vec<_>>(),
            )?;
            Ok(Self::Staged(pool))
        } else {
            let (buffers, handles) = bimodal_array(buffers);
            let workers = match execution {
                ExecutionMode::SingleThreaded => LocalWorkers::SingleThreaded(
                    handles
                        .into_iter()
                        .enumerate()
                        .map(|(i, buffer)| {
                            let (env, state) = Stepper::build(&builder, i)?;
                            Ok((env, state, buffer))
                        })
                        .collect::<Result<_>>()?,
                ),
                ExecutionMode::MultiThreaded => {
                    LocalWorkers::MultiThreaded(LocalThreads::build(&builder, handles)?)
                }
            };
            Ok(Self::Local(LocalWorkerPool { workers, buffers }))
        }
    }

    fn with_buffers(
        &mut self,
        apply: impl FnOnce(&mut [TrajectoryBuffer<E::Tensor>]),
    ) -> Result<()> {
        match self {
            Self::Local(pool) => apply(&mut pool.buffers.lock().map_err(|error| {
                Error::invalid_state("sampler buffer access", format!("{error:?}"))
            })?),
            Self::Staged(pool) => apply(&mut pool.buffers),
        }
        Ok(())
    }

    fn clear(&mut self) -> Result<()> {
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

pub(crate) struct RolloutSampler<E: Env> {
    pool: Pool<E>,
    mode: RolloutMode,
    reward_normalizer: Option<RewardNormalizer>,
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
        execution: ExecutionMode,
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
}

// Core Sampler currently accepts any Actor + Clone; it cannot express Sync.
// Keep this prototype API inherent until the core policy boundary is redesigned.
impl<E: Env + 'static> RolloutSampler<E> {
    fn reset_all_envs(&mut self) -> Result<()> {
        self.pool.clear()?;
        match &mut self.pool {
            Pool::Local(pool) => pool.workers.reset()?,
            Pool::Staged(pool) => pool.reset()?,
        }
        if let Some(normalizer) = &mut self.reward_normalizer {
            normalizer.reset_returns();
        }
        Ok(())
    }

    fn collect_rollouts<A: Actor<Tensor = E::Tensor> + Sync>(&mut self, actor: A) -> Result<()> {
        self.pool.clear()?;
        let actor: Policy<E::Tensor> = Arc::new(actor);
        match &mut self.pool {
            Pool::Local(pool) => pool.workers.collect(&actor, self.mode),
            Pool::Staged(pool) => pool.collect(&actor, self.mode),
        }?;
        if let Some(normalizer) = &mut self.reward_normalizer {
            self.pool
                .with_buffers(|buffers| normalizer.normalize(buffers))?;
        }
        Ok(())
    }

    fn trajectory_views(&mut self) -> impl AsRef<[TrajectoryView<'_, E::Tensor>]> {
        match &mut self.pool {
            Pool::Local(pool) => Views::Local(
                pool.buffers
                    .lock_map(|buffer| buffer.to_trajectory_view())
                    .expect("idle sampler buffers"),
            ),
            Pool::Staged(pool) => Views::Staged(
                pool.buffers
                    .iter()
                    .map(TrajectoryBuffer::to_trajectory_view)
                    .collect(),
            ),
        }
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
        execution: ExecutionMode,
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
            ExecutionMode::MultiThreaded,
            RolloutMode::EpisodeBound {
                n_episodes: NonZeroUsize::new(1).unwrap(),
            },
            true,
        )
    }

    #[test]
    fn local_workers_collect_whole_bounds_and_reset() {
        for execution in [ExecutionMode::SingleThreaded, ExecutionMode::MultiThreaded] {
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
        let temporary = threads.commands.receiver();
        let missing = temporary.id();
        drop(temporary);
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
                ExecutionMode::MultiThreaded,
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
                ExecutionMode::MultiThreaded,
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
                assert!(sampler.reset_all_envs().is_err());
            } else {
                assert!(error.to_string().contains("injected inference failure"));
                sampler.reset_all_envs().unwrap();
                sampler.collect_rollouts(Policy).unwrap();
            }
        }
    }
}
