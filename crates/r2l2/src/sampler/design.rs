//! Standalone sampler prototype; deliberately not wired into the builders yet.
//! Policies belong to collection requests, while environments survive requests.
#![allow(dead_code)]

use std::{
    num::NonZeroUsize,
    thread::{self, JoinHandle},
};

use bimodal_array::{ArrayHandle, ArrayMap, ElementHandle, bimodal_array};
use crossbeam::channel::{Receiver, Sender, unbounded};
use r2l_core::{
    buffers::{
        Memory,
        buffer::{TrajectoryBuffer, TrajectoryView},
    },
    env::{Env, EnvBuilderType, Snapshot},
    error::{Error, Result},
    models::Actor,
    on_policy::algorithm::Sampler,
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

type Policy<T> = Box<dyn Actor<Tensor = T>>;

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

// Channel closure shuts down idle workers. A handler always joins its thread.
struct WorkerThread<C> {
    commands: Option<Sender<C>>,
    replies: Receiver<Result<()>>,
    thread: Option<JoinHandle<()>>,
}

impl<C: Send + 'static> WorkerThread<C> {
    fn spawn(run: impl FnOnce(Receiver<C>, Sender<Result<()>>) + Send + 'static) -> Result<Self> {
        let (commands, requests) = unbounded();
        let (replies, responses) = unbounded();
        let seed = sample_u64();
        let thread = thread::Builder::new()
            .spawn(move || {
                set_seed(seed);
                run(requests, replies);
            })
            .map_err(Error::wrap)?;
        let worker = Self {
            commands: Some(commands),
            replies: responses,
            thread: Some(thread),
        };
        worker.wait()?;
        Ok(worker)
    }

    fn send(&self, command: C) -> Result<()> {
        self.commands
            .as_ref()
            .expect("live worker")
            .send(command)
            .map_err(|_| Error::invalid_state("sampler worker", "command channel disconnected"))
    }

    fn wait(&self) -> Result<()> {
        self.replies.recv().map_err(Error::wrap)?
    }
}

impl<C> Drop for WorkerThread<C> {
    fn drop(&mut self) {
        drop(self.commands.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct LocalWorker<E: Env> {
    env: Stepper<E>,
    state: E::Tensor,
    buffer: ElementHandle<TrajectoryBuffer<E::Tensor>>,
}

impl<E: Env> LocalWorker<E> {
    fn build(
        builder: &EnvBuilderType<E>,
        index: usize,
        buffer: ElementHandle<TrajectoryBuffer<E::Tensor>>,
    ) -> Result<Self> {
        let (env, state) = Stepper::build(builder, index)?;
        Ok(Self { env, state, buffer })
    }

    fn collect(&mut self, actor: &dyn Actor<Tensor = E::Tensor>, mode: RolloutMode) -> Result<()> {
        let mut buffer = self
            .buffer
            .lock()
            .map_err(|error| Error::invalid_state("sampler buffer access", format!("{error:?}")))?;
        let mut completed = 0;
        while completed < mode.limit() {
            let memory = self.env.step(actor, &mut self.state)?;
            completed += mode.advance(&memory);
            buffer.push(memory);
        }
        Ok(())
    }
}

enum LocalCommand<T: R2lTensor> {
    Collect(Policy<T>, RolloutMode),
    Reset,
}

struct LocalWorkerHandler<E: Env> {
    thread: WorkerThread<LocalCommand<E::Tensor>>,
}

impl<E: Env + 'static> LocalWorkerHandler<E> {
    fn build(
        builder: EnvBuilderType<E>,
        index: usize,
        buffer: ElementHandle<TrajectoryBuffer<E::Tensor>>,
    ) -> Result<Self> {
        let thread = WorkerThread::spawn(move |commands, replies| {
            let mut worker = match LocalWorker::build(&builder, index, buffer) {
                Ok(worker) => worker,
                Err(error) => {
                    let _ = replies.send(Err(error));
                    return;
                }
            };
            if replies.send(Ok(())).is_err() {
                return;
            }
            while let Ok(command) = commands.recv() {
                let result = match command {
                    LocalCommand::Collect(policy, mode) => worker.collect(policy.as_ref(), mode),
                    LocalCommand::Reset => worker.env.reset(&mut worker.state),
                };
                if replies.send(result).is_err() {
                    break;
                }
            }
        })?;
        Ok(Self { thread })
    }
}

enum LocalWorkers<E: Env> {
    SingleThreaded(Vec<LocalWorker<E>>),
    MultiThreaded(Vec<LocalWorkerHandler<E>>),
}

impl<E: Env + 'static> LocalWorkers<E> {
    fn collect<A: Actor<Tensor = E::Tensor> + Clone>(
        &mut self,
        actor: &A,
        mode: RolloutMode,
    ) -> Result<()> {
        match self {
            Self::SingleThreaded(workers) => {
                workers.iter_mut().try_for_each(|w| w.collect(actor, mode))
            }
            Self::MultiThreaded(workers) => Self::dispatch(workers, || {
                LocalCommand::Collect(Box::new(actor.clone()), mode)
            }),
        }
    }

    fn reset(&mut self) -> Result<()> {
        match self {
            Self::SingleThreaded(workers) => workers
                .iter_mut()
                .try_for_each(|w| w.env.reset(&mut w.state)),
            Self::MultiThreaded(workers) => Self::dispatch(workers, || LocalCommand::Reset),
        }
    }

    fn dispatch(
        workers: &[LocalWorkerHandler<E>],
        mut command: impl FnMut() -> LocalCommand<E::Tensor>,
    ) -> Result<()> {
        let dispatched: Vec<_> = workers.iter().map(|w| w.thread.send(command())).collect();
        let mut result = Ok(());
        // Drain every successful dispatch, including when another worker failed.
        for (worker, sent) in workers.iter().zip(dispatched) {
            let reply = sent.and_then(|()| worker.thread.wait());
            result = result.and(reply);
        }
        result
    }
}

struct LocalWorkerPool<E: Env> {
    workers: LocalWorkers<E>,
    buffers: ArrayHandle<TrajectoryBuffer<E::Tensor>>,
}

struct StagedWorker<E: Env> {
    env: Stepper<E>,
    state: ElementHandle<E::Tensor>,
}

impl<E: Env> StagedWorker<E> {
    fn build(
        builder: &EnvBuilderType<E>,
        index: usize,
        mut state: ElementHandle<E::Tensor>,
    ) -> Result<Self> {
        let (env, initial) = Stepper::build(builder, index)?;
        *state.lock().map_err(|error| {
            Error::invalid_state("sampler buffer access", format!("{error:?}"))
        })? = initial;
        Ok(Self { env, state })
    }

    fn step(&mut self, actor: &dyn Actor<Tensor = E::Tensor>) -> Result<Memory<E::Tensor>> {
        self.env.step(
            actor,
            &mut *self.state.lock().map_err(|error| {
                Error::invalid_state("sampler buffer access", format!("{error:?}"))
            })?,
        )
    }

    fn reset(&mut self) -> Result<()> {
        self.env.reset(
            &mut *self.state.lock().map_err(|error| {
                Error::invalid_state("sampler buffer access", format!("{error:?}"))
            })?,
        )
    }
}

// One policy per rollout session; step signals carry no policy.
enum StagedCommand<T: R2lTensor> {
    Collect {
        policy: Policy<T>,
        steps: Receiver<()>,
        memories: Sender<Result<Memory<T>>>,
    },
    Reset,
}

struct StagedSession<T: R2lTensor> {
    steps: Sender<()>,
    memories: Receiver<Result<Memory<T>>>,
}

struct StagedWorkerHandler<E: Env> {
    thread: WorkerThread<StagedCommand<E::Tensor>>,
}

impl<E: Env + 'static> StagedWorkerHandler<E> {
    fn build(
        builder: EnvBuilderType<E>,
        index: usize,
        state: ElementHandle<E::Tensor>,
    ) -> Result<Self> {
        let thread = WorkerThread::spawn(move |commands, replies| {
            let mut worker = match StagedWorker::build(&builder, index, state) {
                Ok(worker) => worker,
                Err(error) => {
                    let _ = replies.send(Err(error));
                    return;
                }
            };
            if replies.send(Ok(())).is_err() {
                return;
            }
            while let Ok(command) = commands.recv() {
                let result = match command {
                    StagedCommand::Collect {
                        policy,
                        steps,
                        memories,
                    } => {
                        while steps.recv().is_ok() {
                            if memories.send(worker.step(policy.as_ref())).is_err() {
                                break;
                            }
                        }
                        // Policy drops before the completion acknowledgement.
                        Ok(())
                    }
                    StagedCommand::Reset => worker.reset(),
                };
                if replies.send(result).is_err() {
                    break;
                }
            }
        })?;
        Ok(Self { thread })
    }

    fn begin<A: Actor<Tensor = E::Tensor> + Clone>(
        &self,
        actor: &A,
    ) -> Result<StagedSession<E::Tensor>> {
        let (steps, requests) = unbounded();
        let (memories, responses) = unbounded();
        self.thread.send(StagedCommand::Collect {
            policy: Box::new(actor.clone()),
            steps: requests,
            memories,
        })?;
        Ok(StagedSession {
            steps,
            memories: responses,
        })
    }
}

enum StagedWorkers<E: Env> {
    SingleThreaded(Vec<StagedWorker<E>>),
    MultiThreaded(Vec<StagedWorkerHandler<E>>),
}

impl<E: Env + 'static> StagedWorkers<E> {
    fn reset(&mut self) -> Result<()> {
        match self {
            Self::SingleThreaded(workers) => workers.iter_mut().try_for_each(StagedWorker::reset),
            Self::MultiThreaded(workers) => {
                let sent: Vec<_> = workers
                    .iter()
                    .map(|w| w.thread.send(StagedCommand::Reset))
                    .collect();
                let mut result = Ok(());
                for (worker, sent) in workers.iter().zip(sent) {
                    let reply = sent.and_then(|()| worker.thread.wait());
                    result = result.and(reply);
                }
                result
            }
        }
    }

    fn begin<'a, A: Actor<Tensor = E::Tensor> + Clone>(
        &'a mut self,
        actor: &'a A,
    ) -> Result<StagedCollection<'a, E>> {
        match self {
            Self::SingleThreaded(workers) => Ok(StagedCollection::Inline { workers, actor }),
            Self::MultiThreaded(workers) => {
                let mut sessions = Vec::with_capacity(workers.len());
                for worker in workers.iter() {
                    match worker.begin(actor) {
                        Ok(session) => sessions.push(session),
                        Err(error) => {
                            let count = sessions.len();
                            drop(sessions);
                            for worker in &workers[..count] {
                                let _ = worker.thread.wait();
                            }
                            return Err(error);
                        }
                    }
                }
                Ok(StagedCollection::Threaded { workers, sessions })
            }
        }
    }
}

enum StagedCollection<'a, E: Env> {
    Inline {
        workers: &'a mut [StagedWorker<E>],
        actor: &'a dyn Actor<Tensor = E::Tensor>,
    },
    Threaded {
        workers: &'a [StagedWorkerHandler<E>],
        sessions: Vec<StagedSession<E::Tensor>>,
    },
}

impl<E: Env + 'static> StagedCollection<'_, E> {
    fn step(&mut self, active: &[usize]) -> Result<Vec<Memory<E::Tensor>>> {
        match self {
            Self::Inline { workers, actor } => {
                active.iter().map(|&i| workers[i].step(*actor)).collect()
            }
            Self::Threaded { sessions, .. } => {
                let sent: Vec<_> = active
                    .iter()
                    .map(|&i| sessions[i].steps.send(()).map_err(Error::wrap))
                    .collect();
                let mut memories = Vec::with_capacity(active.len());
                let mut result = Ok(());
                for (&index, sent) in active.iter().zip(sent) {
                    let reply =
                        sent.and_then(|()| sessions[index].memories.recv().map_err(Error::wrap)?);
                    match reply {
                        Ok(memory) => memories.push(memory),
                        Err(error) => result = result.and(Err(error)),
                    }
                }
                result.map(|()| memories)
            }
        }
    }

    fn finish(self) -> Result<()> {
        match self {
            Self::Inline { .. } => Ok(()),
            Self::Threaded { workers, sessions } => {
                drop(sessions);
                let mut result = Ok(());
                for worker in workers {
                    let reply = worker.thread.wait();
                    result = result.and(reply);
                }
                result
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

    fn collect<A: Actor<Tensor = E::Tensor> + Clone>(
        &mut self,
        actor: &A,
        mode: RolloutMode,
    ) -> Result<()> {
        let mut session = self.workers.begin(actor)?;
        let read_only = self.obs_normalizer.with_mode(NormalizerMode::ReadOnly);
        let result = (|| {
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
                let memories = session.step(&active)?;
                Self::normalize_states(&mut self.states, &self.obs_normalizer, &active)?;
                for (index, mut memory) in active.into_iter().zip(memories) {
                    // Terminal observations differ from the reset observations in states.
                    read_only.apply_tensor_in_place(&mut memory.next_state)?;
                    completed[index] += mode.advance(&memory);
                    self.buffers[index].push(memory);
                }
            }
        })();
        let finished = session.finish();
        result.and(finished)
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
            let shape = builder.env_description()?.observation_shape();
            let placeholder =
                E::Tensor::from_vec_and_shape(vec![0.0; shape.num_elements()], shape)?;
            let (states, handles) = bimodal_array(vec![placeholder; builder.num_envs()]);
            let workers = match execution {
                ExecutionMode::SingleThreaded => StagedWorkers::SingleThreaded(
                    handles
                        .into_iter()
                        .enumerate()
                        .map(|(i, state)| StagedWorker::build(&builder, i, state))
                        .collect::<Result<_>>()?,
                ),
                ExecutionMode::MultiThreaded => StagedWorkers::MultiThreaded(
                    handles
                        .into_iter()
                        .enumerate()
                        .map(|(i, state)| StagedWorkerHandler::build(builder.clone(), i, state))
                        .collect::<Result<_>>()?,
                ),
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
                        .map(|(i, buffer)| LocalWorker::build(&builder, i, buffer))
                        .collect::<Result<_>>()?,
                ),
                ExecutionMode::MultiThreaded => LocalWorkers::MultiThreaded(
                    handles
                        .into_iter()
                        .enumerate()
                        .map(|(i, buffer)| LocalWorkerHandler::build(builder.clone(), i, buffer))
                        .collect::<Result<_>>()?,
                ),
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
    needs_reset: bool,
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
            needs_reset: false,
        })
    }
}

impl<E: Env + 'static> Sampler for RolloutSampler<E> {
    type Tensor = E::Tensor;

    fn reset_all_envs(&mut self) -> Result<()> {
        self.needs_reset = true;
        self.pool.clear()?;
        match &mut self.pool {
            Pool::Local(pool) => pool.workers.reset()?,
            Pool::Staged(pool) => pool.reset()?,
        }
        if let Some(normalizer) = &mut self.reward_normalizer {
            normalizer.reset_returns();
        }
        self.needs_reset = false;
        Ok(())
    }

    fn collect_rollouts<A: Actor<Tensor = E::Tensor> + Clone>(&mut self, actor: A) -> Result<()> {
        if self.needs_reset {
            return Err(Error::invalid_state(
                "collect rollouts",
                "reset environments after a failed collection",
            ));
        }
        self.needs_reset = true;
        self.pool.clear()?;
        let result = match &mut self.pool {
            Pool::Local(pool) => pool.workers.collect(&actor, self.mode),
            Pool::Staged(pool) => pool.collect(&actor, self.mode),
        };
        if let Err(error) = result {
            // All dispatched work has completed before touching shared buffers.
            let _ = self.pool.clear();
            return Err(error);
        }
        if let Some(normalizer) = &mut self.reward_normalizer {
            self.pool
                .with_buffers(|buffers| normalizer.normalize(buffers))?;
        }
        self.needs_reset = false;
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
mod tests {
    use std::{
        cell::Cell,
        rc::Rc,
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
    };

    use r2l_core::{
        env::{EnvDescription, Space},
        running_mean::RunningMeanStd,
        tensor::VecTensor,
    };

    use super::*;

    // Rc deliberately proves that environments need not be Send.
    struct CounterEnv {
        step: usize,
        episode_length: usize,
        truncate: bool,
        fail: Arc<AtomicBool>,
        steps: Arc<AtomicUsize>,
        _local: Rc<()>,
    }

    impl Env for CounterEnv {
        type Tensor = VecTensor;

        fn reset(&mut self, _: u64) -> Result<VecTensor> {
            self.step = 0;
            Ok(VecTensor::from_vec(vec![0.0]))
        }

        fn step(&mut self, _: VecTensor) -> Result<Snapshot<VecTensor>> {
            if self.fail.swap(false, Ordering::SeqCst) {
                return Err(Error::invalid_state("test environment", "injected failure"));
            }
            self.steps.fetch_add(1, Ordering::SeqCst);
            self.step += 1;
            let done = self.step == self.episode_length;
            Ok(Snapshot::new(
                VecTensor::from_vec(vec![self.step as f32]),
                1.0,
                done && !self.truncate,
                done && self.truncate,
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

    // Cell deliberately proves that policies need not be Sync.
    struct TestPolicy {
        action: f32,
        calls: Cell<usize>,
        clones: Arc<AtomicUsize>,
        live: Arc<AtomicUsize>,
    }

    impl TestPolicy {
        fn new(action: f32) -> Self {
            Self {
                action,
                calls: Cell::new(0),
                clones: Arc::new(AtomicUsize::new(0)),
                live: Arc::new(AtomicUsize::new(1)),
            }
        }
    }

    impl Clone for TestPolicy {
        fn clone(&self) -> Self {
            self.clones.fetch_add(1, Ordering::SeqCst);
            self.live.fetch_add(1, Ordering::SeqCst);
            Self {
                action: self.action,
                calls: Cell::new(0),
                clones: self.clones.clone(),
                live: self.live.clone(),
            }
        }
    }

    impl Drop for TestPolicy {
        fn drop(&mut self) {
            self.live.fetch_sub(1, Ordering::SeqCst);
        }
    }

    impl Actor for TestPolicy {
        type Tensor = VecTensor;
        fn action(&self, _: VecTensor) -> Result<VecTensor> {
            self.calls.set(self.calls.get() + 1);
            Ok(VecTensor::from_vec(vec![self.action]))
        }
        fn mode_action(&self, observation: VecTensor) -> Result<VecTensor> {
            self.action(observation)
        }
    }

    fn builder(
        lengths: &[usize],
        fail: Arc<AtomicBool>,
        steps: Arc<AtomicUsize>,
    ) -> EnvBuilderType<CounterEnv> {
        let builders: Vec<_> = lengths
            .iter()
            .enumerate()
            .map(|(index, &episode_length)| {
                let fail = if index == 0 {
                    fail.clone()
                } else {
                    Arc::new(AtomicBool::new(false))
                };
                let steps = steps.clone();
                move || {
                    Ok(CounterEnv {
                        step: 0,
                        episode_length,
                        truncate: index == 1,
                        fail: fail.clone(),
                        steps: steps.clone(),
                        _local: Rc::new(()),
                    })
                }
            })
            .collect();
        EnvBuilderType::heterogeneous(builders).unwrap()
    }

    fn fixed_normalizer() -> Normalizer {
        Normalizer::new(
            NormalizerMode::ReadOnly,
            RunningMeanStd::build(
                VecTensor::from_vec(vec![10.0]),
                VecTensor::from_vec(vec![4.0]),
                1.0,
            ),
            None,
        )
    }

    fn modes() -> impl Iterator<Item = (ExecutionMode, bool)> {
        [ExecutionMode::SingleThreaded, ExecutionMode::MultiThreaded]
            .into_iter()
            .flat_map(|execution| {
                [false, true]
                    .into_iter()
                    .map(move |staged| (execution, staged))
            })
    }

    fn value(tensor: &VecTensor) -> f32 {
        tensor.to_vec().unwrap()[0]
    }

    #[test]
    fn rollouts_preserve_environment_state_but_release_policies() {
        for (execution, staged) in modes() {
            let builder = builder(
                &[10, 10],
                Arc::new(AtomicBool::new(false)),
                Arc::new(AtomicUsize::new(0)),
            );
            let mut sampler = RolloutSampler::new(
                builder,
                execution,
                RolloutMode::StepBound {
                    n_steps: NonZeroUsize::new(2).unwrap(),
                },
                staged.then(fixed_normalizer),
                None,
            )
            .unwrap();
            for (rollout, action) in [3.0, 7.0].into_iter().enumerate() {
                let policy = TestPolicy::new(action);
                let live = policy.live.clone();
                let clones = policy.clones.clone();
                sampler.collect_rollouts(policy).unwrap();
                assert_eq!(live.load(Ordering::SeqCst), 0);
                assert_eq!(
                    clones.load(Ordering::SeqCst),
                    if matches!(execution, ExecutionMode::MultiThreaded) {
                        2
                    } else {
                        0
                    }
                );
                let views = sampler.trajectory_views();
                for view in views.as_ref() {
                    assert_eq!(view.rewards.len(), 2);
                    assert_eq!(value(&view.actions[0]), action);
                    let initial = (rollout * 2) as f32;
                    let expected = if staged {
                        (initial - 10.0) / 2.0
                    } else {
                        initial
                    };
                    assert!((value(&view.states[0]) - expected).abs() < 1e-5);
                }
            }
            sampler.reset_all_envs().unwrap();
            assert!(
                sampler
                    .trajectory_views()
                    .as_ref()
                    .iter()
                    .all(|view| view.rewards.is_empty())
            );
            sampler.collect_rollouts(TestPolicy::new(0.0)).unwrap();
            assert!(
                (value(&sampler.trajectory_views().as_ref()[0].states[0])
                    - if staged { -5.0 } else { 0.0 })
                .abs()
                    < 1e-5
            );
        }
    }

    #[test]
    fn episode_bounds_include_truncation_and_preserve_terminal_observations() {
        for (execution, staged) in modes() {
            let builder = builder(
                &[2, 3],
                Arc::new(AtomicBool::new(false)),
                Arc::new(AtomicUsize::new(0)),
            );
            let mut sampler = RolloutSampler::new(
                builder,
                execution,
                RolloutMode::EpisodeBound {
                    n_episodes: NonZeroUsize::new(2).unwrap(),
                },
                staged.then(fixed_normalizer),
                None,
            )
            .unwrap();
            sampler.collect_rollouts(TestPolicy::new(0.0)).unwrap();
            let views = sampler.trajectory_views();
            for (i, view) in views.as_ref().iter().enumerate() {
                let length = i + 2;
                assert_eq!(view.rewards.len(), length * 2);
                assert_eq!(view.dones().filter(|done| *done).count(), 2);
                let terminal = value(&view.next_states[length - 1]);
                let reset = value(&view.states[length]);
                assert!(
                    (terminal
                        - if staged {
                            (length as f32 - 10.0) / 2.0
                        } else {
                            length as f32
                        })
                    .abs()
                        < 1e-5
                );
                assert!((reset - if staged { -5.0 } else { 0.0 }).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn staged_statistics_count_only_active_observations() {
        for execution in [ExecutionMode::SingleThreaded, ExecutionMode::MultiThreaded] {
            let builder = builder(
                &[1, 3],
                Arc::new(AtomicBool::new(false)),
                Arc::new(AtomicUsize::new(0)),
            );
            let normalizer = Normalizer::build(NormalizerMode::Update, None, [1]);
            let mut sampler = RolloutSampler::new(
                builder,
                execution,
                RolloutMode::EpisodeBound {
                    n_episodes: NonZeroUsize::new(1).unwrap(),
                },
                Some(normalizer.clone()),
                None,
            )
            .unwrap();
            sampler.collect_rollouts(TestPolicy::new(0.0)).unwrap();
            let snapshot = yaml_serde::to_value(normalizer.snapshot().unwrap()).unwrap();
            // Two initial observations, then 1 + 3 active steps. Terminal next
            // observations are read-only; reset observations update statistics.
            assert_eq!(snapshot["count"].as_f64().unwrap(), 6.0);
            assert!((snapshot["mean"][0].as_f64().unwrap() - 0.5).abs() < 1e-6);
        }
    }

    #[test]
    fn failures_drain_work_clear_partial_buffers_and_require_reset() {
        for (execution, staged) in modes() {
            let fail = Arc::new(AtomicBool::new(true));
            let steps = Arc::new(AtomicUsize::new(0));
            let builder = builder(&[10, 10], fail, steps.clone());
            let mut sampler = RolloutSampler::new(
                builder,
                execution,
                RolloutMode::StepBound {
                    n_steps: NonZeroUsize::new(3).unwrap(),
                },
                staged.then(fixed_normalizer),
                None,
            )
            .unwrap();
            let policy = TestPolicy::new(0.0);
            let live = policy.live.clone();
            assert!(sampler.collect_rollouts(policy).is_err());
            assert_eq!(live.load(Ordering::SeqCst), 0);
            if matches!(execution, ExecutionMode::MultiThreaded) {
                assert_eq!(steps.load(Ordering::SeqCst), if staged { 1 } else { 3 });
            }
            assert!(
                sampler
                    .trajectory_views()
                    .as_ref()
                    .iter()
                    .all(|view| view.rewards.is_empty())
            );
            assert!(sampler.collect_rollouts(TestPolicy::new(0.0)).is_err());
            sampler.reset_all_envs().unwrap();
            sampler.collect_rollouts(TestPolicy::new(0.0)).unwrap();
            assert!(
                sampler
                    .trajectory_views()
                    .as_ref()
                    .iter()
                    .all(|view| view.rewards.len() == 3)
            );
        }
    }

    #[test]
    fn reward_returns_continue_across_rollouts_and_reset_with_environments() {
        for (execution, staged) in modes() {
            let builder = builder(
                &[10, 10],
                Arc::new(AtomicBool::new(false)),
                Arc::new(AtomicUsize::new(0)),
            );
            let mut sampler = RolloutSampler::new(
                builder,
                execution,
                RolloutMode::StepBound {
                    n_steps: NonZeroUsize::new(1).unwrap(),
                },
                staged.then(fixed_normalizer),
                Some((1.0, 1000.0)),
            )
            .unwrap();
            sampler.collect_rollouts(TestPolicy::new(0.0)).unwrap();
            sampler.collect_rollouts(TestPolicy::new(0.0)).unwrap();
            let statistics = sampler.reward_normalizer.as_ref().unwrap().statistics();
            assert!((statistics.mean - 1.5).abs() < 0.001);
            assert!((sampler.trajectory_views().as_ref()[0].rewards[0] - 2.0).abs() < 0.001);
            sampler.reset_all_envs().unwrap();
            sampler.collect_rollouts(TestPolicy::new(0.0)).unwrap();
            let statistics = sampler.reward_normalizer.as_ref().unwrap().statistics();
            assert!((statistics.mean - 4.0 / 3.0).abs() < 0.001);
        }
    }
}
