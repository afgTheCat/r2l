use super::*;

// A retained command owns the policy; repeated broadcasts execute one step.
enum StagedCommand<T: R2lTensor> {
    Initialize,
    Step(Policy<T>),
    Reset,
}

type StagedResult<T> = Result<Option<Memory<T>>>;

struct StagedWorker<E: Env> {
    worker: Stepper<E, ElementHandle<E::Tensor>>,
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
        assert!(
            matches!(&*command, StagedCommand::Initialize),
            "expected initialization command"
        );
        match Stepper::build(builder, index) {
            Ok(stepper) => {
                let worker = stepper.into_staged(slot);
                command.complete(Ok(None));
                Some(Self { worker, commands })
            }
            Err(error) => {
                command.complete(Err(error));
                None
            }
        }
    }

    fn work(mut self) {
        while let Ok(command) = self.commands.recv() {
            let result = match &*command {
                StagedCommand::Initialize => unreachable!("worker is already initialized"),
                StagedCommand::Step(policy) => self.worker.step(policy.as_ref()).map(Some),
                StagedCommand::Reset => self.worker.reset().map(|()| None),
            };
            command.complete(result);
        }
    }
}

pub(super) struct StagedThreads<E: Env> {
    // Close receivers before worker handlers join their threads.
    commands: Broadcaster<StagedCommand<E::Tensor>, StagedResult<E::Tensor>>,
    pub(super) workers: Vec<WorkerHandler>,
}

impl<E: Env + 'static> StagedThreads<E> {
    #[cfg(test)]
    pub(super) fn missing_receiver_id(&self) -> ReceiverId {
        let receiver = self.commands.receiver();
        receiver.id()
    }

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

    pub(super) fn build(builder: &EnvBuilderType<E>) -> Result<(Self, ArrayHandle<E::Tensor>)> {
        let mut pool = Self {
            commands: Broadcaster::new(),
            workers: Vec::new(),
        };
        let (states, slots) = bimodal_array_uninit(builder.num_envs());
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
        pool.broadcast_all(StagedCommand::Initialize)?;
        let states = states.wait_ready().expect("all state slots initialized");
        Ok((pool, states))
    }

    fn broadcast_all(
        &mut self,
        command: StagedCommand<E::Tensor>,
    ) -> Result<Vec<Option<Memory<E::Tensor>>>> {
        let replies = self.commands.broadcast_all(command).map_err(Error::wrap)?;
        Self::outputs(replies)
    }

    fn repeat(&mut self, active: &[usize]) -> Result<Vec<Option<Memory<E::Tensor>>>> {
        // Active indices are ascending and receiver IDs follow environment order,
        // so the barrier's ID-sorted replies match the active indices.
        let ids: Vec<_> = active.iter().map(|&i| self.workers[i].id).collect();
        let replies = self.commands.repeat(&ids).map_err(Error::wrap)?;
        Self::outputs(replies)
    }
}

pub(super) enum StagedWorkers<E: Env> {
    SingleThreaded(Vec<Stepper<E, ElementHandle<E::Tensor>>>),
    MultiThreaded(StagedThreads<E>),
}

impl<E: Env + 'static> StagedWorkers<E> {
    fn set_policy(&mut self, actor: &Policy<E::Tensor>) {
        if let Self::MultiThreaded(pool) = self {
            pool.commands.set(StagedCommand::Step(Arc::clone(actor)));
        }
    }

    fn reset(&mut self) -> Result<()> {
        match self {
            Self::SingleThreaded(workers) => {
                workers.iter_mut().try_for_each(|worker| worker.reset())
            }
            Self::MultiThreaded(pool) => pool.broadcast_all(StagedCommand::Reset).map(|_| ()),
        }
    }

    fn step(
        &mut self,
        actor: &Policy<E::Tensor>,
        active: &[usize],
    ) -> Result<MultiMemory<E::Tensor>> {
        let memories: Vec<Memory<_>> = match self {
            Self::SingleThreaded(workers) => {
                let mut memories = vec![];
                for active in active {
                    memories.push(workers[*active].step(actor.as_ref())?)
                }
                memories
            }
            Self::MultiThreaded(pool) => {
                let memories = pool.repeat(active)?;
                memories
                    .into_iter()
                    .map(|memory| memory.expect("step returns a transition"))
                    .collect()
            }
        };
        let mut batch = MultiMemory::with_capacity(memories.len());
        for memory in memories {
            batch.push_memory(memory);
        }
        Ok(batch)
    }
}

pub(super) struct StagedWorkerPool<E: Env> {
    states: ArrayHandle<E::Tensor>,
    pub(super) workers: StagedWorkers<E>,
    buffers: Vec<TrajectoryBuffer<E::Tensor>>,
    obs_normalizer: Normalizer,
}

impl<E: Env + 'static> StagedWorkerPool<E> {
    pub(super) fn normalizer(&self) -> Normalizer {
        self.obs_normalizer.clone()
    }

    pub(super) fn restore_normalizer(
        &mut self,
        snapshot: crate::normalizer::NormalizerSnapshot,
    ) -> Result<()> {
        self.obs_normalizer.load_snapshot(snapshot)?;
        self.workers.reset()?;
        self.obs_normalizer
            .with_mode(NormalizerMode::ReadOnly)
            .apply_slice_in_place(&mut self.states.lock().expect("workers released states"))?;
        Ok(())
    }

    pub(super) fn with_buffers(&mut self, apply: impl FnOnce(&mut [TrajectoryBuffer<E::Tensor>])) {
        apply(&mut self.buffers);
    }

    pub(super) fn views(&self) -> Vec<TrajectoryView<'_, E::Tensor>> {
        self.buffers
            .iter()
            .map(TrajectoryBuffer::to_trajectory_view)
            .collect()
    }

    pub(super) fn new(
        builder: EnvBuilderType<E>,
        execution: SamplerExecutionMode,
        buffers: Vec<TrajectoryBuffer<E::Tensor>>,
        obs_normalizer: Normalizer,
    ) -> Result<Self> {
        let (workers, states) = match execution {
            SamplerExecutionMode::SingleThreaded => {
                let (states, slots) = bimodal_array_uninit(builder.num_envs());
                let mut workers = vec![];
                for (index, slot) in slots.into_iter().enumerate() {
                    let stepper = Stepper::build(&builder, index)?;
                    workers.push(stepper.into_staged(slot));
                }
                let states = states.wait_ready().expect("all state slots initialized");
                (StagedWorkers::SingleThreaded(workers), states)
            }
            SamplerExecutionMode::MultiThreaded => {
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
        pool.normalize_states(&(0..builder.num_envs()).collect::<Vec<_>>())?;
        Ok(pool)
    }

    fn normalize_states(&mut self, active: &[usize]) -> Result<()> {
        let mut states = self.states.lock().expect("workers released sampler states");
        // Inactive episode-bound workers already hold normalized observations.
        let mut observations: Vec<_> = active.iter().map(|&i| states[i].clone()).collect();
        self.obs_normalizer
            .apply_slice_in_place(&mut observations)?;
        for (&index, observation) in active.iter().zip(observations) {
            states[index] = observation;
        }
        Ok(())
    }

    pub(super) fn collect(&mut self, actor: &Policy<E::Tensor>, mode: RolloutMode) -> Result<()> {
        self.workers.set_policy(actor);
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
            let mut batch = self.workers.step(actor, &active)?;
            self.normalize_states(&active)?;
            // Terminal observations differ from the reset observations in states.
            read_only.apply_slice_in_place(batch.next_states_mut())?;
            for (index, memory) in active.into_iter().zip(batch.into_stored_memories_iter()) {
                completed[index] += mode.advance(&memory);
                self.buffers[index].push(memory);
            }
        }
    }

    pub(super) fn reset(&mut self) -> Result<()> {
        self.workers.reset()?;
        self.normalize_states(&(0..self.buffers.len()).collect::<Vec<_>>())
    }
}
