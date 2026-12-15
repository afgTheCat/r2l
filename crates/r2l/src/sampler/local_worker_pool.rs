use super::*;

enum LocalCommand<T: R2lTensor> {
    Initialize,
    Collect(Policy<T>, RolloutMode),
    Reset,
}

struct LocalCollector<E: Env> {
    stepper: Stepper<E, OwnedState<E::Tensor>>,
    buffer: ElementHandle<TrajectoryBuffer<E::Tensor>>,
}

impl<E: Env> LocalCollector<E> {
    fn reset(&mut self) -> Result<()> {
        self.stepper.reset()
    }

    fn collect(&mut self, actor: &dyn Actor<Tensor = E::Tensor>, mode: RolloutMode) -> Result<()> {
        let mut buffer = self.buffer.lock().expect("coordinator released buffers");
        let mut completed = 0;
        while completed < mode.limit() {
            let memory = self.stepper.step(actor)?;
            completed += mode.advance(&memory);
            buffer.push(memory);
        }
        Ok(())
    }
}

struct LocalWorker<E: Env> {
    worker: LocalCollector<E>,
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
        assert!(
            matches!(&*command, LocalCommand::Initialize),
            "expected initialization command"
        );
        match Stepper::build(builder, index) {
            Ok(stepper) => {
                command.complete(Ok(()));
                Some(Self {
                    worker: LocalCollector { stepper, buffer },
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
            let result = match &*command {
                LocalCommand::Initialize => unreachable!("worker is already initialized"),
                LocalCommand::Collect(policy, mode) => self.worker.collect(policy.as_ref(), *mode),
                LocalCommand::Reset => self.worker.reset(),
            };
            command.complete(result);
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
        let replies = self.commands.broadcast_all(command).map_err(Error::wrap)?;
        replies
            .into_iter()
            .try_for_each(|reply| reply.result.map_err(Error::wrap)?)
    }
}

enum LocalWorkers<E: Env> {
    SingleThreaded(Vec<LocalCollector<E>>),
    MultiThreaded(LocalThreads<E>),
}

impl<E: Env + 'static> LocalWorkers<E> {
    fn collect(&mut self, actor: &Policy<E::Tensor>, mode: RolloutMode) -> Result<()> {
        match self {
            Self::SingleThreaded(workers) => workers
                .iter_mut()
                .try_for_each(|worker| worker.collect(actor.as_ref(), mode)),
            Self::MultiThreaded(pool) => {
                pool.broadcast(LocalCommand::Collect(Arc::clone(actor), mode))
            }
        }
    }

    fn reset(&mut self) -> Result<()> {
        match self {
            Self::SingleThreaded(workers) => workers.iter_mut().try_for_each(LocalCollector::reset),
            Self::MultiThreaded(pool) => pool.broadcast(LocalCommand::Reset),
        }
    }
}

pub(super) struct LocalWorkerPool<E: Env> {
    workers: LocalWorkers<E>,
    buffers: ArrayHandle<TrajectoryBuffer<E::Tensor>>,
}

impl<E: Env + 'static> LocalWorkerPool<E> {
    pub(super) fn new(
        builder: EnvBuilderType<E>,
        execution: SamplerExecutionMode,
        buffers: Vec<TrajectoryBuffer<E::Tensor>>,
    ) -> Result<Self> {
        let (buffers, handles) = bimodal_array(buffers);
        let workers = match execution {
            SamplerExecutionMode::SingleThreaded => {
                let mut workers = vec![];
                for (i, buffer) in handles.into_iter().enumerate() {
                    let stepper = Stepper::build(&builder, i)?;
                    workers.push(LocalCollector { stepper, buffer });
                }
                LocalWorkers::SingleThreaded(workers)
            }
            SamplerExecutionMode::MultiThreaded => {
                LocalWorkers::MultiThreaded(LocalThreads::build(&builder, handles)?)
            }
        };
        Ok(Self { workers, buffers })
    }
    pub(super) fn reset(&mut self) -> Result<()> {
        self.workers.reset()
    }
    pub(super) fn collect(&mut self, actor: &Policy<E::Tensor>, mode: RolloutMode) -> Result<()> {
        self.workers.collect(actor, mode)
    }
    pub(super) fn with_buffers(&mut self, apply: impl FnOnce(&mut [TrajectoryBuffer<E::Tensor>])) {
        apply(&mut self.buffers.lock().expect("workers released buffers"));
    }
    pub(super) fn views(&mut self) -> ArrayMap<'_, TrajectoryView<'_, E::Tensor>> {
        self.buffers
            .lock_map(|buffer| buffer.to_trajectory_view())
            .expect("idle sampler buffers")
    }
}
