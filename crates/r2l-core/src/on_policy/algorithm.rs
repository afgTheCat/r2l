use crate::{
    HookResult, break_on_hook_result,
    buffers::{TrajectoryBatch, buffer::TrajectoryView},
    error::Error,
    models::Actor,
    return_on_hook_result,
    tensor::R2lTensor,
    utils::{actor_wrapper::ActorWrapper, buffer_wrapper::TrajectoryViewsWrapper},
};

/// Trainable on-policy component that owns an actor and learns from rollouts.
pub trait Agent {
    /// Tensor type shared with the sampler and rollout buffers.
    type Tensor: R2lTensor;

    /// Actor type used by samplers to collect new rollouts.
    type Actor: Actor<Tensor = Self::Tensor> + Clone;

    /// Returns an actor for rollout collection.
    ///
    /// Backends may share live parameter storage. Finish collecting rollouts
    /// before updating the learner, as the built-in training loop does.
    fn actor(&self) -> Self::Actor;

    /// Learns from a batch of trajectory containers.
    ///
    /// # Errors
    ///
    /// Returns an error if the agent update fails.
    fn learn<B: TrajectoryBatch<Self::Tensor>>(&mut self, buffers: &[B]) -> Result<(), Error>;

    /// Sets the learning rate used by future updates.
    fn set_learning_rate(&mut self, learning_rate: f64);
}

/// Rollout collector used by an on-policy training loop.
pub trait Sampler {
    /// Tensor type stored in collected trajectories.
    type Tensor: R2lTensor;

    /// Resets all environments managed by the sampler.
    ///
    /// # Errors
    ///
    /// Returns an error if an environment cannot be reset.
    fn reset_all_envs(&mut self) -> Result<(), Error> {
        Ok(())
    }

    /// Collects rollout data using the provided actor.
    ///
    /// # Errors
    ///
    /// Returns an error if an environment operation fails during collection.
    fn collect_rollouts<A: Actor<Tensor = Self::Tensor> + Clone>(
        &mut self,
        actor: A,
    ) -> Result<(), Error>;

    /// Creates a view for the agents.
    fn trajectory_views(&mut self) -> impl AsRef<[TrajectoryView<'_, Self::Tensor>]>;
}

/// Coupled runtime unit that binds an agent and sampler together.
pub struct OnPolicyRuntime<A: Agent, S: Sampler> {
    /// Trainable agent.
    pub agent: A,
    /// Rollout collector.
    pub sampler: S,
}

impl<A: Agent, S: Sampler> OnPolicyRuntime<A, S> {
    pub fn new(agent: A, sampler: S) -> Self {
        Self { agent, sampler }
    }

    /// Collects a fresh set of rollouts using the sampler-facing actor.
    ///
    /// # Errors
    ///
    /// Returns an error if the sampler cannot collect the rollouts.
    pub fn collect(&mut self) -> Result<(), Error> {
        let actor = self.agent.actor();
        let actor = ActorWrapper::new(actor);
        self.sampler.collect_rollouts(actor)
    }

    /// Returns the last collected trajectory containers from the sampler.
    pub fn trajectory_containers(&mut self) -> impl AsRef<[TrajectoryView<'_, S::Tensor>]> {
        self.sampler.trajectory_views()
    }

    /// Adapts the sampler buffers and runs an agent update.
    ///
    /// # Errors
    ///
    /// Returns an error if the agent cannot learn from the collected trajectories.
    pub fn learn(&mut self) -> Result<(), Error> {
        let views = self.sampler.trajectory_views();
        let buffers = views
            .as_ref()
            .iter()
            .map(TrajectoryViewsWrapper::from_view)
            .collect::<Result<Vec<_>, _>>()?;
        self.agent.learn(&buffers)
    }

    /// Returns the agent-facing actor for the current parameters.
    pub fn actor(&self) -> A::Actor {
        self.agent.actor()
    }
}

/// Lifecycle hooks that control an [`OnPolicyAlgorithm`] training loop.
pub trait OnPolicyAlgorithmHooks<A: Agent, S: Sampler> {
    /// Called once before rollout/training starts.
    fn init_hook(&mut self, runtime: &mut OnPolicyRuntime<A, S>) -> HookResult;

    /// Called after rollouts are collected and before agent learning.
    fn post_rollout_hook(&mut self, runtime: &mut OnPolicyRuntime<A, S>) -> HookResult;

    /// Called after the agent has learned from the latest rollouts.
    fn post_training_hook(&mut self, runtime: &mut OnPolicyRuntime<A, S>) -> HookResult;

    /// Called once when the loop exits.
    ///
    /// # Errors
    ///
    /// Returns an error if end-of-training finalization fails.
    fn finish_training_hook(&mut self, runtime: &mut OnPolicyRuntime<A, S>) -> Result<(), Error>;
}

/// Generic on-policy training loop combining a runtime with lifecycle hooks.
pub struct OnPolicyAlgorithm<A: Agent, S: Sampler, H: OnPolicyAlgorithmHooks<A, S>> {
    /// Coupled training runtime.
    pub runtime: OnPolicyRuntime<A, S>,
    /// Lifecycle hooks.
    pub hooks: H,
}

impl<A: Agent, S: Sampler, H: OnPolicyAlgorithmHooks<A, S>> OnPolicyAlgorithm<A, S, H> {
    fn training_loop(&mut self) -> Result<(), Error> {
        return_on_hook_result!(self.hooks.init_hook(&mut self.runtime));
        loop {
            self.runtime.collect()?;
            break_on_hook_result!(self.hooks.post_rollout_hook(&mut self.runtime));

            self.runtime.learn()?;
            break_on_hook_result!(self.hooks.post_training_hook(&mut self.runtime));
        }
        Ok(())
    }
}

impl<A: Agent, S: Sampler, H: OnPolicyAlgorithmHooks<A, S>> OnPolicyAlgorithm<A, S, H> {
    /// Creates an on-policy algorithm from an agent, sampler, and lifecycle hooks.
    ///
    /// # Arguments
    ///
    /// * `agent` - Trainable agent updated after each rollout.
    /// * `sampler` - Collector that supplies trajectories to the agent.
    /// * `hooks` - Lifecycle callbacks that control training and finalization.
    pub fn new(agent: A, sampler: S, hooks: H) -> Self {
        Self {
            runtime: OnPolicyRuntime::new(agent, sampler),
            hooks,
        }
    }

    /// Consumes the algorithm, returning its agent, sampler, and lifecycle hooks.
    #[must_use]
    pub fn into_parts(self) -> (A, S, H) {
        (self.runtime.agent, self.runtime.sampler, self.hooks)
    }

    /// Runs training until a hook requests termination.
    ///
    /// # Errors
    ///
    /// Returns an error if learning fails or a hook reports a deferred failure
    /// during end-of-training finalization.
    pub fn train(&mut self) -> Result<(), Error> {
        let training_result = self.training_loop();
        let finalization_result = self.hooks.finish_training_hook(&mut self.runtime);
        training_result.and(finalization_result)
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, rc::Rc};

    use super::*;
    use crate::tensor::VecTensor;

    type Events = Rc<RefCell<Vec<&'static str>>>;

    #[derive(Clone)]
    struct TestActor;

    impl Actor for TestActor {
        type Tensor = VecTensor;

        fn action(&self, observation: VecTensor) -> Result<VecTensor, Error> {
            Ok(observation)
        }

        fn mode_action(&self, observation: VecTensor) -> Result<VecTensor, Error> {
            Ok(observation)
        }
    }

    struct TestAgent {
        events: Events,
        fail: bool,
    }

    impl Agent for TestAgent {
        type Tensor = VecTensor;
        type Actor = TestActor;

        fn actor(&self) -> TestActor {
            TestActor
        }

        fn learn<B: TrajectoryBatch<VecTensor>>(&mut self, _buffers: &[B]) -> Result<(), Error> {
            self.events.borrow_mut().push("learn");
            if self.fail {
                Err(Error::invalid_state("learn", "test failure"))
            } else {
                Ok(())
            }
        }

        fn set_learning_rate(&mut self, _learning_rate: f64) {}
    }

    struct TestSampler(Events);

    impl Sampler for TestSampler {
        type Tensor = VecTensor;

        fn collect_rollouts<A: Actor<Tensor = VecTensor> + Clone>(
            &mut self,
            _actor: A,
        ) -> Result<(), Error> {
            self.0.borrow_mut().push("collect");
            Ok(())
        }

        fn trajectory_views(&mut self) -> impl AsRef<[TrajectoryView<'_, VecTensor>]> {
            Vec::new()
        }
    }

    struct TestHooks {
        events: Events,
        stop_at: &'static str,
    }

    impl TestHooks {
        fn record(&self, phase: &'static str) -> HookResult {
            self.events.borrow_mut().push(phase);
            if phase == self.stop_at {
                HookResult::Break
            } else {
                HookResult::Continue
            }
        }
    }

    // The hook type does not need to carry the agent or sampler types itself.
    impl<A: Agent, S: Sampler> OnPolicyAlgorithmHooks<A, S> for TestHooks {
        fn init_hook(&mut self, _runtime: &mut OnPolicyRuntime<A, S>) -> HookResult {
            self.record("init")
        }

        fn post_rollout_hook(&mut self, _runtime: &mut OnPolicyRuntime<A, S>) -> HookResult {
            self.record("post_rollout")
        }

        fn post_training_hook(&mut self, _runtime: &mut OnPolicyRuntime<A, S>) -> HookResult {
            self.record("post_training")
        }

        fn finish_training_hook(
            &mut self,
            _runtime: &mut OnPolicyRuntime<A, S>,
        ) -> Result<(), Error> {
            self.events.borrow_mut().push("finish");
            Ok(())
        }
    }

    #[test]
    fn preserves_lifecycle_and_returns_original_components() {
        let cases: &[(&str, bool, &[&str])] = &[
            ("init", false, &["init", "finish"]),
            (
                "post_rollout",
                false,
                &["init", "collect", "post_rollout", "finish"],
            ),
            (
                "post_training",
                false,
                &[
                    "init",
                    "collect",
                    "post_rollout",
                    "learn",
                    "post_training",
                    "finish",
                ],
            ),
            (
                "post_training",
                true,
                &["init", "collect", "post_rollout", "learn", "finish"],
            ),
        ];
        for &(stop_at, fail, expected) in cases {
            let events = Events::default();
            let agent = TestAgent {
                events: events.clone(),
                fail,
            };
            let sampler = TestSampler(events.clone());
            let hooks = TestHooks {
                events: events.clone(),
                stop_at,
            };
            let mut algorithm = OnPolicyAlgorithm::new(agent, sampler, hooks);

            assert_eq!(algorithm.train().is_err(), fail);
            assert_eq!(events.borrow().as_slice(), expected);

            let (agent, sampler, hooks) = algorithm.into_parts();
            assert!(Rc::ptr_eq(&events, &agent.events));
            assert!(Rc::ptr_eq(&events, &sampler.0));
            assert!(Rc::ptr_eq(&events, &hooks.events));
            assert_eq!(agent.fail, fail);
            assert_eq!(hooks.stop_at, stop_at);
        }
    }
}
