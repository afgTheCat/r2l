## On-policy algorithms

`r2l` separates an on-policy training run into three components:

- an `Agent` owns the trainable policy and learns from trajectory batches;
- a `Sampler` collects trajectories with a snapshot of the current actor;
- `OnPolicyAlgorithmHooks` controls initialization, stopping, evaluation, and
  shutdown.

`OnPolicyAlgorithm<A, S, H>` holds an agent and sampler in a runtime, alongside
a hook implementation satisfying `OnPolicyAlgorithmHooks<A, S>`. Construct it
with `OnPolicyAlgorithm::new(agent, sampler, hooks)`; `into_parts()` returns
those components when execution is complete. Its training
loop repeatedly collects rollouts, invokes the post-rollout hook, updates the
agent, and invokes the post-training hook. A hook can stop the loop by returning
`HookResult::Break`. The runtime converts actor and trajectory tensors through
the common `R2lTensor` representation when the agent and sampler use different
tensor types.

![On-policy algorithm overview](./images/on_policy_algo.png)

The public traits and their method contracts are documented in the
[`r2l-core` API](https://docs.rs/r2l-core/0.0.3/r2l_core/on_policy/algorithm/).

## Samplers

`r2l::sampler` provides `RolloutSampler` with two collection strategies:

- direct collection lets workers write transitions directly to output buffers;
- staged collection receives transitions from workers and updates or applies
  clipped observation normalization before committing trajectories.

Both strategies support `SamplerExecutionMode::SingleThreaded`, which steps
environments on the current thread, and
`SamplerExecutionMode::MultiThreaded`, which assigns each environment to a
worker thread. Gymnasium environments still execute Python code under Python's
interpreter lock, so threaded sampling should not be assumed to improve
Gymnasium throughput.

Rollout collection uses one `SamplerHook` interface for both strategies. The high-level algorithm builders expose
the standard policies through `with_rollout_steps` and
`with_rollout_episodes`.

![Sampler overview](./images/sampler.png)

## Agents

`r2l-agents` contains the lower-level PPO, A2C, and VPG learning logic.
`r2l` composes those agents with Candle or Burn learning modules and
provides defaults for loss configuration, reporting, evaluation, and learning
schedules.

Applications construct complete runs with `PPOBuilder` or `A2CBuilder`.
Backend and rollout-bound choices change the concrete builder type while preserving
the shared configuration. Observation normalization selects the collection strategy
within the same sampler type. Applications that need custom
agents, samplers, or hook compositions can use the traits in `r2l-core`,
the agents in `r2l-agents`, and the collectors in `r2l::sampler` directly.

## PPO hooks

The PPO agent exposes hooks at three points:

1. after advantages and return targets are computed;
2. after each PPO epoch, where the hook decides whether another epoch runs;
3. after a minibatch loss is computed and before the optimizer update.

The default `r2l` hook uses these points for advantage normalization,
entropy and value-loss coefficients, target-KL stopping, progress reporting,
and statistics.

## A2C hooks

The A2C agent exposes hooks before minibatching, before each optimizer update,
and after all minibatches have been processed. The default hook provides
advantage normalization, entropy and value-loss coefficients, reporting, and
statistics.
