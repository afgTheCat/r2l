# Sampler

The sampler is internal to r2l2; builders configure rollout bounds, execution mode,
and normalization.

- `mod.rs`: sampler API, pool dispatch, shared stepper and worker lifetime handling.
- `local_worker_pool.rs`: complete rollouts collected inline or on worker threads.
- `staged_worker_pool.rs`: per-step collection with batch observation normalization.

Policies are retained in command_barrier during collection. Staged rounds select
active receivers; initialization and reset target all registered receivers.
Environment and policy errors are returned to the caller. A worker panic makes
the sampler unusable; discard it rather than attempting recovery.

Checkpoint restoration updates the shared normalizer in place, resets environments,
and normalizes their initial observations without updating restored statistics.
