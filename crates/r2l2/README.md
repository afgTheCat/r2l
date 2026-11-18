# r2l2: training assembly prototype

This is an isolated experiment, not a replacement for `r2l`. It has its own
workspace and lockfile, is not a member of the parent workspace, and has **no
`r2l` dependency**. Supporting implementation was copied from `r2l` so the
experiment can evolve without editing existing crates. It depends on the current
local `r2l-core`, `r2l-agents`, `r2l-distributions`, and optionally `r2l-gym`.

## Start here

- [src/training.rs](src/training.rs): the connected `Training<A, E>` assembly and
  conversions to/from the r2l2 algorithm.
- [src/builders/mod.rs](src/builders/mod.rs): builders now return the assembly and
  retain construction information instead of reconstructing it from live objects.
- [src/hooks/on_policy/mod.rs](src/hooks/on_policy/mod.rs): lifecycle hooks depend
  only on the environment, and implement `OnPolicyAlgorithmHooks<A, S>` for
  compatible agents and samplers.
- [src/snapshot.rs](src/snapshot.rs): `Checkpoint` captures/restores a Burn PPO
  assembly, saving observation statistics once.
- [src/training/tests.rs](src/training/tests.rs): real training, checkpoint restore,
  continued training, and checks of shared normalizer/progress identity.
- [examples/checkpoint_roundtrip.rs](examples/checkpoint_roundtrip.rs): a runnable
  two-rollout demonstration with a checkpoint between iterations. No Gym or Python.

## Shapes of the API

```text
PPOBuilder<E, B> / A2CBuilder<E, B>
                 │ build()
                 ▼
Training<A, E>
  agent: A
  sampler: OnPolicySampler<E>
  hooks: OnPolicyTrainingHooks<E>
                 │ into_algorithm()
                 ▼
OnPolicyAlgorithm<A, OnPolicySampler<E>, OnPolicyTrainingHooks<E>>
                 │ training loop; then Training::from_algorithm(...)
                 ▼
Training<A, E>
```

`TrainingAlgorithm<A, E>` names the fully assembled execution type. PPO/A2C and backend
selection remain encoded within `A`; this prototype does not erase the backend or
environment type. Execution, hook order, actor adaptation, and learning remain
unchanged.

The assembly has private fields and read-only accessors. Construction connects
observation statistics once, providing update access to the training sampler and
read-only access to evaluation. Learning, lifecycle hooks, and evaluation similarly
share one progress object. Converting into or back from the r2l2 algorithm moves
components without cloning or rebuilding them.

The retained construction metadata travels in the lifecycle hooks so it survives
consumption into the three execution components. This is a deliberate prototype tradeoff:
it avoids a separate context token or a change to core. The metadata is immutable
through the assembly API. The execution loop exposes mutable components; callers that edit
settings or replace components there must not assume the retained recipe still
matches. Supporting arbitrary edits and validating rewiring is future work.

## Checkpoint flow

```text
Training<PPOBurn, E>::save_checkpoint(new_directory)
  builder.yaml  version, algorithm/backend, construction settings, env description/count
  learner.bpk   model, optimizer records, current learning rates
  state.yaml    shared observation statistics, reward statistics, progress, best reward

Checkpoint::restore(env_factories)
  validate saved configuration and environment compatibility
  build one connected assembly
  restore learner/state and update shared normalizer statistics in place
  reset fresh environments using restored statistics without updating them
  return Training<PPOBurn, E>
```

There is no separate `save_builder` prerequisite. The initial seed is removed from
the retained recipe so restoration does not replay it. Evaluation's handle is
reconnected during construction; it is not independently deserialized. The state
file is written last as the completion marker. An existing checkpoint directory is
rejected; a failed write can leave an incomplete directory that must be inspected
or removed before retrying.

The existing configuration structures are intentionally reused for the prototype.
Other initialization fields (such as initial log standard deviation) still live in
the recipe, and restoration still constructs fresh networks before loading their
records. This demonstrates ownership and persistence wiring, not the final split
between initialization options, persistent configuration, and runtime resources.

## Scope and assumptions

- Fresh PPO/A2C construction supports the copied Candle/Burn builders. Tests exercise
  Burn PPO and Candle A2C. Checkpoint persistence currently supports **Burn PPO only**.
- Save between **completed iterations**, after learning and the post-training hook.
  Pausing immediately after collection is not sufficient: counters may already have
  advanced while the learner has not consumed that rollout.
- Training and evaluation run sequentially. Evaluation reads the training statistics
  without updating them. Concurrent evaluation would need frozen policy/statistics.
- Restores start fresh environments and discard unfinished episodes. Environment
  internals, RNG positions, pending control commands, and timing totals are not saved.
  Continuation is not promised to be bit-for-bit identical to an uninterrupted run.
- Schedules retain their definitions and progress. A checkpoint at the training limit
  has no remaining work; this prototype does not expose a resume-limit override.
- Existing artifact behavior is copied: restoration uses the saved output directory,
  and best-policy files are copied when configured. Relocating artifacts is future work.
- Sharing is restored by construction, not by recursively deriving serialization on
  the object graph. Standalone `Normalizer` derives do not preserve shared identity.
- Sampler implementation, learning hooks, policies, and backend types are largely
  duplicated unchanged. Old unfinished recipe-reconstruction modules are omitted.

## Run and check

From the repository root (the shared target directory reuses compiled dependencies):

```sh
cargo check --manifest-path crates/r2l2/Cargo.toml --target-dir target --all-targets
cargo test --manifest-path crates/r2l2/Cargo.toml --target-dir target
cargo run --manifest-path crates/r2l2/Cargo.toml --target-dir target --example checkpoint_roundtrip
cargo fmt --manifest-path crates/r2l2/Cargo.toml --check
```

The example writes a checkpoint under the system temporary directory and prints
its location. An optional first argument supplies a new checkpoint directory whose
parent already exists. None of these commands requires adding `r2l2` to the parent
workspace or changing another crate.

The built-in sampler now uses retained commands and explicit worker selection.
Its local and staged pools live in three files under `src/sampler`. Sampler hooks
have been removed; rollout bounds and reward normalization belong to the sampler.
Training uses the core execution interfaces directly. Core actors are Send + Sync,
so collection can share an actor across workers without a compatibility adapter.
