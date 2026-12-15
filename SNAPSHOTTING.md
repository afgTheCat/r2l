# Snapshotting design concerns

Discussion notes based on commit `1fb8a03` (`more progress`). These are proposed
directions and open questions, not an implementation specification.

## Main concern

Snapshotting currently requires reconstructing a construction recipe from a running
algorithm. Construction discards some information and spreads other settings across
runtime objects, so reversing it requires extra getters, knowledge of internals,
and placeholder values.

For example, `BurnPPOAlgorithm::to_recipe()` in
[sampeler2.rs](crates/r2l/src/sampeler2.rs) reconstructs settings from the learner,
hooks, and sampler, while supplying `seed: None` and `log_std_init: 0.`. Those
initialization values have no meaningful equivalent in the trained state.

## Separate the responsibilities

These are conceptual boundaries; they do not necessarily require four new types.

| Concern | Examples | Persistence role |
| --- | --- | --- |
| Initialization | Seed, initial log standard deviation, weight initialization | Belongs in experiment recipes or provenance; not required to restore saved parameters |
| Persistent configuration | Network architecture, PPO settings, normalization rules, schedule definitions | Describes how to interpret saved state and continue training |
| Training state | Weights, optimizer moments, current learning rates, normalizer statistics, progress | Captures what training has changed |
| Runtime resources | Workers, devices, channels, environment factories, file handles | Supplied or recreated during restoration |

### Initialization and seeds

- A seed can still be serialized in an experiment recipe or metadata for provenance.
- Reapplying the initial seed does not restore the position of a random stream.
- Checkpoint restoration should not implicitly treat an initialization seed as RNG state.
- If restoration starts fresh random streams, an explicit resume seed is an option
  to consider. Exact continuation would require capturing the relevant RNG states.
- Initial log standard deviation has the same lifecycle distinction: restoration
  needs the learned parameter, while fresh construction needs its initial value.
- Policy-specific settings should belong to the variants that use them; continuous
  policy initialization should not have to be fabricated for other policy kinds.

### Configuration ownership

- Preserve configuration that remains meaningful after construction, such as network
  architecture and optimizer settings, instead of inferring it from runtime structure.
- Keep authoritative settings with the component that owns their behavior.
- Avoid retaining a second, stale copy of settings that can change during training.
  Decide how mutations update persistent configuration or training state.
- Distinguish schedule definitions from their current values and progress. All must
  be restored consistently to continue learning-rate and clipping schedules.

### Encapsulation and composition

- Components should capture their own persistent state; the algorithm should compose
  those snapshots.
- The learner's existing `to_snapshot()` provides a useful starting pattern.
- Saving should not require exposing worker pools or inspecting reporter and
  evaluator internals to reconstruct configuration.
- Capture shared state, such as observation statistics, once and reconnect shared
  ownership during restoration.
- Keep backend-specific tensor and optimizer persistence within the relevant
  component. Serialization alone does not justify flattening the generic algorithm
  structure or refactoring across crate boundaries.

One concrete issue is `RolloutSampler::sampler_execution_mode()` in
[sampler/rollout/mod.rs](crates/r2l/src/sampler/rollout/mod.rs): it infers single-threaded
execution from `Pool::Direct` and multi-threaded execution from `Pool::Staged`.
Both construction paths accept an execution mode, so pool layout and execution mode
are independent choices. Preserving the configured mode avoids this inference.

### Restoration lifecycle

The existing restore path builds a fresh algorithm and then replaces its state.
This couples restoration to initialization, environment resets, and artifact setup.

Consider a dedicated restoration path that constructs components from saved
configuration and state, then attaches runtime resources. This should remove the
need to invent initialization settings just to satisfy a builder.

Restoration must also establish shared progress and normalizer ownership before
training and evaluation hooks use them. Artifact destinations and control channels
need an explicit attachment policy rather than being assumed to remain valid from
the original run.

## Checkpoint contract

The existing [SnapshotAlgo](crates/r2l/src/snapshot.rs) contract is a reasonable
initial scope: save between completed training iterations and resume with fresh
environments.

Under this contract:

- Preserve model and optimizer state, normalizer statistics, training progress,
  and relevant evaluation state.
- Preserve schedule definitions together with progress so schedules continue correctly.
- Do not promise the same future trajectories or updates as an uninterrupted run.
- Environment state, RNG positions, and unfinished episode state are not restored.
- Saving between iterations does not imply that all environment episodes have ended.
  Fresh environments require resetting associated episode accumulators consistently.

Exact continuation is a separate, larger feature requiring environment snapshots,
RNG state, and unfinished episode state, as well as control over execution behavior.

## Suggested next steps

1. Classify existing builder fields by lifecycle: initialization, persistent
   configuration, training state, or runtime resources.
2. Decide where persistent configuration is authoritative and how mutable settings
   remain consistent with snapshots.
3. Replace reverse recipe reconstruction with retained configuration and composed
   component snapshots.
4. Define restoration inputs and ordering, including environment factories, device
   placement, shared state, and artifact handling.
5. Keep the initial implementation scoped to resuming between iterations with fresh
   environments, and document that guarantee clearly.

Open decisions include whether the initial recipe is retained as optional metadata,
whether resuming accepts a separate seed, and which settings can be overridden on
restore without invalidating state or changing schedule semantics.
