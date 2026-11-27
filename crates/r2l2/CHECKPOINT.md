# Burn checkpoints for on-policy training

The first milestone is to load a trainable Burn PPO or A2C learner from a run
directory and a selected checkpoint. The run already supplies the algorithm
specification and environment description. Burn already supplies the model and
optimizer round trip. Once those pieces work together, resuming training adds
progress and normalizer state.

## Proposed run layout

```text
run/
  spec.yaml
  env.yaml
  best_policy/                 # optional, updated on an improved evaluation
  checkpoints/
    rollout-000042/
      learner.bpk
      state.yaml
```

Each checkpoint belongs to the run that supplies its immutable `spec.yaml` and
`env.yaml`. `learner.bpk` captures the **current** policy, value network,
optimizer records, and learning rates. The actor under `best_policy/` may come
from an earlier rollout. Checkpoint creation should work even when evaluation
and best-policy writing are disabled.

## First milestone: restore the learner

At a completed learning iteration, save the live Burn learner with
`learner.to_snapshot().to_file(checkpoint_dir.join("learner.bpk"))?`. The file
supports both joint and split optimizers. On load, use the existing API:

```rust
let run = TrainingArtifacts::load(run_dir)?;
let learner = run.spec().try_burn_learner(run.description())?;
let snapshot = PolicyValueLearnerSnapshot::from_file(checkpoint_dir.join("learner.bpk"))?;
let learner = learner.load_snapshot(snapshot)?;
```

The spec reconstructs the model architecture and optimizer configuration.
Loading the snapshot installs their learned values and restores the saved
learning rates. The optimizer layout must match. In the Burn build path, pass
this restored learner to the existing PPO or A2C constructor. Preserve the
current order in which the learner is constructed and seeded before sampler
workers start. A useful end-to-end check is to save after an optimizer update,
restore, and compare the next update on the same fixed batch.

The snapshot and file APIs live in
[the Burn learning module](../r2l-distributions/src/learning_modules/burn_lm.rs).
The reconstruction entry point lives in
[the training spec](src/training/spec.rs).

## State for continuing training

Add `state.yaml` when implementing resume. Capture it at the same iteration
boundary as the learner.

- Save completed rollouts, sampled steps, evaluation count, and the training
  environment count. The saved spec supplies the training limit and schedule
  definitions. Restore the counters before the hooks first check progress or
  update a schedule.
- Save a `NormalizerSnapshot` for the current observation normalizer when
  enabled. Restore one shared instance before processing the first fresh
  observation. The sampler gets update access and the evaluator gets a read-only
  handle.
- Save the reward normalizer’s running return statistics when enabled. Start
  fresh environments with cleared per-environment discounted returns.
  Environment factories come from the caller. This gives continuation at a
  rollout boundary with fresh episodes and RNG streams.

## Resume and fork

**Resume** uses the saved spec, learner, and training state. Validate the
supplied environment spaces and count, attach fresh runtime resources, and
continue toward the original limit. A checkpoint already at that limit has no
remaining learning iterations. When continuing the same run, reopen its artifact
writer so CSVs append and the recorded best score still governs policy
replacement.

**Fork** starts a new run from a selected checkpoint. Supply a new training
limit and resources, keep compatible learner construction settings, carry over
the observation statistics used by the policy, and start progress at zero. The
initial Burn loading path restores the optimizer and its current rates along
with the weights. If a fork should start with a fresh optimizer or an overridden
learning rate, make that an explicit choice. A fork gets its own output
directory and best-policy history.

## Placement

- `training/checkpoint.rs` owns loading a selected checkpoint and reconstructing
  its training state. The caller supplies environment factories, command
  channels, reporters, and output settings at construction time.
- `ArtifactsWriter` owns checkpoint paths and writes. Put the optional
  checkpoint cadence alongside the other writer settings. Keep Burn-specific
  snapshot operations at the point where the concrete learner is available.
- Trigger the write from the post-training hook after learning and any due
  evaluation have completed, before the next rollout. The hook chooses when to
  save. The writer persists the learner and state from that iteration. Publish a
  checkpoint only once both files have been written successfully.
