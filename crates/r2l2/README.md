# r2l2

This standalone Rust crate builds PPO and A2C training runs for Candle and Burn. Start with `PPOBuilder` or `A2CBuilder` at the crate root. Calling `build()` returns a `Training<E, A>` with its original specification available through `spec()`. Call `train()` to run it.

## Layout

- The [training builder](src/training/builder.rs) selects the algorithm and backend and connects the learner, sampler, and hooks.
- The [algorithm spec](src/training/spec.rs) holds serializable learning settings, including the policy architecture. [Resources](src/training/resources.rs) holds output settings, reporting channels, and the control endpoint used by the builder.
- The [artifacts module](src/artifacts.rs) creates and loads run directories. Passing `ArtifactSettings::new(path)` to `with_artifact_settings` writes `spec.yaml` and `env.yaml`. Optional outputs include evaluation and timing CSVs and the best evaluated policy.
- The [inference runner](src/inference.rs) loads the saved best policy and its observation statistics from the run directory.

## Run from this crate

```sh
cargo check --all-targets
cargo run --example train_and_infer
```

The example trains with a small local environment, reloads the best policy, and runs one inference episode.
