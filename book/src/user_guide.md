# Getting started

For most applications, `r2l` is the main dependency. It provides complete PPO
and A2C builders while the lower-level workspace crates define environments,
samplers, agents, and backend integrations. This getting started guide primarily
uses the `r2l` crate, which itself builds on lower-level crates. Implementing a
custom environment also requires the error type from `r2l-core`. If the current
setup does not satisfy you, the lower level hooks allow for a lot of hackability.

## Shortest setup

The shortest Gymnasium-based PPO setup is:

```toml
r2l = { version = "0.0.3", features = ["gym"] }
```

```rust,no_run
# extern crate r2l;
use r2l::PPOBuilder;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let builder = PPOBuilder::gym("Pendulum-v1", 4)?;
    let mut algorithm = builder.build()?;
    algorithm.train()?;
    Ok(())
}
```

The `gym` feature requires Python 3.11 or newer and the `gymnasium` Python
package. A Gymnasium environment id is passed to `GymEnvBuilder`, which maps
supported Gymnasium spaces to `r2l` space descriptions. Discrete spaces
currently require `start = 0`; non-zero `start` values are not supported. The
builders support other environment types through a different construction, which
will be introduced later on.

## State-dependent exploration

For continuous `Box` actions, PPO and A2C can use generalized state-dependent
exploration (gSDE):

```rust,ignore
use r2l::SdeConfig;

let builder = builder.with_sde(SdeConfig::Enabled { resample_every: None });
```

Each environment samples its own noise matrix at the start of a rollout. The
matrix acts on the policy's last hidden features, so nearby states receive
related action noise. Set `resample_every` to `Some(NonZeroUsize)` to also
refresh it after that many environment steps. Episode resets within a rollout
keep the current matrix. Without gSDE, continuous policies sample independent
Gaussian noise for every action. `SdeConfig::Disabled` is the default.

The implementation uses a learned scale for every feature/action pair and
detaches features in the variance calculation, matching SB3's default gSDE
settings. With gSDE, `with_log_std_init` initializes these weight scales; the
resulting action variance also depends on the hidden features. Candle MLPs and
Burn MLPs/CNNs support it. The benchmark worker honors `use_sde` and
`sde_sample_freq` from its task configuration.

## Saving training artifacts

We rarely want to train algorithms for the sake of it. Once an algorithm is
learned, we are usually curious about

- how the chosen hyperparameters affect learning performance
- how to run inference using the model
- less often, maybe we are curious about the running performance of the
  algorithm

`r2l` allows saving these artifacts using the `with_training_artifacts` builder
method.

```rust,no_run
# extern crate r2l;
use r2l::{PPOBuilder, TrainingArtifactsConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let builder = PPOBuilder::gym("Pendulum-v1", 4)?;
    std::fs::create_dir_all("runs")?;
    let artifacts_config = TrainingArtifactsConfig::new("runs/pendulum")
        .with_serialize_results(true)
        .with_inference_artifacts(true);
    let mut algorithm = builder
        .with_training_timings(true)
        .with_training_artifacts(artifacts_config)
        .build()?;
    algorithm.train()?;
    Ok(())
}
```

Under the hood, `r2l` evaluates the policy with dedicated environments that are
reset and reused between evaluation passes, and remembers the best-performing
policy. Evaluation selects modal actions (the mean for Gaussian policies),
without exploration noise. It runs after every rollout by default. Its frequency and other
settings can be customized with `builder.with_evaluation_settings(settings)`. Once training is done, the
following new files are created in the artifacts folder:

```sh
$ tree runs/pendulum
runs/pendulum
├── spec.yaml
├── env.yaml
├── best_policy/
│   ├── actor.safetensors
│   └── score.yaml
└── results.jsonl
```

Each line in `results.jsonl` contains one `RolloutReport` for a completed
update. It includes rollout progress and rewards, the PPO or A2C minibatch
statistics, and optional evaluation and timing records. To read a line,
use `serde_json::from_str::<r2l::RolloutReport>(line)`.

`rollout.completed_episodes` counts episodes that ended during this rollout.
`rollout.average_reward` averages their full rewards, including steps from earlier
rollouts. When no episode finishes, the average is `None` in Rust and `null` in JSON.

Use `with_result_sender(tx)` on the builder to receive the same results live.
The channel works with or without a run directory. To save results silently,
omit the sender and call `with_log_progress(false)`. To keep checkpoints or
the best policy without writing results, set `with_serialize_results(false)`
on the artifact configuration.

Timing is enabled by default. Call `with_training_timings(false)` on the builder
to skip it. Evaluation runs when a schedule, reward threshold, or best-policy
output requires it. If training reaches its limit before the first scheduled
evaluation, the final update includes an evaluation.

## Running inference

Using the inference artifacts and a new environment, you can create an
`InferenceRunner`.

```rust,no_run
# extern crate r2l;
use r2l::{GymEnv, InferenceRunner};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let env = GymEnv::new("Pendulum-v1", Some("human".to_owned()))?;
    let mut inference = InferenceRunner::load_from_env("runs/pendulum", env)?;
    for _ in 0..4 {
        inference.run_episode()?;
    }
    Ok(())
}
```

Inference rebuilds the policy from the run specification and environment description.
With observation normalization enabled, the best policy also includes its own
`normalizer.yaml` snapshot.

Applications that receive observations outside an [`Env`](https://docs.rs/r2l/latest/r2l/trait.Env.html)
can load an `InferencePolicy` directly and request actions from raw observations.
For a stateful control loop, implement `InferenceEnv` and initialize an
`InferenceRunner` with the first raw observation. Full `Env` implementations
also support resetting and running complete episodes.

# Environments

Environments implement the `Env` trait.

```rust,ignore
{{#include ../../crates/r2l-core/src/env/mod.rs:env}}
```

Algorithm builders receive an `EnvBuilder` rather than a concrete environment so
that each sampler worker can construct its environment in the place where it
runs.

```rust,ignore
{{#include ../../crates/r2l-core/src/env/mod.rs:env_builder}}
```

A closure or function returning `r2l_core::error::Result<E>` automatically
implements `EnvBuilder`.

```rust,ignore
let env_builder = || -> r2l_core::error::Result<MyEnv> { Ok(MyEnv) };
let ppo_builder = PPOBuilder::new(env_builder, 10)?;
let ppo = ppo_builder.build()?;
```

For a more detailed example of how to implement the `Env` and `EnvBuilder`
traits, see the [environment building example](./examples/env_building.md).

# Hyperparameters

Both the PPO and A2C builders expose a great deal of hyperparameters that can be
tuned.

## Backends

The algorithm builders default to Candle. Use `with_candle(r2l::CandleDeviceConfig::Cpu)`
or select `CandleDeviceConfig::Cuda { ordinal: 0 }` or `CandleDeviceConfig::Metal { ordinal: 0 }`
to choose a device. The device is initialized when building the algorithm. Use
`with_burn()` to use the default Burn autodifferentiation backend.

Backend selection changes the concrete builder type, so call it before methods
that are specific to a chosen backend when following compiler suggestions.

## Rollout collection

`with_rollout_steps(n)` collects `n` steps per environment for each rollout.
`with_rollout_episodes(n)` switches to episode-bounded sampling and collects `n`
completed episodes per environment.

The builders default to `SamplerExecutionMode::MultiThreaded`, which runs
workers on dedicated threads. Use `SamplerExecutionMode::SingleThreaded` to step
workers sequentially on the calling thread:

```rust,no_run
# extern crate r2l;
use r2l::{PPOBuilder, SamplerExecutionMode};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let builder = PPOBuilder::gym("Pendulum-v1", 4)?
        .with_execution_mode(SamplerExecutionMode::SingleThreaded);
    Ok(())
}
```

Gymnasium calls still execute under Python's interpreter lock, so threaded
execution should not be assumed to improve Python-environment throughput.

`with_observation_normalizer(NormalizerConfig::Enabled { clip: Some(10.0) })`
switches to staged sampling and normalizes observations before clipping them to
±10. Use `NormalizerConfig::Enabled { clip: None }` to normalize without clipping,
or `NormalizerConfig::Disabled` to use staged sampling without normalization.
Both step-bounded and episode-bounded rollouts can normalize rewards using discounted
returns with `with_reward_normalizer(RewardNormalizerConfig::Enabled { gamma, clip_reward })`.
Use `RewardNormalizerConfig::Disabled` (the default) to leave rewards unnormalized.

## Training schedules

`TrainingLimit::rollouts(n)` stops after `n` rollout collections.
`TrainingLimit::steps(n)` stops after at least `n` sampled environment steps
across all workers.

`LearningRateSchedule::Constant(rate)` keeps the configured rate fixed.
`LearningRateSchedule::Linear(rate)` decays it from `rate` to zero over the
configured training schedule. Each optimizer owns its schedule; the default is
`LearningRateSchedule::Constant(3e-4)`. Schedules are evaluated after collecting
rollouts, before each learning pass. Linear decay reaches zero on the final pass,
including when training consists of a single rollout.

`with_optimizer` replaces the complete optimizer configuration. Use
`OptimizerConfig::Joint(AdamWConfig { .. })` for one optimizer, or
`OptimizerConfig::Split { policy, value }` for independent optimizers:

```rust
# extern crate r2l;
use r2l::{AdamWConfig, GradientClippingConfig, LearningRateSchedule, OptimizerConfig};

let optimizer = OptimizerConfig::Split {
    policy: AdamWConfig {
        learning_rate: LearningRateSchedule::Linear(3e-4),
        gradient_clipping: GradientClippingConfig::Norm(0.5),
        ..Default::default()
    },
    value: AdamWConfig {
        learning_rate: LearningRateSchedule::Constant(1e-3),
        ..Default::default()
    },
};
// Pass this to builder.with_optimizer(optimizer).
```

`with_learning_rate(rate)` selects a constant schedule, and
`with_learning_rate_schedule(schedule)` selects the supplied schedule. These and
the Adam parameter setters update every optimizer in the current configuration.
Later setters take precedence; no separate hook configuration overrides them.

`with_value_loss_coefficient(coefficient)` sets the value-loss multiplier, defaulting
to `1.0`. Use `with_gradient_clipping(GradientClippingConfig::Norm(max_norm))` to enable
clipping, or `GradientClippingConfig::Disabled` to disable it. This setter updates
every optimizer, including both configurations in split mode. Clipping is configured
once at build time and applied during parameter updates. Candle clips the norm across
each optimizer's parameters, combining policy and value gradients in joint mode.
Burn's native norm clipping operates independently on each parameter tensor.

## Training snapshots

Burn PPO and A2C can write periodic checkpoints after learning. Set
`TrainingArtifactsConfig::with_checkpoint_interval(n)` to save every nth rollout.
To continue training, load the run, supply matching environment factories and
attach any output settings or runtime channels before calling `resume`.

```rust,no_run
# extern crate r2l;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use r2l::{EnvBuilderType, GymEnvBuilder, OnPolicyBuilder, TrainingArtifacts,
          TrainingArtifactsConfig, training::builder::BurnPPO};

let run = TrainingArtifacts::load("runs/pendulum")?;
let envs = EnvBuilderType::homogeneous(GymEnvBuilder::new("Pendulum-v1"), 4)?;
let builder = OnPolicyBuilder::<_, BurnPPO>::from_spec(run.spec().clone(), envs)?;
builder.with_training_artifacts(TrainingArtifactsConfig::new(run.path()).with_checkpoint_interval(100))
    .resume(&run, 100)?.train()?;
# Ok(())
# }
```

Each checkpoint stores the learner and optimizer in `model.bpk` and training progress
and normalization statistics in `state.yaml`. A resumed run retains its original
training limit. To initialize a fresh Burn PPO run with the saved policy and
value weights, use `builder.with_initial_weights(run.checkpoint_weights(100)?).build()?`.
The new run starts with fresh optimizer state, normalizers, and progress.

Environments restart, and random-number generator positions and unfinished episode
rewards are not saved. Resuming preserves learned state, but does not reproduce the
exact trajectory of an uninterrupted run.

For the underlying traits and hook points, continue with
[On-policy algorithms](./on_policy_algorithms.md). For exact builder methods,
use the [`r2l` reference](https://docs.rs/r2l/0.0.3/r2l/).
