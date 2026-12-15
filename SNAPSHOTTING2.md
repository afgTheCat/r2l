# Snapshotting and other things, my own words

Problem number one: type complexity.

This is the type of a standard ppo built by the builder:

```rust
OnPolicyAlgorithm<OnPolicyTrainingHooks<PPO<PolicyValueLearner<DistributionKind<Mlp, Tensor>>, LearningHook<PPOSettings>>, RolloutSampler<SamplerHook<GymEnv>>, GymEnv>>
```

Of these, the following are probably needed to appear.

- OnPolicyAlgorithm
- PPO/A2C

Everything else is probably noise.
