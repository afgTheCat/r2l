# r2l2::sampler

Inline and threaded rollout samplers copied into the isolated `r2l2` prototype.

`RolloutSampler` supports two collection strategies: direct workers write
transitions into their output buffers, while staged workers share observation
normalization coordinated between steps. Both use the same `SamplerHook`
interface to control step or episode bounds and transform collected buffers.

Use `RolloutSampler::build_direct` for raw observations or
`RolloutSampler::build_staged` with a normalizer. Evaluation uses a read-only
handle to the training normalizer's statistics.

Generate local API documentation with
`cargo doc --manifest-path crates/r2l2/Cargo.toml --no-deps`.
