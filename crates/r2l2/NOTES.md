# NOTES

When stepping the env during rollout, we clone the state. That is expensive. We
should have a better abstraction there

```rust
let command = command_listener.lock();
match command {
  Command::Collect(policy)=> {...},
  ...
}

sender.set_command(Commmand::Collect(policy));
// sends the command
sender.send();
// internally it would not clone things, just notify the listener
sender.send();

sender.set_command(Command::ClearBuffers);
sender.send();
```

# Artifacts handling

```rust
// training artifacts does not actually mean that anything will be written, but a path should be added
let training_artifacts = TrainingAritfacts::new(path)
  .record_timings()
  .run_evaluations(); // records the timings
```
