// ANCHOR: a2c
use std::{
    sync::mpsc::{self, Receiver, Sender},
    thread,
};

use r2l::{
    A2CBuilder, CandleDeviceConfig, GradientClippingConfig, RolloutReport, SamplerExecutionMode,
    TrainingLimit,
};

fn main() -> anyhow::Result<()> {
    let (update_tx, update_rx): (Sender<RolloutReport>, Receiver<RolloutReport>) = mpsc::channel();

    let a2c_builder = A2CBuilder::gym("Pendulum-v1", 10)?
        .with_candle(CandleDeviceConfig::Cpu)
        .with_seed(Some(0))
        .with_entropy_coefficient(0.2)
        .with_gradient_clipping(GradientClippingConfig::Norm(0.5))
        .with_rollout_steps(2048)
        .with_execution_mode(SamplerExecutionMode::SingleThreaded)
        .with_training_limit(TrainingLimit::rollouts(300));
    let mut a2c = a2c_builder.with_result_sender(update_tx).build()?;
    let t = thread::spawn(move || {
        while let Ok(stats) = update_rx.recv() {
            if let Some(reward) = stats.rollout.average_reward {
                println!("avg reward: {reward}");
            }
        }
    });
    a2c.train()?;
    drop(a2c);
    t.join()
        .map_err(|_| anyhow::anyhow!("A2C reporter thread panicked"))?;
    Ok(())
}
// ANCHOR_END: a2c
