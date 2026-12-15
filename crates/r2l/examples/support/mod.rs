use r2l_core::{
    env::{Env, EnvDescription, Snapshot, Space},
    error::Result,
    tensor::VecTensor,
};

#[derive(Default)]
pub(super) struct CounterEnv {
    step: usize,
}

impl Env for CounterEnv {
    type Tensor = VecTensor;

    fn reset(&mut self, _seed: u64) -> Result<VecTensor> {
        self.step = 0;
        Ok(VecTensor::from_vec(vec![0.0]))
    }

    fn step(&mut self, _action: VecTensor) -> Result<Snapshot<VecTensor>> {
        self.step += 1;
        Ok(Snapshot {
            state: VecTensor::from_vec(vec![self.step as f32]),
            reward: 1.0,
            terminated: self.step == 3,
            truncated: false,
        })
    }

    fn env_description(&self) -> EnvDescription<VecTensor> {
        EnvDescription::new(
            Space::Box {
                min: None,
                max: None,
                shape: [1].into(),
            },
            Space::Discrete(2),
        )
    }
}

pub(super) fn environment() -> Result<CounterEnv> {
    Ok(CounterEnv::default())
}
