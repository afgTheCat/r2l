use r2l_core::{env::EnvDescription, tensor::VecTensor};
use serde::{Deserialize, Serialize};

use super::spec::AlgorithmSpec;
use crate::normalizer::NormalizerSnapshot;

#[derive(Serialize, Deserialize)]
pub struct BestPolicyArtifacts {
    pub safetensor: Vec<u8>,
    pub normalizer_snapshot: Option<NormalizerSnapshot>,
}

#[derive(Serialize, Deserialize)]
pub struct TrainingArtifacts {
    pub spec: AlgorithmSpec,
    pub description: EnvDescription<VecTensor>,
    // TODO: maybe optional!
    pub best_policy: BestPolicyArtifacts,
}

impl TrainingArtifacts {}
