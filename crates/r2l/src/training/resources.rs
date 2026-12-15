use std::sync::mpsc::Sender;

use crate::{OnPolicyControlEndpoint, TrainingArtifactsConfig, TrainingResult};

pub(super) struct Resources {
    pub artifacts_settings: Option<TrainingArtifactsConfig>,
    pub log_progress: bool,
    pub collect_timings: bool,
    pub result_sender: Option<Sender<TrainingResult>>,
    pub on_policy_control_endpoint: Option<OnPolicyControlEndpoint>,
}

impl Default for Resources {
    fn default() -> Self {
        Self {
            artifacts_settings: None,
            log_progress: true,
            collect_timings: true,
            result_sender: None,
            on_policy_control_endpoint: None,
        }
    }
}
