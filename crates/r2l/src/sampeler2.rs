use burn::{module::Param, tensor::Tensor};
use r2l_agents::on_policy_algorithms::ppo::PPO;
use r2l_core::{
    env::Env,
    models::{Actor, ToSafetensors},
    on_policy::algorithm::{Agent, OnPolicyAlgorithm, OnPolicyAlgorithmHooks, Sampler},
};
use r2l_distributions::{
    DistributionKind, OnPolicyLearner, ValueFunction,
    learning_modules::burn_lm::PolicyValueLearner, networks::burn::mlp::Mlp,
};
use r2l_sampler::RolloutSampler;

use crate::{
    AlgorithmConfig, BackendConfig, LearningHook, OnPolicyConfig, OnPolicyRecipe,
    OnPolicyTrainingHooks, PPOConfig, PPOSettings, SamplerHook, TrainingArtifactsConfig,
    builders::on_policy_hook::OnPolicyHookConfig,
};

pub struct R2lSampler<E: Env + 'static>(RolloutSampler<SamplerHook<E>>);

impl<E: Env + 'static> Sampler for R2lSampler<E> {
    type Tensor = E::Tensor;

    fn collect_rollouts<A: r2l_core::prelude::Actor<Tensor = Self::Tensor> + Clone>(
        &mut self,
        actor: A,
    ) -> Result<(), r2l_core::error::Error> {
        self.0.collect_rollouts(actor)
    }

    fn trajectory_views(
        &mut self,
    ) -> impl AsRef<[r2l_core::buffers::buffer::TrajectoryView<'_, Self::Tensor>]> {
        self.0.trajectory_views()
    }

    fn reset_all_envs(&mut self) -> Result<(), r2l_core::error::Error> {
        self.0.reset_all_envs()
    }
}

// OnPolicyAlgorithm<OnPolicyTrainingHooks<PPO<PolicyValueLearner<DistributionKind<Mlp, Tensor>>, LearningHook<PPOSettings>>, RolloutSampler<SamplerHook<GymEnv>>, GymEnv>>

pub trait R2lAgent: Agent<Actor: ToSafetensors> {
    fn algo_config(&self) -> AlgorithmConfig;

    fn backend_config(&self) -> BackendConfig;
}

type BurnTing = PolicyValueLearner<DistributionKind<Mlp, Param<Tensor<2>>>>;

pub struct BurnPPOAgent(PPO<BurnTing, LearningHook<PPOSettings>>);

impl Agent for BurnPPOAgent {
    type Tensor = <BurnTing as ValueFunction>::Tensor;
    type Actor = <BurnTing as OnPolicyLearner>::Policy;

    fn actor(&self) -> Self::Actor {
        self.0.actor()
    }

    fn learn<B: r2l_core::buffers::TrajectoryBatch<Self::Tensor>>(
        &mut self,
        buffers: &[B],
    ) -> Result<(), r2l_core::error::Error> {
        self.0.learn(buffers)
    }

    fn set_learning_rate(&mut self, learning_rate: f64) {
        self.0.set_learning_rate(learning_rate);
    }
}

impl R2lAgent for BurnPPOAgent {
    // I think we can have more than this
    fn algo_config(&self) -> AlgorithmConfig {
        let total_epochs = self.0.hooks.algorithm.total_epochs;
        let target_kl = self.0.hooks.algorithm.target_kl.as_ref().map(|t| t.target);
        let clip_range_schedule = self.0.hooks.algorithm.clip_range_schedule;
        let ppo_config = PPOConfig {
            total_epochs,
            target_kl,
            clip_range_schedule,
        };
        AlgorithmConfig::PPO(ppo_config)
    }

    fn backend_config(&self) -> BackendConfig {
        BackendConfig::Burn(crate::BurnBackendConfig)
    }
}

// This is ok, but I think the agent has to be specified. I feel like the agent has to be specified
// here!
pub struct R2lTrainingHook<A: R2lAgent, E: Env + 'static>(
    OnPolicyTrainingHooks<A, R2lSampler<E>, E>,
);

impl<A: R2lAgent, E: Env + 'static> OnPolicyAlgorithmHooks for R2lTrainingHook<A, E> {
    type A = A;
    type S = R2lSampler<E>;

    fn init_hook(
        &mut self,
        runtime: &mut r2l_core::on_policy::algorithm::OnPolicyRuntime<Self::A, Self::S>,
    ) -> r2l_core::prelude::HookResult {
        self.0.init_hook(runtime)
    }

    fn post_rollout_hook(
        &mut self,
        runtime: &mut r2l_core::on_policy::algorithm::OnPolicyRuntime<Self::A, Self::S>,
    ) -> r2l_core::prelude::HookResult {
        self.0.post_rollout_hook(runtime)
    }

    fn finish_training_hook(
        &mut self,
        runtime: &mut r2l_core::on_policy::algorithm::OnPolicyRuntime<Self::A, Self::S>,
    ) -> Result<(), r2l_core::error::Error> {
        self.0.finish_training_hook(runtime)
    }

    fn post_training_hook(
        &mut self,
        runtime: &mut r2l_core::on_policy::algorithm::OnPolicyRuntime<Self::A, Self::S>,
    ) -> r2l_core::prelude::HookResult {
        self.0.post_training_hook(runtime)
    }
}

pub struct BurnPPOAlgorithm<E: Env + 'static>(OnPolicyAlgorithm<R2lTrainingHook<BurnPPOAgent, E>>);

impl<E: Env + 'static> BurnPPOAlgorithm<E> {
    pub fn train(&mut self) -> Result<(), r2l_core::error::Error> {
        self.0.train()
    }

    fn to_recipe(&self) -> OnPolicyRecipe {
        let algo_config = self.0.runtime.agent.algo_config();
        let backend_config = self.0.runtime.agent.backend_config();
        let training_limit = self.0.hooks.0.progress.borrow().training_limit();
        let avg_reward_threshold = self.0.hooks.0.evaluator.avg_reward_threshold();
        let training_artifacts = self.0.hooks.0.training_artifacts_config();
        let hook_config = OnPolicyHookConfig {
            training_limit,
            avg_reward_threshold,
            training_artifacts,
        };
        let config = OnPolicyConfig {
            on_policy_params: todo!(),
            seed: None,
            hook_config,
            learner_builder: todo!(),
            learning_hook: todo!(),
            sampler_configuration: todo!(),
        };
        todo!()
    }
}
