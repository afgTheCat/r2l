# NOTE: this file is AI generated and has not been thoroughly reviewed.
# It is only used as a sanity check for explaining differences between sb3 and r2l
#

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "assets" / "ppo.yaml"
LOG_DIR = ROOT_DIR / "logs" / "sb3"


class SpecLoader(yaml.SafeLoader):
    pass


def tagged_value(loader, tag, node):
    if isinstance(node, yaml.MappingNode):
        return {tag: loader.construct_mapping(node, deep=True)}
    return {tag: loader.construct_scalar(node)}


SpecLoader.add_multi_constructor("!", tagged_value)


def schedule(value: dict) -> float | Callable[[float], float]:
    if "Linear" in value:
        return lambda remaining: remaining * float(value["Linear"])
    return float(value["Constant"])


def write_evaluations_csv(output_dir: Path) -> None:
    with np.load(output_dir / "evaluations.npz") as evaluations:
        with (output_dir / "evaluations.csv").open("w", newline="") as csv_file:
            writer = csv.writer(csv_file, lineterminator="\n")
            writer.writerow(("average_reward", "total_episodes"))
            for rewards in evaluations["results"]:
                writer.writerow((float(np.mean(rewards)), len(rewards)))


def train(environment: str, config_path: Path = CONFIG_PATH, log_dir: Path = LOG_DIR) -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    if environment == "popgym-BattleshipEasy-v0":
        import popgym  # noqa: F401

    with config_path.open() as stream:
        entry = yaml.load(stream, Loader=SpecLoader)[environment]
    spec = entry["spec"]
    params = spec["on_policy_params"]
    hook = spec["learning_hook_config"]
    learner = spec["learner_config"]
    policy = learner["policy_config"]
    optimizer = learner["optimizer"]["Joint"]
    ppo = spec["agent_config"]["PPO"]
    rollout_steps = spec["sampler_rollout_mode"]["StepBound"]["n_steps"]
    total_steps = spec["on_policy_learning_limit"]["TotalStepBound"]["total_steps"]
    seed = spec["seed"]
    n_envs = entry["n_envs"]
    obs = spec["obs_normalizer_config"]
    rewards = spec["reward_normalizer_config"]
    norm_obs, norm_reward = obs != "Disabled", rewards != "Disabled"
    clip_obs = obs["Enabled"]["clip"] if norm_obs else None
    normalize = dict(
        norm_obs=norm_obs, clip_obs=float("inf") if clip_obs is None else clip_obs,
        gamma=rewards["Enabled"]["gamma"] if norm_reward else params["gamma"],
        clip_reward=rewards["Enabled"]["clip_reward"] if norm_reward else 10.0,
    )
    training_env = make_vec_env(environment, n_envs=n_envs, seed=seed)
    if norm_obs or norm_reward:
        training_env = VecNormalize(training_env, norm_reward=norm_reward, **normalize)

    output_dir = log_dir / environment
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_env = make_vec_env(environment, n_envs=n_envs, seed=None if seed is None else seed + 1)
    if norm_obs or norm_reward:
        eval_env = VecNormalize(eval_env, training=False, norm_reward=False, **normalize)

    actor = policy["network"]["Mlp"]
    critic = learner["value_network"]["Mlp"]
    if actor["activation"] != critic["activation"]:
        raise ValueError("SB3 requires a shared actor and critic activation")
    sde = policy["sde"]
    model = PPO(
        "MlpPolicy", training_env,
        learning_rate=schedule(optimizer["learning_rate"]),
        n_steps=rollout_steps, batch_size=params["sample_size"], n_epochs=ppo["total_epochs"],
        gamma=params["gamma"], gae_lambda=params["lambda"],
        clip_range=schedule(ppo["clip_range_schedule"]), target_kl=ppo["target_kl"],
        normalize_advantage=hook["normalize_advantage"], ent_coef=hook["entropy_coeff"],
        vf_coef=hook["vf_coeff"], max_grad_norm=float(optimizer["gradient_clipping"]["Norm"]),
        use_sde=sde != "Disabled",
        sde_sample_freq=(sde["Enabled"]["resample_every"] or -1) if sde != "Disabled" else -1,
        policy_kwargs=dict(
            log_std_init=policy["log_std_init"], ortho_init=entry.get("sb3_ortho_init", True),
            activation_fn=getattr(torch.nn, actor["activation"]),
            net_arch=dict(pi=actor["hidden_layers"], vf=critic["hidden_layers"]),
        ),
        seed=seed, device="cpu", verbose=1,
    )
    evaluation = spec["evaluation_settings"]
    callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir),
        log_path=str(output_dir),
        eval_freq=rollout_steps * evaluation["rollouts_per_evaluation"],
        n_eval_episodes=n_envs * evaluation["episodes_per_evaluation"],
        deterministic=True,
        verbose=1,
    )

    try:
        model.learn(total_timesteps=total_steps, callback=callback)
        write_evaluations_csv(output_dir)
    finally:
        training_env.close()
        eval_env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("environment")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args()
    train(args.environment, args.config, args.log_dir)


if __name__ == "__main__":
    main()
