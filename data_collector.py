# Collect (obs, action) pairs for behavioral cloning on LunarLander continuous.
# Expert can be heuristic, random, or a trained PPO; saves to .npy + meta.txt.

import os
from typing import Tuple

import gymnasium as gym
import numpy as np

try:
    from stable_baselines3 import PPO
    HAS_SB3 = True
except ImportError:
    HAS_SB3 = False


def get_expert_action(obs: np.ndarray, env: gym.Env) -> np.ndarray:
    # Heuristic: fire main engine when falling, lateral to correct angle. obs (8,), returns action (2,) in [-1, 1].
    x, y, vx, vy, angle, angular_vel, left_leg, right_leg = obs

    main = 0.0
    lateral = 0.0

    if y < 0 or vy < -0.5:
        main = 0.7
    if y < -0.3:
        main = 1.0

    if angle > 0.1:
        lateral = -0.6
    elif angle < -0.1:
        lateral = 0.6

    action = np.array([main, lateral], dtype=np.float32)
    action = np.clip(action, -1.0, 1.0)
    return action


def collect_expert_data(
    num_steps: int = 1000,
    seed: int | None = 42,
    expert_type: str = "ppo",
    ppo_path: str = "ppo_lunar_expert",
) -> Tuple[np.ndarray, np.ndarray]:
    # Roll out env for num_steps: expert_type in heuristic|random|ppo, returns (observations (N,8), actions (N,2)).
    env = gym.make("LunarLander-v3", continuous=True)
    if seed is not None:
        env.reset(seed=seed)

    # load PPO once if we are using it (needs stable_baselines3)
    ppo_model = None
    if expert_type == "ppo":
        if not HAS_SB3:
            raise ImportError("expert_type='ppo' requires stable_baselines3. pip install stable-baselines3")
        ppo_model = PPO.load(ppo_path, env=env)
        print(f"Loaded PPO expert from {ppo_path}")

    obs_shape = (num_steps,) + env.observation_space.shape
    observations = np.zeros(obs_shape, dtype=env.observation_space.dtype)
    action_shape = (num_steps,) + env.action_space.shape
    actions = np.zeros(action_shape, dtype=env.action_space.dtype)

    obs, _ = env.reset(seed=seed)
    step = 0
    while step < num_steps:
        observations[step] = obs

        if expert_type == "heuristic":
            action = get_expert_action(obs, env)
        elif expert_type == "random":
            action = env.action_space.sample()
        elif expert_type == "ppo":
            action, _ = ppo_model.predict(obs, deterministic=True)
            action = np.asarray(action, dtype=np.float32).flatten()
        else:
            raise ValueError(f"expert_type must be 'heuristic', 'random', or 'ppo', got {expert_type!r}")

        actions[step] = action

        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()
        step += 1

    env.close()

    return observations, actions


def save_expert_data(
    observations: np.ndarray,
    actions: np.ndarray,
    save_dir: str = "expert_data",
) -> None:
    # Write observations.npy, actions.npy, and meta.txt (shapes/dtypes) into save_dir.
    os.makedirs(save_dir, exist_ok=True)

    obs_path = os.path.join(save_dir, "observations.npy")
    np.save(obs_path, observations)

    act_path = os.path.join(save_dir, "actions.npy")
    np.save(act_path, actions)

    meta_path = os.path.join(save_dir, "meta.txt")
    with open(meta_path, "w") as f:
        f.write(f"observations shape: {observations.shape}, dtype: {observations.dtype}\n")
        f.write(f"actions shape: {actions.shape}, dtype: {actions.dtype}\n")

    print(f"Saved observations to {obs_path} (shape {observations.shape}, dtype {observations.dtype})")
    print(f"Saved actions to {act_path} (shape {actions.shape}, dtype {actions.dtype})")


def main() -> None:
    num_steps = 100000
    seed = 42
    # use ppo after training expert with train_expert.py, heuristic/random work without SB3
    expert_type = "ppo"
    ppo_path = "ppo_lunar_expert"

    observations, actions = collect_expert_data(
        num_steps=num_steps,
        seed=seed,
        expert_type=expert_type,
        ppo_path=ppo_path,
    )

    assert observations.shape == (num_steps, 8), f"Expected ({num_steps}, 8), got {observations.shape}"
    assert actions.shape == (num_steps, 2), f"Expected ({num_steps}, 2), got {actions.shape}"
    assert observations.dtype == np.float32 and actions.dtype == np.float32

    save_expert_data(observations, actions, save_dir="expert_data")
    print("Done.")


if __name__ == "__main__":
    main()
