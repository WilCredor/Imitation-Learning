# Train a PPO agent as the expert; then run data_collector to get (state, action) pairs and train BC on them.

import gymnasium as gym
from stable_baselines3 import PPO

DEVICE = "cuda"

if __name__ == "__main__":
    print("Starting to train the expert PPO model...")
    env = gym.make("LunarLander-v3", continuous=True)  # same env as BC (obs 8, action 2)
    model = PPO("MlpPolicy", env, verbose=1, device=DEVICE)
    model.learn(total_timesteps=100_000)  # save path below is used by data_collector
    model.save("ppo_lunar_expert")
