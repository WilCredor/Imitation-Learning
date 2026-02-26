# Run the trained BC policy in LunarLander continuous with human rendering.

import gymnasium as gym
import torch

from model import MLP


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP().to(device)
    model.load_state_dict(torch.load("bc_model.pth", map_location=device, weights_only=True))
    model.eval()

    env = gym.make("LunarLander-v3", continuous=True, render_mode="human")
    obs, _ = env.reset()

    terminated, truncated = False, False
    while not (terminated or truncated):
        with torch.no_grad():  # no need for gradients at eval time
            state = torch.from_numpy(obs).float().unsqueeze(0).to(device)
            action = model(state).squeeze(0).cpu().numpy()

        obs, _, terminated, truncated, _ = env.step(action)

    input("Episode finished. Press Enter to close the window...")
    env.close()


if __name__ == "__main__":
    main()
