# Dataset that loads expert (state, action) pairs from expert_data/*.npy.

import numpy as np
import torch
from torch.utils.data import Dataset


class ExpertDataset(Dataset):
    # observations.npy and actions.npy
    #  __getitem__(i) -> (state_i, action_i) float32.

    def __init__(self, data_dir: str = "expert_data"):
        obs = torch.from_numpy(np.load(f"{data_dir}/observations.npy")).to(torch.float32)
        act = torch.from_numpy(np.load(f"{data_dir}/actions.npy")).to(torch.float32)
        self.observations = obs
        self.actions = act

    def __len__(self) -> int:
        return len(self.observations)

    def __getitem__(self, idx: int):
        state = self.observations[idx]
        action = self.actions[idx]
        return state, action
