# MLP for behavioral cloning: state (8) -> action (2) for Lunar Lander continuous.

import torch
import torch.nn as nn


class MLP(nn.Module):
    # Two hidden layers of 64, ReLU. In 8, out 2.

    def __init__(self):
        super().__init__()
        # 8 -> 64 -> 64 -> 64 -> 2
        self.fc1 = nn.Linear(8, 64)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(64, 64)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(64, 64)
        self.relu3 = nn.ReLU()
        self.fc4 = nn.Linear(64, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        x = self.relu3(x)
        x = self.fc4(x)
        return x
