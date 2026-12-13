# PyTorch Multi Layer Perceptron architecture for financial fraud detection:

import torch
from torch import nn


class FraudMLP(nn.Module):
    def __init__(self, input_features: int = 32):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.10),

            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)