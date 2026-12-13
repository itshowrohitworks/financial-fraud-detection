# Autoencoder architecture for transaction anomaly detection:

import torch
from torch import nn


class FraudAutoencoder(nn.Module):

    def __init__(self, input_features: int = 32):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_features, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return reconstruction