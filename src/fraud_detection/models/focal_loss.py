# Focal Loss for binary classification:

import torch
from torch import nn
import torch.nn.functional as F


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()

        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1.")

        if gamma < 0:
            raise ValueError("gamma must be non-negative.")

        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:

        targets = targets.float()

        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
        )

        probabilities = torch.sigmoid(logits)

        pt = (
            targets * probabilities
            + (1 - targets) * (1 - probabilities)
        )

        alpha_t = (
            targets * self.alpha
            + (1 - targets) * (1 - self.alpha)
        )

        focal_weight = alpha_t * (1 - pt).pow(self.gamma)

        return (focal_weight * bce).mean()