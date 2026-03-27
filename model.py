"""
model.py
────────
Shared MLP architecture used across all strategies.

Key design choice: Dropout layers are always present.
At inference with model.train(), dropout remains active,
enabling true Monte Carlo dropout uncertainty estimation.

Two model variants:
    MLPClassifier   — K output heads (S1, used in S2 for base logits)
    MLPJoint        — K+1 output heads (S3, OvA surrogate with deferral)
"""

import torch
import torch.nn as nn
from config import INPUT_DIM, HIDDEN_DIMS, DROPOUT_P, N_CLASSES


class MLPClassifier(nn.Module):
    """
    Standard MLP binary classifier.
    Used for S1 (full automation baseline).

    Dropout is always present — call model.train() at inference
    for MC dropout uncertainty estimation.
    """

    def __init__(self, input_dim: int = INPUT_DIM,
                 hidden_dims: list = None,
                 n_classes: int = N_CLASSES,
                 dropout_p: float = DROPOUT_P):
        super().__init__()
        hidden_dims = hidden_dims or HIDDEN_DIMS

        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(in_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout_p),
            ]
            in_dim = h
        layers.append(nn.Linear(in_dim, n_classes))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
