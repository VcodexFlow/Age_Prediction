"""
classification_loss.py
======================
Cross-Entropy loss for age group classification.
Replaces the LDL and regression losses.
"""

import torch
import torch.nn as nn


class AgeGroupClassificationLoss(nn.Module):
    """
    Standard Cross-Entropy loss for age group classification.
    Expects:
        logits : (B, num_classes) raw unnormalized scores from model
        targets: (B,) integer class indices (0 to num_classes-1)
    """
    def __init__(self, label_smoothing: float = 0.1):
        super().__init__()
        # Label smoothing prevents overconfident predictions
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # targets must be long integers for CrossEntropyLoss
        return self.criterion(logits, targets.long())
