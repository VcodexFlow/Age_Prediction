import math
import torch
from torch.optim import Optimizer

# For compatibility across PyTorch versions
try:
    from torch.optim.lr_scheduler import LRScheduler
except ImportError:
    from torch.optim.lr_scheduler import _LRScheduler as LRScheduler


class WarmupCosineAnnealingLR(LRScheduler):
    """
    Learning rate scheduler that combines a linear warmup phase with a cosine annealing phase.
    
    During the warmup phase:
        learning_rate increases linearly from warmup_start_lr to base_lr.
    During the cosine annealing phase:
        learning_rate decays according to a cosine schedule from base_lr to eta_min.
    """
    def __init__(self, 
                 optimizer: Optimizer, 
                 warmup_epochs: int, 
                 max_epochs: int, 
                 warmup_start_lr: float = 0.0, 
                 eta_min: float = 0.0, 
                 last_epoch: int = -1):
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.warmup_start_lr = warmup_start_lr
        self.eta_min = eta_min
        super(WarmupCosineAnnealingLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        # We use self.last_epoch to determine the current epoch index (starts at 0)
        if self.last_epoch < self.warmup_epochs:
            if self.warmup_epochs == 0:
                return self.base_lrs
            # Linear warmup
            alpha = self.last_epoch / self.warmup_epochs
            return [
                self.warmup_start_lr + alpha * (base_lr - self.warmup_start_lr)
                for base_lr in self.base_lrs
            ]
        else:
            # Cosine annealing
            # If training runs beyond max_epochs, clamp the decay progress to 1.0
            progress = (self.last_epoch - self.warmup_epochs) / max(1, self.max_epochs - self.warmup_epochs)
            progress = min(1.0, max(0.0, progress))
            
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return [
                self.eta_min + (base_lr - self.eta_min) * cosine_decay
                for base_lr in self.base_lrs
            ]
