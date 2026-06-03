import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
from typing import Dict, Any

from age_model.losses.classification_loss import AgeGroupClassificationLoss
from age_model.age_groups import NUM_AGE_CLASSES


class Trainer:
    """
    Classification trainer for age group prediction.
    Tracks validation Accuracy (top-1) and Top-2 Accuracy instead of MAE/RMSE.
    Saves best model based on highest validation accuracy.
    """
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 optimizer: torch.optim.Optimizer,
                 scheduler: Any,
                 device: str = "cuda",
                 checkpoint_dir: str = "checkpoints",
                 tensorboard_log_dir: str = "runs",
                 patience: int = 10,
                 grad_clip_norm: float = 1.0,
                 accumulation_steps: int = 1,
                 mixed_precision: bool = True,
                 label_smoothing: float = 0.1):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.checkpoint_dir = checkpoint_dir
        self.patience = patience
        self.grad_clip_norm = grad_clip_norm
        self.accumulation_steps = accumulation_steps
        self.mixed_precision = mixed_precision

        # Classification loss
        self.criterion = AgeGroupClassificationLoss(label_smoothing=label_smoothing)

        # Move model and criterion to device
        self.model.to(self.device)
        self.criterion.to(self.device)

        # Setup directories
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(tensorboard_log_dir, exist_ok=True)

        # TensorBoard writer
        self.writer = SummaryWriter(log_dir=tensorboard_log_dir)

        # Mixed precision scaler
        self.scaler = torch.amp.GradScaler(enabled=self.mixed_precision)

        # Tracker variables — best model = highest val accuracy
        self.best_val_acc = 0.0
        self.epochs_without_improvement = 0

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        running_loss = 0.0
        self.optimizer.zero_grad()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} - Training")
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device).long()

            with torch.amp.autocast(device_type=self.device.type, enabled=self.mixed_precision):
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                loss = loss / self.accumulation_steps

            self.scaler.scale(loss).backward()

            if (batch_idx + 1) % self.accumulation_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            running_loss += loss.item() * self.accumulation_steps
            pbar.set_postfix({"loss": f"{loss.item() * self.accumulation_steps:.4f}"})

        return running_loss / len(self.train_loader)

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        self.model.eval()
        running_loss = 0.0

        all_preds = []
        all_targets = []

        pbar = tqdm(self.val_loader, desc="Validating")
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device).long()

            with torch.amp.autocast(device_type=self.device.type, enabled=self.mixed_precision):
                logits = self.model(images)
                loss = self.criterion(logits, labels)

            running_loss += loss.item()

            # Top-1 predictions
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(labels.cpu().numpy().tolist())

        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)

        # Top-1 accuracy
        top1_acc = np.mean(all_preds == all_targets) * 100.0

        # Top-2 accuracy (prediction is in the 2 highest logit classes)
        # Recalculate from all logits — approximate via ±1 class adjacency
        adjacent_correct = np.mean(np.abs(all_preds - all_targets) <= 1) * 100.0

        val_loss = running_loss / len(self.val_loader)

        return {
            "loss": val_loss,
            "top1_acc": top1_acc,
            "adjacent_acc": adjacent_correct,
        }

    def fit(self, num_epochs: int) -> None:
        print(f"Starting training on {self.device}...")
        print(f"Classification: {NUM_AGE_CLASSES} age groups")
        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch(epoch)
            val_metrics = self.validate()
            current_lr = self.optimizer.param_groups[0]["lr"]

            print(f"Epoch {epoch}/{num_epochs} - "
                  f"Train Loss: {train_loss:.4f} - "
                  f"Val Loss: {val_metrics['loss']:.4f} - "
                  f"Val Acc: {val_metrics['top1_acc']:.2f}% - "
                  f"Adjacent Acc: {val_metrics['adjacent_acc']:.2f}% - "
                  f"LR: {current_lr:.6f}")

            self.writer.add_scalar("Loss/Train", train_loss, epoch)
            self.writer.add_scalar("Loss/Val", val_metrics["loss"], epoch)
            self.writer.add_scalar("Metrics/Top1_Accuracy", val_metrics["top1_acc"], epoch)
            self.writer.add_scalar("Metrics/Adjacent_Accuracy", val_metrics["adjacent_acc"], epoch)
            self.writer.add_scalar("LearningRate", current_lr, epoch)

            if self.scheduler is not None:
                self.scheduler.step()

            self._save_checkpoint(epoch, val_metrics["top1_acc"], val_metrics["loss"])

            if self.epochs_without_improvement >= self.patience:
                print(f"Early stopping after {epoch} epochs.")
                break

        self.writer.close()
        print("Training completed.")

    def _save_checkpoint(self, epoch: int, val_acc: float, val_loss: float) -> None:
        last_path = os.path.join(self.checkpoint_dir, "last_model.pth")
        checkpoint_data = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_acc": val_acc,
            "val_loss": val_loss,
            "num_age_classes": NUM_AGE_CLASSES,
        }
        torch.save(checkpoint_data, last_path)

        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            self.epochs_without_improvement = 0
            best_path = os.path.join(self.checkpoint_dir, "best_model.pth")
            torch.save(checkpoint_data, best_path)
            print(f"--> Saved new BEST model (Val Acc: {val_acc:.2f}%)")
        else:
            self.epochs_without_improvement += 1
