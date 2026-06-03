import os
import argparse
import yaml
import torch
from torch.utils.data import DataLoader
from typing import Dict, Any

from age_model.datasets.utkface import UTKFaceDataset
from age_model.models.age_estimator import AgeEstimationModel
from age_model.training.scheduler import WarmupCosineAnnealingLR
from age_model.training.trainer import Trainer

def parse_args():
    parser = argparse.ArgumentParser(description="Train age group classification model.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file.")
    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_checkpoint_weights(model: torch.nn.Module, checkpoint_path: str) -> None:
    """
    Loads model state dict from a checkpoint file.
    Filters out keys with shape mismatches.
    """
    print(f"Loading checkpoint weights from {checkpoint_path}...")
    if not os.path.exists(checkpoint_path):
        print(f"Warning: Checkpoint path {checkpoint_path} not found. Skipping.")
        return
        
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    
    model_state = model.state_dict()
    matched_state = {}
    for k, v in state_dict.items():
        if k in model_state:
            if v.size() == model_state[k].size():
                matched_state[k] = v
            else:
                print(f"Skipping key '{k}' due to size mismatch: state dict {v.size()} vs model {model_state[k].size()}")
                
    model.load_state_dict(matched_state, strict=False)
    print("Checkpoint loaded successfully.")


def main():
    args = parse_args()
    config = load_config(args.config)
    
    dataset_cfg = config["dataset"]
    model_cfg = config["model"]
    train_cfg = config["train"]
    
    image_size = dataset_cfg.get("image_size", 112)
    score_threshold = dataset_cfg.get("score_threshold", 0.5)
    is_preprocessed = dataset_cfg.get("is_preprocessed", False)
    align_on_the_fly = dataset_cfg.get("align_on_the_fly", True)
    
    # 1. Initialize Datasets and DataLoaders
    print("Setting up datasets...")
    print("Dataset selected: UTKFace")
    train_dataset = UTKFaceDataset(
        root_dir=dataset_cfg["root_dir"],
        mode="train",
        split_ratios=tuple(dataset_cfg.get("split_ratios", [0.8, 0.1, 0.1])),
        is_preprocessed=is_preprocessed,
        image_size=image_size,
        align_on_the_fly=align_on_the_fly,
        score_threshold=score_threshold,
        seed=dataset_cfg.get("seed", 42)
    )
    val_dataset = UTKFaceDataset(
        root_dir=dataset_cfg["root_dir"],
        mode="val",
        split_ratios=tuple(dataset_cfg.get("split_ratios", [0.8, 0.1, 0.1])),
        is_preprocessed=is_preprocessed,
        image_size=image_size,
        align_on_the_fly=align_on_the_fly,
        score_threshold=score_threshold,
        seed=dataset_cfg.get("seed", 42)
    )
        
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    # 2. Build model
    print(f"Building AgeEstimationModel with backbone: {model_cfg['backbone_name']}...")
    model = AgeEstimationModel(
        backbone_name=model_cfg["backbone_name"],
        pretrained=model_cfg.get("pretrained", True),
        dropout_prob=model_cfg.get("dropout_prob", 0.5)
    )
    
    # 3. Load checkpoint weights if configured
    if "pretrained_checkpoint" in model_cfg and model_cfg["pretrained_checkpoint"]:
        load_checkpoint_weights(model, model_cfg["pretrained_checkpoint"])
        
    # 4. Set up Optimizer and Scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 1e-4)
    )
    
    scheduler = WarmupCosineAnnealingLR(
        optimizer=optimizer,
        warmup_epochs=train_cfg.get("warmup_epochs", 3),
        max_epochs=train_cfg.get("max_epochs", 30),
        warmup_start_lr=0.0,
        eta_min=1e-6
    )
    
    # 5. Initialize trainer and train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=train_cfg.get("device", "cuda"),
        checkpoint_dir=train_cfg.get("checkpoint_dir", "checkpoints"),
        tensorboard_log_dir=train_cfg.get("tensorboard_log_dir", "runs"),
        patience=train_cfg.get("patience", 10),
        grad_clip_norm=train_cfg.get("grad_clip_norm", 1.0),
        accumulation_steps=train_cfg.get("accumulation_steps", 1),
        mixed_precision=train_cfg.get("mixed_precision", True),
        label_smoothing=train_cfg.get("label_smoothing", 0.1)
    )
    
    trainer.fit(num_epochs=train_cfg["max_epochs"])


if __name__ == "__main__":
    main()
