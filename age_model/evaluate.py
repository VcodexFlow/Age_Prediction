import os
import argparse
import yaml
import torch
from torch.utils.data import DataLoader
from typing import Dict, Any

from age_model.datasets.utkface import UTKFaceDataset
from age_model.models.age_estimator import AgeEstimationModel
from age_model.evaluation.evaluator import Evaluator

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate age group classification model performance.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained model checkpoint .pth file.")
    parser.add_argument("--output_dir", type=str, default="reports", help="Directory to save evaluation reports.")
    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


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
    
    # 1. Initialize Test Dataset and DataLoader
    print("Setting up test dataset...")
    print("Dataset: UTKFace (using test split)")
    test_dataset = UTKFaceDataset(
        root_dir=dataset_cfg["root_dir"],
        mode="test",
        split_ratios=tuple(dataset_cfg.get("split_ratios", [0.8, 0.1, 0.1])),
        is_preprocessed=is_preprocessed,
        image_size=image_size,
        align_on_the_fly=align_on_the_fly,
        score_threshold=score_threshold,
        seed=dataset_cfg.get("seed", 42)
    )
        
    test_loader = DataLoader(
        test_dataset,
        batch_size=train_cfg.get("batch_size", 32),
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    # 2. Build model
    print(f"Building model: {model_cfg['backbone_name']}...")
    model = AgeEstimationModel(
        backbone_name=model_cfg["backbone_name"],
        pretrained=False,  # Set to False since we load our own checkpoint
        dropout_prob=model_cfg.get("dropout_prob", 0.5)
    )
    
    # 3. Load trained checkpoint weights
    print(f"Loading trained weights from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    
    # Check if module prefix exists
    clean_state_dict = {}
    for k, v in state_dict.items():
        name = k
        if name.startswith("module."):
            name = name[7:]
        clean_state_dict[name] = v
        
    model.load_state_dict(clean_state_dict, strict=True)
    print("Weights loaded successfully.")
    
    # 4. Initialize evaluator and run evaluation
    evaluator = Evaluator(
        model=model,
        test_loader=test_loader,
        device=train_cfg.get("device", "cuda")
    )
    
    overall_metrics, results_df = evaluator.evaluate()
    
    print("\n" + "=" * 40)
    print("        OVERALL PERFORMANCE METRICS")
    print("=" * 40)
    print(f"Top-1 Accuracy:    {overall_metrics['top1_acc']:.2f}%")
    print(f"Adjacent Accuracy: {overall_metrics['adjacent_acc']:.2f}%")
    print("=" * 40 + "\n")
    
    # 5. Generate and save group metrics report
    evaluator.generate_report(results_df, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
