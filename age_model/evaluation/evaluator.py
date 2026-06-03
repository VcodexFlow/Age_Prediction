import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Any, List, Tuple

class Evaluator:
    """
    Evaluator engine to perform final testing and generate structured reports.
    Computes overall Top-1 Accuracy and Adjacent Accuracy, and breaks metrics down by age group.
    """
    def __init__(self,
                 model: nn.Module,
                 test_loader: DataLoader,
                 device: str = "cuda"):
        self.model = model
        self.test_loader = test_loader
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def evaluate(self) -> Tuple[Dict[str, float], pd.DataFrame]:
        """
        Runs evaluation on test_loader and computes predictions.
        Returns:
            Dict containing overall metrics, and a Pandas DataFrame containing
            predictions and targets for each sample.
        """
        all_preds = []
        all_targets = []
        
        print("Running model evaluation on test set...")
        pbar = tqdm(self.test_loader, desc="Testing")
        for images, targets in pbar:
            images = images.to(self.device)
            targets = targets.to(self.device).long()
            
            # Forward pass (without mixed precision for final evaluation)
            outputs = self.model(images)
            
            # Convert logits to class index predictions
            preds = outputs.argmax(dim=1)
                
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(targets.cpu().numpy().tolist())
            
        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)
        
        top1_acc = np.mean(all_preds == all_targets) * 100.0
        adjacent_acc = np.mean(np.abs(all_preds - all_targets) <= 1) * 100.0
        
        metrics = {
            "top1_acc": top1_acc,
            "adjacent_acc": adjacent_acc
        }
        
        results_df = pd.DataFrame({
            "target": all_targets,
            "predicted": all_preds,
            "correct": (all_preds == all_targets).astype(int),
            "adjacent_correct": (np.abs(all_preds - all_targets) <= 1).astype(int)
        })
        
        return metrics, results_df

    def generate_report(self, results_df: pd.DataFrame, output_dir: str = "reports") -> str:
        """
        Generates and prints a detailed performance report.
        Groups metrics by the 8 age group classes.
        Saves report to TXT and CSV formats.
        """
        os.makedirs(output_dir, exist_ok=True)
        
        from age_model.age_groups import CLASS_LABELS, CLASS_RANGES
        
        # Compute metrics per age group class
        group_report = []
        for class_idx in range(len(CLASS_LABELS)):
            group_data = results_df[results_df["target"] == class_idx]
            count = len(group_data)
            if count == 0:
                top1_acc = 0.0
                adjacent_acc = 0.0
            else:
                top1_acc = np.mean(group_data["correct"]) * 100.0
                adjacent_acc = np.mean(group_data["adjacent_correct"]) * 100.0
                
            group_report.append({
                "Age Group": f"{CLASS_LABELS[class_idx]} ({CLASS_RANGES[class_idx]})",
                "Sample Count": count,
                "Top-1 Accuracy": f"{top1_acc:.2f}%",
                "Adjacent Accuracy": f"{adjacent_acc:.2f}%"
            })
            
        group_df = pd.DataFrame(group_report)
        
        total_samples = len(results_df)
        overall_top1 = np.mean(results_df["correct"]) * 100.0
        overall_adjacent = np.mean(results_df["adjacent_correct"]) * 100.0
        
        # Construct ASCII report
        report_str = "=" * 60 + "\n"
        report_str += "            AGE GROUP CLASSIFICATION EVALUATION REPORT\n"
        report_str += "=" * 60 + "\n"
        report_str += f"Date generated:    {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        report_str += f"Total Samples:     {total_samples}\n"
        report_str += f"Overall Top-1 Acc: {overall_top1:.2f}%\n"
        report_str += f"Overall Adj Acc:   {overall_adjacent:.2f}%\n"
        report_str += "-" * 60 + "\n"
        report_str += "PERFORMANCE BY AGE GROUP:\n"
        report_str += "-" * 60 + "\n"
        
        # Add group table
        table_str = group_df.to_string(index=False)
        report_str += table_str + "\n"
        report_str += "=" * 60 + "\n"
        
        # Save TXT report
        txt_path = os.path.join(output_dir, "evaluation_report.txt")
        with open(txt_path, "w") as f:
            f.write(report_str)
            
        # Save detailed predictions CSV
        csv_path = os.path.join(output_dir, "predictions.csv")
        results_df.to_csv(csv_path, index=False)
        
        # Save group metrics CSV
        group_csv_path = os.path.join(output_dir, "age_groups_metrics.csv")
        group_df.to_csv(group_csv_path, index=False)
        
        print(f"\nEvaluation reports saved to directory: {os.path.abspath(output_dir)}")
        print(report_str)
        
        return report_str
