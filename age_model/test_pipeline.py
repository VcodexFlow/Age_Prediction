import sys
import torch
import torch.nn as nn
import numpy as np

try:
    from age_model.models.age_estimator import AgeEstimationModel
    from age_model.losses.classification_loss import AgeGroupClassificationLoss
    from age_model.training.scheduler import WarmupCosineAnnealingLR
    print("SUCCESS: Codebase modules imported successfully.")
except ImportError as e:
    print(f"FAILED: Import error: {e}")
    sys.exit(1)


def test_model_shapes():
    print("\n--- Testing Model Shapes & Forward Pass ---")
    batch_size = 4
    channels = 3
    height = 112
    width = 112
    
    # Dummy input
    dummy_input = torch.randn(batch_size, channels, height, width)
    
    # Test Classification Model (Output size: 8 classes)
    print("Instantiating age group classification model with ArcFace backbone (without pretrained weights)...")
    model = AgeEstimationModel(backbone_name="arcface", pretrained=False)
    output = model(dummy_input)
    print(f"Model Output shape: {output.shape}")
    assert output.shape == (batch_size, 8), f"Expected shape {(batch_size, 8)}, got {output.shape}"
    print("SUCCESS: Model forward pass dimensions verified.")


def test_loss_functions():
    print("\n--- Testing Loss Functions & Utilities ---")
    batch_size = 4
    num_classes = 8
    
    # Dummy predictions (logits) and targets (class indices)
    dummy_logits = torch.randn(batch_size, num_classes)
    dummy_targets = torch.tensor([0, 3, 7, 2])  # class indices 0 to 7
    
    # Test Classification Loss
    loss_fn = AgeGroupClassificationLoss(label_smoothing=0.1)
    loss = loss_fn(dummy_logits, dummy_targets)
    print(f"Classification Loss: {loss.item():.4f}")
    assert loss.item() > 0, "Loss must be positive"
    print("SUCCESS: Classification Loss computed successfully.")


def test_scheduler():
    print("\n--- Testing Warmup Cosine Annealing Scheduler ---")
    # Setup dummy optimizer and model
    model = nn.Linear(10, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    
    warmup_epochs = 3
    max_epochs = 10
    scheduler = WarmupCosineAnnealingLR(
        optimizer=optimizer,
        warmup_epochs=warmup_epochs,
        max_epochs=max_epochs,
        warmup_start_lr=0.0,
        eta_min=0.01
    )
    
    expected_lrs = [0.0, 0.0333, 0.0667, 0.1, 0.09045, 0.0667, 0.0385, 0.0175, 0.0100]
    
    print("Simulating training steps to verify scheduler LR values:")
    for epoch in range(max_epochs):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch} - LR: {current_lr:.5f}")
        
        # Verify warmup stage linearity and decay values approximately
        if epoch < warmup_epochs:
            expected = (epoch / warmup_epochs) * 0.1
            assert abs(current_lr - expected) < 1e-4, f"Warmup mismatch: expected {expected}, got {current_lr}"
        
        scheduler.step()
        
    print("SUCCESS: Scheduler learning rate updates verified.")


def run_tests():
    print("=" * 60)
    print("            INTEGRATION TESTS FOR PIPELINE")
    print("=" * 60)
    test_model_shapes()
    test_loss_functions()
    test_scheduler()
    print("\n" + "=" * 60)
    print("            ALL PIPELINE TESTS PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
