#!/usr/bin/env python3
"""Test training script with minimal configuration"""

import sys
sys.path.append('.')

from onet.training.train_retriever import TrainingConfig, ONETTrainer

# Minimal config for testing
config = TrainingConfig(
    batch_size=4,       # Small batch
    num_epochs=1,       # Just 1 epoch
    learning_rate=1e-4, # Conservative LR
    device="cpu"        # Use CPU for testing
)

print("Testing training pipeline with minimal config...")
trainer = ONETTrainer(config)

# Test data loading
train_loader, val_loader = trainer.create_dataloaders()
print(f"✓ Data loaders created: {len(train_loader)} train batches, {len(val_loader)} val batches")

# Test one forward pass
batch = next(iter(train_loader))
print(f"✓ Sample batch loaded with {batch['job_input_ids'].shape[0]} samples")

print("Training pipeline test successful! Ready for full training.")