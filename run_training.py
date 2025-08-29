#!/usr/bin/env python3
"""Run full ModernBERT + LoRA training for O*NET classifier"""

import sys
sys.path.append('.')

from onet.training.train_retriever import TrainingConfig, ONETTrainer

# Production training configuration
config = TrainingConfig(
    model_name="answerdotai/ModernBERT-base",
    max_length=384,      # Reasonable sequence length
    batch_size=16,       # Larger batch size for CPU training
    learning_rate=2e-4,  # Good for LoRA training
    num_epochs=2,        # Fewer epochs for faster training
    warmup_steps=100,    # Reduced warmup steps
    weight_decay=0.01,
    lora_r=8,            # Small LoRA rank for efficiency
    lora_alpha=16,       # Corresponding alpha
    gradient_accumulation_steps=2,  # Effective batch size of 32
    output_dir="onet/models/retriever",
    device="cpu"         # Use CPU to avoid memory issues
)

print("🚀 Starting Phase 2: ModernBERT + LoRA Training")
print(f"Configuration:")
print(f"  Model: {config.model_name}")
print(f"  Batch size: {config.batch_size}")
print(f"  Learning rate: {config.learning_rate}")
print(f"  Epochs: {config.num_epochs}")
print(f"  Device: {config.device}")
print(f"  LoRA r/alpha: {config.lora_r}/{config.lora_alpha}")

trainer = ONETTrainer(config)
trainer.train()