#!/usr/bin/env python3
"""
GPU-optimized training configuration for O*NET classifier
Implements several memory optimization techniques.
"""

import sys
sys.path.append('.')

import os
import torch
from onet.training.train_retriever import TrainingConfig, ONETTrainer

# Set memory optimization environment variables
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

# Enable memory optimization
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

def optimize_gpu_memory():
    """Apply GPU memory optimizations"""
    if torch.cuda.is_available():
        # Clear cache
        torch.cuda.empty_cache()
        
        # Enable memory fraction (use 90% of available GPU memory)
        torch.cuda.set_per_process_memory_fraction(0.9)
        
        # Set TensorFloat-32 precision for better performance
        torch.set_float32_matmul_precision('high')
        
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"GPU Memory Free: {torch.cuda.memory_reserved(0) / 1e9:.1f} GB")

# Ultra-lightweight GPU configuration
config = TrainingConfig(
    model_name="answerdotai/ModernBERT-base",
    max_length=256,      # Shorter sequences save significant memory
    batch_size=4,        # Very small batch size
    learning_rate=3e-4,  # Slightly higher LR for smaller batches
    num_epochs=1,        # Just 1 epoch for testing
    warmup_steps=50,
    weight_decay=0.01,
    lora_r=4,            # Very small LoRA rank
    lora_alpha=8,        # Corresponding alpha
    gradient_accumulation_steps=8,  # Effective batch size of 32
    output_dir="onet/models/retriever_gpu",
    device="cuda"
)

if __name__ == "__main__":
    print("🚀 GPU-Optimized Training Configuration")
    print("=" * 50)
    
    if not torch.cuda.is_available():
        print("❌ CUDA not available. Falling back to CPU.")
        config.device = "cpu"
        config.batch_size = 16
    else:
        optimize_gpu_memory()
        print("✅ GPU optimizations applied")
    
    print(f"Configuration:")
    print(f"  Model: {config.model_name}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Max length: {config.max_length}")
    print(f"  LoRA r/alpha: {config.lora_r}/{config.lora_alpha}")
    print(f"  Gradient accumulation: {config.gradient_accumulation_steps}")
    print(f"  Effective batch size: {config.batch_size * config.gradient_accumulation_steps}")
    print(f"  Device: {config.device}")
    
    trainer = ONETTrainer(config)
    trainer.train()