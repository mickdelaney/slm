#!/usr/bin/env python3
from transformers import AutoModel

model = AutoModel.from_pretrained("answerdotai/ModernBERT-base")

print("First attention layer structure:")
attn_layer = model.layers[0].attn
print(f"Attention layer: {type(attn_layer).__name__}")

for name, module in attn_layer.named_modules():
    if name:  # Skip the root module
        print(f"  {name}: {type(module).__name__}")
        if hasattr(module, 'weight'):
            print(f"    - weight shape: {module.weight.shape}")

print("\nFirst MLP layer structure:")
mlp_layer = model.layers[0].mlp  
for name, module in mlp_layer.named_modules():
    if name:  # Skip the root module
        print(f"  {name}: {type(module).__name__}")
        if hasattr(module, 'weight'):
            print(f"    - weight shape: {module.weight.shape}")