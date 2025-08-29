#!/usr/bin/env python3
from transformers import AutoModel

model = AutoModel.from_pretrained("answerdotai/ModernBERT-base")
print("ModernBERT module names:")
for name, module in model.named_modules():
    if 'attention' in name.lower() or 'query' in name.lower() or 'key' in name.lower() or 'value' in name.lower() or 'dense' in name.lower():
        print(f"  {name}: {type(module).__name__}")
        if hasattr(module, 'weight'):
            print(f"    - weight shape: {module.weight.shape}")
    if len(name.split('.')) <= 3:  # Show top-level structure
        print(f"{name}: {type(module).__name__}")
        
print("\nAll top-level modules:")
for name, module in model.named_modules():
    if '.' not in name and name:  # Top level only
        print(f"{name}: {type(module).__name__}")