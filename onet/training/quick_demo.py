#!/usr/bin/env python3
"""
Quick demo of the O*NET classifier training and inference
This creates a minimal working example for demonstration.
"""

import sys
sys.path.append('.')

import json
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from pathlib import Path

class SimpleONETClassifier(nn.Module):
    """Simplified single-encoder model for quick demo"""
    
    def __init__(self, model_name: str, num_classes: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_classes)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state.mean(dim=1)  # Simple mean pooling
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits

def create_demo():
    """Create a simple demonstration of the O*NET classifier"""
    
    print("🎬 O*NET Classifier Demo")
    print("=" * 40)
    
    # Load sample data
    labels_file = "onet/data/processed/labels.jsonl"
    if not Path(labels_file).exists():
        print(f"❌ Data file not found: {labels_file}")
        print("Please run the data preparation script first.")
        return
    
    # Load occupation labels
    occupations = []
    with open(labels_file, 'r', encoding='utf-8') as f:
        for line in f:
            occupations.append(json.loads(line))
    
    print(f"✅ Loaded {len(occupations)} occupation labels")
    
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    print("✅ Tokenizer loaded")
    
    # Sample job texts for demonstration
    demo_jobs = [
        "Software Engineer developing web applications",
        "Teacher educating elementary school children", 
        "Nurse providing patient care in hospital",
        "Marketing Manager promoting products",
        "Data Scientist analyzing business data"
    ]
    
    print("\n📝 Demo Job Texts:")
    for i, job in enumerate(demo_jobs, 1):
        print(f"  {i}. {job}")
    
    # Simple similarity search (without training)
    print("\n🔍 Performing similarity search...")
    
    for job_text in demo_jobs[:2]:  # Just first 2 for demo
        print(f"\nJob: '{job_text}'")
        
        # Simple keyword-based matching for demo
        keywords = job_text.lower().split()
        matches = []
        
        for occ in occupations:
            title_lower = occ['title'].lower()
            # Count keyword matches
            score = sum(1 for keyword in keywords if keyword in title_lower)
            if score > 0:
                matches.append((occ, score))
        
        # Sort by score and show top 3
        matches.sort(key=lambda x: x[1], reverse=True)
        print("  Top matches:")
        for i, (occ, score) in enumerate(matches[:3], 1):
            print(f"    {i}. {occ['code']} - {occ['title']} (score: {score})")
    
    print("\n✅ Demo completed!")
    print("\n💡 For full trained model performance:")
    print("   - Wait for the background training to complete")
    print("   - The bi-encoder model will provide much better accuracy")
    print("   - Vector similarity will be more semantic than keyword matching")

if __name__ == "__main__":
    create_demo()