#!/usr/bin/env python3
"""
O*NET Classifier Inference
Production-ready inference script for the trained bi-encoder model.
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import torch
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel

class ONETClassifier:
    def __init__(self, model_dir: str = "onet/models/retriever"):
        self.model_dir = Path(model_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load model components
        self._load_model()
        self._load_labels()
        
    def _load_model(self):
        """Load the trained bi-encoder model"""
        config_path = self.model_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Model config not found at {config_path}")
            
        with open(config_path) as f:
            config = json.load(f)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir / "tokenizer"
        )
        
        # Load base model
        base_model = AutoModel.from_pretrained(config["model_name"])
        
        # Load LoRA adapters
        self.job_encoder = PeftModel.from_pretrained(
            base_model, 
            self.model_dir / "job_encoder"
        ).to(self.device)
        
        # For label encoder, we need a separate instance
        base_model_label = AutoModel.from_pretrained(config["model_name"])
        self.label_encoder = PeftModel.from_pretrained(
            base_model_label,
            self.model_dir / "label_encoder"
        ).to(self.device)
        
        self.max_length = config["max_length"]
        
        print(f"✅ Model loaded from {self.model_dir}")
        print(f"   Device: {self.device}")
        
    def _load_labels(self):
        """Load occupation labels"""
        labels_path = Path("onet/data/processed/labels.jsonl")
        
        self.occupations = []
        self.occupation_codes = []
        
        with open(labels_path, 'r', encoding='utf-8') as f:
            for line in f:
                occ = json.loads(line)
                self.occupations.append(occ)
                self.occupation_codes.append(occ['code'])
        
        print(f"✅ Loaded {len(self.occupations)} occupation labels")
        
    def mean_pool(self, hidden_state, attention_mask):
        """Mean pooling with attention mask"""
        attention_expanded = attention_mask.unsqueeze(-1).expand(hidden_state.size()).float()
        masked_hidden = hidden_state * attention_expanded
        sum_hidden = masked_hidden.sum(1)
        sum_mask = attention_expanded.sum(1).clamp(min=1e-9)
        return sum_hidden / sum_mask
    
    def encode_job(self, job_text: str) -> np.ndarray:
        """Encode a job text into an embedding"""
        inputs = self.tokenizer(
            job_text,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.job_encoder(**inputs)
            embedding = self.mean_pool(outputs.last_hidden_state, inputs['attention_mask'])
            embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
            
        return embedding.cpu().numpy()[0]
    
    def encode_labels(self, label_texts: List[str]) -> np.ndarray:
        """Encode multiple label texts into embeddings"""
        all_embeddings = []
        
        for label_text in label_texts:
            inputs = self.tokenizer(
                label_text,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.label_encoder(**inputs)
                embedding = self.mean_pool(outputs.last_hidden_state, inputs['attention_mask'])
                embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
                all_embeddings.append(embedding.cpu().numpy()[0])
        
        return np.array(all_embeddings)
    
    def predict(self, job_text: str, top_k: int = 10) -> List[Dict]:
        """Predict top-k occupation matches for a job text"""
        
        # Encode the job text
        job_embedding = self.encode_job(job_text)
        
        # Encode all label texts (this could be precomputed and cached)
        label_texts = [occ['text'] for occ in self.occupations]
        label_embeddings = self.encode_labels(label_texts)
        
        # Compute similarities
        similarities = np.dot(label_embeddings, job_embedding)
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # Format results
        results = []
        for idx in top_indices:
            occ = self.occupations[idx]
            results.append({
                "code": occ["code"],
                "title": occ["title"],
                "similarity": float(similarities[idx]),
                "description": occ["text"].split('\n')[1] if '\n' in occ["text"] else ""
            })
        
        return results

def demo_inference():
    """Demonstrate the trained classifier"""
    
    model_dir = "onet/models/retriever"
    if not Path(model_dir).exists():
        print("❌ Trained model not found. Please complete training first.")
        return
        
    try:
        classifier = ONETClassifier(model_dir)
        
        # Test jobs
        test_jobs = [
            "Software Engineer developing web applications",
            "Elementary school teacher working with children",
            "Registered nurse providing patient care",
            "Marketing manager promoting products and services",
            "Data scientist analyzing business metrics"
        ]
        
        print("\n🔍 O*NET Classification Results")
        print("=" * 50)
        
        for job_text in test_jobs:
            print(f"\n📝 Job: '{job_text}'")
            print("-" * 40)
            
            predictions = classifier.predict(job_text, top_k=3)
            
            for i, pred in enumerate(predictions, 1):
                print(f"{i}. {pred['code']} - {pred['title']}")
                print(f"   Similarity: {pred['similarity']:.4f}")
                if pred['description']:
                    desc_preview = pred['description'][:100] + "..." if len(pred['description']) > 100 else pred['description']
                    print(f"   Description: {desc_preview}")
                print()
        
    except Exception as e:
        print(f"❌ Error during inference: {e}")
        print("Make sure the model has been trained and saved properly.")

if __name__ == "__main__":
    demo_inference()