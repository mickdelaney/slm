#!/usr/bin/env python3
"""
ModernBERT + LoRA Bi-encoder Training for O*NET Classification

Trains a contrastive bi-encoder model using ModernBERT with LoRA adapters
for efficient O*NET occupation classification.
"""

import os
import json
import random
import torch
import torch.nn as nn
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass
from tqdm import tqdm

from transformers import (
    AutoTokenizer, 
    AutoModel,
    AutoConfig,
    TrainingArguments,
    get_linear_schedule_with_warmup
)
from peft import LoraConfig, get_peft_model, TaskType
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

@dataclass
class TrainingConfig:
    model_name: str = "answerdotai/ModernBERT-base"
    max_length: int = 512
    batch_size: int = 16
    learning_rate: float = 2e-4
    num_epochs: int = 3
    warmup_steps: int = 100
    weight_decay: float = 0.01
    lora_r: int = 16
    lora_alpha: int = 32
    gradient_accumulation_steps: int = 4  # Accumulate gradients for larger effective batch size
    output_dir: str = "onet/models/retriever"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

class ONETDataset(Dataset):
    def __init__(self, pairs_file: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pairs = []
        
        with open(pairs_file, 'r', encoding='utf-8') as f:
            for line in f:
                self.pairs.append(json.loads(line))
        
        print(f"Loaded {len(self.pairs)} training pairs from {pairs_file}")
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        pair = self.pairs[idx]
        
        # Tokenize job text and label text separately
        job_encoding = self.tokenizer(
            pair["job_text"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        label_encoding = self.tokenizer(
            pair["label_text"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "job_input_ids": job_encoding["input_ids"].squeeze(),
            "job_attention_mask": job_encoding["attention_mask"].squeeze(),
            "label_input_ids": label_encoding["input_ids"].squeeze(),
            "label_attention_mask": label_encoding["attention_mask"].squeeze(),
            "target": torch.tensor(pair["label"], dtype=torch.long),
            "occupation_code": pair["occupation_code"]
        }

class BiEncoderModel(nn.Module):
    def __init__(self, model_name: str, config: TrainingConfig):
        super().__init__()
        
        # Load base models
        self.job_encoder = AutoModel.from_pretrained(model_name)
        self.label_encoder = AutoModel.from_pretrained(model_name)
        
        # Apply LoRA to both encoders (ModernBERT specific modules)
        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            target_modules=["Wqkv", "Wo", "Wi"],  # ModernBERT attention (Wqkv, Wo) & MLP (Wi)
            lora_dropout=0.1,
            task_type=TaskType.FEATURE_EXTRACTION
        )
        
        self.job_encoder = get_peft_model(self.job_encoder, lora_config)
        self.label_encoder = get_peft_model(self.label_encoder, lora_config)
        
        self.hidden_size = self.job_encoder.config.hidden_size
        
    def mean_pool(self, hidden_state, attention_mask):
        """Mean pooling with attention mask"""
        # Expand attention mask to match hidden state dimensions
        attention_expanded = attention_mask.unsqueeze(-1).expand(hidden_state.size()).float()
        
        # Apply mask and compute mean
        masked_hidden = hidden_state * attention_expanded
        sum_hidden = masked_hidden.sum(1)
        sum_mask = attention_expanded.sum(1).clamp(min=1e-9)
        
        return sum_hidden / sum_mask
    
    def encode_jobs(self, input_ids, attention_mask):
        """Encode job texts"""
        outputs = self.job_encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.mean_pool(outputs.last_hidden_state, attention_mask)
    
    def encode_labels(self, input_ids, attention_mask):
        """Encode label texts"""
        outputs = self.label_encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.mean_pool(outputs.last_hidden_state, attention_mask)
    
    def forward(self, job_input_ids, job_attention_mask, 
                label_input_ids, label_attention_mask):
        """Forward pass for contrastive learning"""
        
        job_embeddings = self.encode_jobs(job_input_ids, job_attention_mask)
        label_embeddings = self.encode_labels(label_input_ids, label_attention_mask)
        
        # Normalize embeddings for cosine similarity
        job_embeddings = nn.functional.normalize(job_embeddings, p=2, dim=1)
        label_embeddings = nn.functional.normalize(label_embeddings, p=2, dim=1)
        
        # Compute similarity scores (logits)
        logits = torch.matmul(job_embeddings, label_embeddings.T)
        
        return logits, job_embeddings, label_embeddings

class ONETTrainer:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(config.device)
        
        # Create output directory
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        
        # Initialize tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.model = BiEncoderModel(config.model_name, config).to(self.device)
        
        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"Model loaded: {config.model_name}")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Training on: {self.device}")
    
    def create_dataloaders(self):
        """Create train and validation dataloaders"""
        train_dataset = ONETDataset("onet/data/processed/train_pairs.jsonl", 
                                   self.tokenizer, self.config.max_length)
        val_dataset = ONETDataset("onet/data/processed/val_pairs.jsonl",
                                 self.tokenizer, self.config.max_length)
        
        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, 
                                 shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size,
                               shuffle=False, num_workers=4)
        
        return train_loader, val_loader
    
    def create_optimizer_and_scheduler(self, train_loader):
        """Create optimizer and learning rate scheduler"""
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        total_steps = len(train_loader) * self.config.num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=total_steps
        )
        
        return optimizer, scheduler
    
    def contrastive_loss(self, logits, targets):
        """Contrastive loss with in-batch negatives"""
        batch_size = logits.shape[0]
        
        # Create labels for contrastive learning
        # Positive pairs should have target=1, negative pairs target=0
        # For in-batch contrastive learning, we want diagonal to be high for positive pairs
        labels = torch.arange(batch_size, device=logits.device)
        
        # Filter to only positive examples for the diagonal loss
        positive_mask = targets == 1
        
        if positive_mask.sum() > 0:
            positive_logits = logits[positive_mask]
            positive_labels = labels[positive_mask]
            
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(positive_logits, positive_labels)
        else:
            # Create a tensor that requires grad
            loss = torch.tensor(0.0, device=logits.device, requires_grad=True)
        
        return loss
    
    def train_epoch(self, train_loader, optimizer, scheduler, epoch):
        """Train for one epoch with gradient accumulation"""
        self.model.train()
        total_loss = 0
        num_batches = len(train_loader)
        
        with tqdm(train_loader, desc=f"Epoch {epoch+1}") as pbar:
            for i, batch in enumerate(pbar):
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                logits, job_emb, label_emb = self.model(
                    batch["job_input_ids"],
                    batch["job_attention_mask"],
                    batch["label_input_ids"],
                    batch["label_attention_mask"]
                )
                
                # Compute loss
                loss = self.contrastive_loss(logits, batch["target"])
                loss = loss / self.config.gradient_accumulation_steps  # Scale loss
                
                # Backward pass
                loss.backward()
                
                # Update parameters every gradient_accumulation_steps
                if (i + 1) % self.config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                
                total_loss += loss.item() * self.config.gradient_accumulation_steps
                pbar.set_postfix({"loss": f"{loss.item() * self.config.gradient_accumulation_steps:.4f}"})
        
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
        return avg_loss
    
    def evaluate(self, val_loader):
        """Evaluate the model"""
        self.model.eval()
        all_predictions = []
        all_targets = []
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Evaluating"):
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                logits, job_emb, label_emb = self.model(
                    batch["job_input_ids"],
                    batch["job_attention_mask"],
                    batch["label_input_ids"],
                    batch["label_attention_mask"]
                )
                
                loss = self.contrastive_loss(logits, batch["target"])
                total_loss += loss.item()
                
                # For evaluation, check if the correct pair has high similarity
                similarities = torch.diagonal(logits)  # job-label similarities
                predictions = (similarities > 0.5).cpu().numpy()
                
                all_predictions.extend(predictions)
                all_targets.extend(batch["target"].cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        accuracy = accuracy_score(all_targets, all_predictions)
        
        print(f"Validation Loss: {avg_loss:.4f}")
        print(f"Validation Accuracy: {accuracy:.4f}")
        
        return avg_loss, accuracy
    
    def save_model(self):
        """Save the trained model"""
        # Save LoRA adapters
        self.model.job_encoder.save_pretrained(f"{self.config.output_dir}/job_encoder")
        self.model.label_encoder.save_pretrained(f"{self.config.output_dir}/label_encoder")
        
        # Save tokenizer
        self.tokenizer.save_pretrained(f"{self.config.output_dir}/tokenizer")
        
        # Save config
        config_dict = {
            "model_name": self.config.model_name,
            "max_length": self.config.max_length,
            "hidden_size": self.model.hidden_size
        }
        
        with open(f"{self.config.output_dir}/config.json", "w") as f:
            json.dump(config_dict, f, indent=2)
        
        print(f"Model saved to {self.config.output_dir}")
    
    def train(self):
        """Full training loop"""
        print("🚀 Starting ModernBERT + LoRA training...")
        
        # Create data loaders
        train_loader, val_loader = self.create_dataloaders()
        
        # Create optimizer and scheduler
        optimizer, scheduler = self.create_optimizer_and_scheduler(train_loader)
        
        # Training loop
        best_accuracy = 0
        for epoch in range(self.config.num_epochs):
            # Train
            train_loss = self.train_epoch(train_loader, optimizer, scheduler, epoch)
            
            # Evaluate
            val_loss, val_accuracy = self.evaluate(val_loader)
            
            # Save best model
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                self.save_model()
                print(f"✅ New best model saved! Accuracy: {val_accuracy:.4f}")
            
            print("-" * 60)
        
        print(f"🎉 Training completed! Best accuracy: {best_accuracy:.4f}")

if __name__ == "__main__":
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    
    config = TrainingConfig()
    trainer = ONETTrainer(config)
    trainer.train()