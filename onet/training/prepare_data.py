#!/usr/bin/env python3
"""
O*NET Data Preparation Pipeline for ModernBERT Classifier

This script extracts O*NET occupation data from PostgreSQL and creates
training-ready datasets for the bi-encoder classifier.
"""

import os
import json
import random
import psycopg
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass

@dataclass
class Occupation:
    code: str
    title: str
    description: str
    alternate_titles: List[str] = None

class ONETDataPreparator:
    def __init__(self, db_url: str = None):
        self.db_url = db_url or "postgresql://slm_user:secret12345@localhost:9432/slm"
        self.output_dir = Path("onet/data/processed")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def connect_db(self):
        """Connect to PostgreSQL database"""
        return psycopg.connect(self.db_url)
    
    def extract_occupations(self) -> List[Occupation]:
        """Extract all occupations from the database"""
        occupations = []
        
        with self.connect_db() as conn:
            with conn.cursor() as cur:
                # Get basic occupation data
                cur.execute("""
                    SELECT onetsoc_code, title, description 
                    FROM occupation_data 
                    ORDER BY onetsoc_code
                """)
                
                for code, title, description in cur.fetchall():
                    occupations.append(Occupation(
                        code=code.strip(),
                        title=title.strip(),
                        description=description.strip(),
                        alternate_titles=[]
                    ))
        
        print(f"Extracted {len(occupations)} occupations from database")
        return occupations
    
    def create_label_texts(self, occupations: List[Occupation]) -> Dict[str, str]:
        """Create rich label text for each occupation (for similarity search)"""
        labels = {}
        
        for occ in occupations:
            # Combine title + description for rich context
            alt_text = " | ".join(occ.alternate_titles[:5]) if occ.alternate_titles else ""
            
            label_text = f"{occ.code} | {occ.title}"
            if occ.description:
                # Take first 400 chars of description to avoid token limits
                desc_preview = occ.description[:400]
                if len(occ.description) > 400:
                    desc_preview += "..."
                label_text += f"\n{desc_preview}"
            
            if alt_text:
                label_text += f"\nAlternate titles: {alt_text}"
            
            labels[occ.code] = label_text
        
        return labels
    
    def generate_job_texts(self, occupation: Occupation, num_variants: int = 8) -> List[str]:
        """Generate synthetic job text variants from occupation data"""
        variants = []
        
        # Base patterns for job text generation
        patterns = [
            "{title} position available",
            "Seeking experienced {title}",
            "{title} role - {short_desc}",
            "Hiring: {title}",
            "{title} - {company_type} company",
            "Job opening: {title} - {short_desc}",
            "{title} opportunity - {short_desc}",
            "We are looking for a {title}"
        ]
        
        company_types = ["growing", "innovative", "established", "dynamic", "leading"]
        
        # Extract short description (first sentence)
        short_desc = occupation.description.split('.')[0] if occupation.description else ""
        if len(short_desc) > 100:
            short_desc = short_desc[:100] + "..."
        
        for i in range(num_variants):
            if i < len(patterns):
                pattern = patterns[i]
                company_type = random.choice(company_types)
                
                job_text = pattern.format(
                    title=occupation.title,
                    short_desc=short_desc,
                    company_type=company_type
                )
            else:
                # For additional variants, use title + partial description
                job_text = f"{occupation.title} - {short_desc}"
            
            variants.append(job_text)
        
        return variants
    
    def create_training_pairs(self, occupations: List[Occupation], 
                            labels: Dict[str, str]) -> Dict[str, List[Dict]]:
        """Generate positive and negative training pairs"""
        positive_pairs = []
        negative_pairs = []
        
        occupation_codes = [occ.code for occ in occupations]
        
        for occupation in occupations:
            # Generate multiple job text variants for this occupation
            job_variants = self.generate_job_texts(occupation)
            
            for job_text in job_variants:
                # Positive pair: job text -> correct occupation
                positive_pairs.append({
                    "job_text": job_text,
                    "occupation_code": occupation.code,
                    "label_text": labels[occupation.code],
                    "label": 1
                })
                
                # Negative pair: job text -> random wrong occupation
                wrong_codes = [code for code in occupation_codes if code != occupation.code]
                wrong_code = random.choice(wrong_codes)
                
                negative_pairs.append({
                    "job_text": job_text,
                    "occupation_code": wrong_code,
                    "label_text": labels[wrong_code],
                    "label": 0
                })
        
        print(f"Generated {len(positive_pairs)} positive pairs")
        print(f"Generated {len(negative_pairs)} negative pairs")
        
        return {
            "positive": positive_pairs,
            "negative": negative_pairs
        }
    
    def create_train_val_split(self, training_pairs: Dict[str, List[Dict]], 
                             val_split: float = 0.2) -> Tuple[List[Dict], List[Dict]]:
        """Create train/validation splits"""
        all_pairs = training_pairs["positive"] + training_pairs["negative"]
        random.shuffle(all_pairs)
        
        split_idx = int(len(all_pairs) * (1 - val_split))
        train_pairs = all_pairs[:split_idx]
        val_pairs = all_pairs[split_idx:]
        
        print(f"Train set: {len(train_pairs)} pairs")
        print(f"Validation set: {len(val_pairs)} pairs")
        
        return train_pairs, val_pairs
    
    def save_datasets(self, occupations: List[Occupation], labels: Dict[str, str],
                     train_pairs: List[Dict], val_pairs: List[Dict]):
        """Save all datasets to files"""
        
        # Save occupation labels for inference
        with open(self.output_dir / "labels.jsonl", "w", encoding="utf-8") as f:
            for occ in occupations:
                f.write(json.dumps({
                    "code": occ.code,
                    "title": occ.title,
                    "text": labels[occ.code]
                }, ensure_ascii=False) + "\n")
        
        # Save training pairs
        with open(self.output_dir / "train_pairs.jsonl", "w", encoding="utf-8") as f:
            for pair in train_pairs:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
        
        with open(self.output_dir / "val_pairs.jsonl", "w", encoding="utf-8") as f:
            for pair in val_pairs:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
        
        # Save summary statistics
        stats = {
            "total_occupations": len(occupations),
            "train_pairs": len(train_pairs),
            "val_pairs": len(val_pairs),
            "positive_ratio": sum(1 for p in train_pairs if p["label"] == 1) / len(train_pairs)
        }
        
        with open(self.output_dir / "dataset_stats.json", "w") as f:
            json.dump(stats, f, indent=2)
        
        print(f"Datasets saved to {self.output_dir}")
        print(f"Statistics: {stats}")
    
    def run_pipeline(self):
        """Execute the full data preparation pipeline"""
        print("🚀 Starting O*NET data preparation pipeline...")
        
        # Step 1: Extract occupations from database
        occupations = self.extract_occupations()
        
        # Step 2: Create label texts
        labels = self.create_label_texts(occupations)
        
        # Step 3: Generate training pairs
        training_pairs = self.create_training_pairs(occupations, labels)
        
        # Step 4: Create train/validation splits
        train_pairs, val_pairs = self.create_train_val_split(training_pairs)
        
        # Step 5: Save all datasets
        self.save_datasets(occupations, labels, train_pairs, val_pairs)
        
        print("✅ Data preparation pipeline completed!")

if __name__ == "__main__":
    random.seed(42)  # For reproducible results
    preparator = ONETDataPreparator()
    preparator.run_pipeline()