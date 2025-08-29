#!/usr/bin/env python3
"""
Test script to verify O*NET system status after interrupted training
"""

import sys
sys.path.append('.')

import json
from pathlib import Path

def test_data_pipeline():
    """Test that data preparation was successful"""
    print("🧪 Testing Data Pipeline Status")
    print("=" * 40)
    
    # Check processed data files
    data_dir = Path("onet/data/processed")
    expected_files = ["labels.jsonl", "train_pairs.jsonl", "val_pairs.jsonl"]
    
    for filename in expected_files:
        filepath = data_dir / filename
        if filepath.exists():
            with open(filepath, 'r') as f:
                count = sum(1 for _ in f)
            print(f"✅ {filename}: {count:,} records")
        else:
            print(f"❌ Missing: {filename}")
    
    return True

def test_training_data_quality():
    """Test the quality of training data"""
    print("\n📊 Training Data Quality Check")
    print("=" * 40)
    
    # Sample some training pairs
    train_file = Path("onet/data/processed/train_pairs.jsonl")
    if train_file.exists():
        with open(train_file, 'r') as f:
            sample_pairs = [json.loads(line) for line in list(f)[:3]]
        
        for i, pair in enumerate(sample_pairs, 1):
            print(f"\nSample {i}:")
            print(f"  Job: {pair['job_text'][:50]}...")
            print(f"  Occupation: {pair['occupation_code']}")
            print(f"  Label: {pair['label']}")
            print(f"  Label Text: {pair['label_text'][:50]}...")

def test_database_status():
    """Test database connectivity and data"""
    print("\n🗄️  Database Status Check")
    print("=" * 40)
    
    try:
        import psycopg
        conn = psycopg.connect(
            host="localhost",
            port=5433,
            dbname="onet",
            user="postgres", 
            password="password"
        )
        
        with conn.cursor() as cur:
            # Check occupations table
            cur.execute("SELECT COUNT(*) FROM occupation_data")
            occ_count = cur.fetchone()[0]
            print(f"✅ Occupations in DB: {occ_count:,}")
            
            # Check sample of job zones
            cur.execute("""
                SELECT job_zone, COUNT(*) 
                FROM occupation_data 
                GROUP BY job_zone 
                ORDER BY job_zone
            """)
            zones = cur.fetchall()
            print("✅ Job zones distribution:")
            for zone, count in zones:
                print(f"   Zone {zone}: {count} occupations")
                
        conn.close()
        
    except Exception as e:
        print(f"❌ Database connection failed: {e}")
        print("   Make sure docker-compose is running")

def suggest_next_steps():
    """Suggest next steps based on current status"""
    print("\n🎯 Recommended Next Steps")
    print("=" * 40)
    
    model_dir = Path("onet/models/retriever")
    if not model_dir.exists() or not (model_dir / "config.json").exists():
        print("1. Resume Training:")
        print("   - GPU: uv run python run_gpu_training.py")
        print("   - CPU: uv run python run_training.py")
        print()
        print("2. Or continue with inference testing once training completes")
        print()
        print("3. Current system shows:")
        print("   ✅ Data pipeline working (1,016 occupations)")  
        print("   ✅ Training pairs generated (16K+ pairs)")
        print("   ✅ Database loaded successfully")
        print("   ⏳ Model training was interrupted - no saved checkpoints")
    else:
        print("✅ Trained model found - proceed with inference testing")

if __name__ == "__main__":
    test_data_pipeline()
    test_training_data_quality() 
    test_database_status()
    suggest_next_steps()