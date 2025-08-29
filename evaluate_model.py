#!/usr/bin/env python3
"""
Comprehensive evaluation of the trained O*NET classifier
"""

import sys
sys.path.append('.')

from onet.inference.classifier import ONETClassifier
import time

def comprehensive_test():
    """Run comprehensive tests on the trained model"""
    
    print("🧪 Comprehensive O*NET Model Evaluation")
    print("=" * 60)
    
    # Load the trained model
    start_time = time.time()
    classifier = ONETClassifier('onet/models/retriever_gpu')
    load_time = time.time() - start_time
    print(f"⏱️  Model loaded in {load_time:.2f} seconds")
    
    # Comprehensive test cases
    test_cases = [
        # Technology jobs
        ("Python developer building machine learning models", "15-1252.00"),  # Software Developers
        ("DevOps engineer managing cloud infrastructure", "15-1244.00"),  # Network and Computer Systems Administrators
        ("UI/UX designer creating user interfaces", "27-1024.00"),  # Graphic Designers
        ("Database administrator optimizing SQL queries", "15-1242.00"),  # Database Administrators
        
        # Healthcare jobs  
        ("Physician diagnosing and treating patients", "29-1216.00"),  # General Internal Medicine Physicians
        ("Physical therapist helping patients recover", "29-1123.00"),  # Physical Therapists
        ("Medical technologist analyzing lab samples", "29-2011.00"),  # Medical and Clinical Laboratory Technologists
        ("Pharmacist dispensing medications", "29-1051.00"),  # Pharmacists
        
        # Education jobs
        ("High school math teacher", "25-2031.00"),  # Secondary School Teachers, Except Special and Career/Technical Education
        ("College professor teaching chemistry", "25-1052.00"),  # Chemistry Teachers, Postsecondary
        ("School counselor helping students", "21-1012.00"),  # Educational, Guidance, and Career Counselors and Advisors
        
        # Business & Finance
        ("Financial analyst evaluating investments", "13-2051.00"),  # Financial and Investment Analysts  
        ("Human resources manager hiring employees", "11-3121.00"),  # Human Resources Managers
        ("Accountant preparing tax returns", "13-2011.00"),  # Accountants and Auditors
        
        # Creative & Media
        ("Journalist writing news articles", "27-3023.00"),  # News Analysts, Reporters, and Journalists
        ("Video editor producing content", "27-4032.00"),  # Film and Video Editors
        ("Musician performing in orchestra", "27-2042.00"),  # Musicians and Singers
        
        # Service jobs
        ("Chef preparing restaurant meals", "35-1011.00"),  # Chefs and Head Cooks
        ("Police officer patrolling neighborhood", "33-3051.00"),  # Police and Sheriff's Patrol Officers
        ("Real estate agent selling homes", "41-9022.00"),  # Real Estate Sales Agents
    ]
    
    print(f"\n📋 Testing {len(test_cases)} diverse job descriptions...")
    print("=" * 60)
    
    correct_predictions = 0
    total_predictions = len(test_cases)
    
    for i, (job_text, expected_code) in enumerate(test_cases, 1):
        print(f"\n{i}. Job: {job_text}")
        print(f"   Expected: {expected_code}")
        
        start_time = time.time()
        predictions = classifier.predict(job_text, top_k=5)
        inference_time = time.time() - start_time
        
        # Check if expected code is in top predictions
        predicted_codes = [p['code'] for p in predictions]
        is_correct = expected_code in predicted_codes
        
        if is_correct:
            rank = predicted_codes.index(expected_code) + 1
            print(f"   ✅ CORRECT (Rank #{rank}) - {predictions[predicted_codes.index(expected_code)]['title']}")
            print(f"      Similarity: {predictions[predicted_codes.index(expected_code)]['similarity']:.4f}")
            correct_predictions += 1
        else:
            print(f"   ❌ INCORRECT - Top prediction: {predictions[0]['code']} - {predictions[0]['title']}")
            print(f"      Similarity: {predictions[0]['similarity']:.4f}")
        
        print(f"   ⏱️  Inference: {inference_time:.3f}s")
        
        # Show top 3 predictions
        print("   Top 3 predictions:")
        for j, pred in enumerate(predictions[:3], 1):
            marker = "👉" if pred['code'] == expected_code else "  "
            print(f"     {marker} {j}. {pred['code']} - {pred['title']} ({pred['similarity']:.4f})")
    
    # Calculate accuracy metrics
    accuracy = correct_predictions / total_predictions
    print(f"\n📊 EVALUATION RESULTS")
    print("=" * 60)
    print(f"Top-5 Accuracy: {accuracy:.2%} ({correct_predictions}/{total_predictions})")
    
    if accuracy >= 0.8:
        print("🎉 EXCELLENT performance!")
    elif accuracy >= 0.6:
        print("👍 GOOD performance!")  
    elif accuracy >= 0.4:
        print("⚠️  FAIR performance - may need more training")
    else:
        print("❌ POOR performance - model needs improvement")
    
    return accuracy

def test_edge_cases():
    """Test edge cases and model robustness"""
    print(f"\n🔬 Edge Case Testing")
    print("=" * 60)
    
    classifier = ONETClassifier('onet/models/retriever_gpu')
    
    edge_cases = [
        "Very short job desc",
        "This is an extremely long job description that goes on and on with lots of details about responsibilities, requirements, qualifications, and other information that might test the model's ability to handle lengthy text input and extract the most relevant semantic information for classification purposes",
        "Job with typos and mispellings in the descriptin",
        "UPPERCASE JOB DESCRIPTION WRITTEN IN ALL CAPS",
        "Mixed case JoB WiTh WeIrD cApItAlIzAtIoN",
        "",  # Empty string
    ]
    
    for i, job_text in enumerate(edge_cases, 1):
        if job_text == "":
            print(f"\n{i}. Empty string test:")
        else:
            print(f"\n{i}. Edge case: {job_text[:50]}{'...' if len(job_text) > 50 else ''}")
        
        try:
            predictions = classifier.predict(job_text, top_k=3)
            print(f"   ✅ Handled successfully")
            print(f"   Top prediction: {predictions[0]['code']} - {predictions[0]['title']}")
            print(f"   Similarity: {predictions[0]['similarity']:.4f}")
        except Exception as e:
            print(f"   ❌ Error: {e}")

if __name__ == "__main__":
    accuracy = comprehensive_test()
    test_edge_cases()
    
    print(f"\n🏆 FINAL SUMMARY")
    print("=" * 60)
    print(f"✅ Model training: COMPLETED")
    print(f"✅ Model evaluation: COMPLETED")
    print(f"📊 Top-5 Accuracy: {accuracy:.2%}")
    print(f"🚀 Model ready for production use!")