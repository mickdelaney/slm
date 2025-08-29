#!/usr/bin/env python3
"""
Resume Classifier
Integrates resume parsing with O*NET classification for work experience analysis.
"""

import sys
sys.path.append('.')

import json
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any, Union
from dataclasses import dataclass, asdict

from onet.resume_parser.parser import ResumeParser, ParsedResume
from onet.resume_parser.extractor import WorkExperienceExtractor, WorkExperience  
from onet.resume_parser.normalizer import TextNormalizer
from onet.inference.classifier import ONETClassifier

@dataclass
class ClassifiedWorkExperience:
    """Work experience with O*NET classification"""
    job_title: str
    company: str
    description: str
    start_date: str
    end_date: str
    duration_months: Optional[int]
    location: Optional[str]
    is_current: bool
    
    # Classification results
    classification: Dict[str, Any]  # Top prediction
    all_predictions: List[Dict[str, Any]]  # All top-k predictions
    confidence: float
    
    # Raw data
    raw_text: str
    normalized_text: str

@dataclass  
class ResumeAnalysis:
    """Complete resume analysis results"""
    # Parsing results
    format: str
    page_count: Optional[int]
    char_count: int
    parsing_time_ms: float
    
    # Work experiences
    work_experiences: List[ClassifiedWorkExperience]
    total_experiences: int
    
    # Career analysis
    primary_occupation: Optional[Dict[str, Any]]
    career_progression: List[Dict[str, Any]]
    total_experience_years: float
    
    # Processing metrics
    classification_time_ms: float
    total_processing_time_ms: float
    
    # Quality metrics
    parsing_quality: Dict[str, Any]
    classification_quality: Dict[str, Any]

class ResumeClassifier:
    """Main resume classification system"""
    
    def __init__(self, model_dir: str = "onet/models/retriever_gpu"):
        """Initialize resume classifier with trained model"""
        
        # Initialize components
        self.parser = ResumeParser()
        self.extractor = WorkExperienceExtractor()
        self.normalizer = TextNormalizer()
        self.onet_classifier = ONETClassifier(model_dir)
        
        print(f"✅ Resume classifier initialized")
        print(f"   📄 Supported formats: {self.parser.supported_formats}")
        print(f"   🧠 Using model: {model_dir}")
    
    def classify_file(self, file_path: str, **kwargs) -> ResumeAnalysis:
        """Classify resume from file path"""
        
        start_time = time.time()
        
        # Parse resume file
        parse_start = time.time()
        parsed_resume = self.parser.parse_file(file_path)
        parsing_time = (time.time() - parse_start) * 1000
        
        # Classify parsed resume
        analysis = self._classify_parsed_resume(parsed_resume, **kwargs)
        
        # Update timing
        analysis.parsing_time_ms = parsing_time
        analysis.total_processing_time_ms = (time.time() - start_time) * 1000
        
        return analysis
    
    def classify_bytes(self, file_bytes: bytes, filename: str, **kwargs) -> ResumeAnalysis:
        """Classify resume from bytes (for file uploads)"""
        
        start_time = time.time()
        
        # Parse resume bytes
        parse_start = time.time()
        parsed_resume = self.parser.parse_bytes(file_bytes, filename)
        parsing_time = (time.time() - parse_start) * 1000
        
        # Classify parsed resume
        analysis = self._classify_parsed_resume(parsed_resume, **kwargs)
        
        # Update timing
        analysis.parsing_time_ms = parsing_time
        analysis.total_processing_time_ms = (time.time() - start_time) * 1000
        
        return analysis
    
    def classify_text(self, resume_text: str, **kwargs) -> ResumeAnalysis:
        """Classify resume from text content"""
        
        start_time = time.time()
        
        # Create parsed resume from text
        from onet.resume_parser.parser import ParsedResume
        parsed_resume = ParsedResume(
            raw_text=resume_text,
            format='txt',
            page_count=1
        )
        
        # Classify parsed resume
        analysis = self._classify_parsed_resume(parsed_resume, **kwargs)
        
        # Update timing
        analysis.parsing_time_ms = 0.0  # No file parsing needed
        analysis.total_processing_time_ms = (time.time() - start_time) * 1000
        
        return analysis
    
    def _classify_parsed_resume(self, parsed_resume: ParsedResume, 
                               extract_all: bool = True,
                               min_confidence: float = 0.5,
                               top_k: int = 5) -> ResumeAnalysis:
        """Classify work experiences from parsed resume"""
        
        classify_start = time.time()
        
        # Validate resume
        validation = self.parser.validate_resume(parsed_resume)
        
        # Extract work experiences
        work_experiences = self.extractor.extract_experiences(parsed_resume.raw_text)
        
        # Filter by confidence if specified
        if min_confidence > 0:
            work_experiences = [
                exp for exp in work_experiences 
                if exp.confidence_score >= min_confidence
            ]
        
        # Classify each work experience
        classified_experiences = []
        
        for work_exp in work_experiences:
            classified_exp = self._classify_work_experience(work_exp, top_k)
            classified_experiences.append(classified_exp)
        
        classification_time = (time.time() - classify_start) * 1000
        
        # Analyze career progression
        primary_occupation, career_progression, total_years = self._analyze_career(classified_experiences)
        
        # Calculate quality metrics
        classification_quality = self._calculate_classification_quality(classified_experiences)
        
        return ResumeAnalysis(
            format=parsed_resume.format,
            page_count=parsed_resume.page_count,
            char_count=parsed_resume.char_count,
            parsing_time_ms=0.0,  # Will be set by calling method
            
            work_experiences=classified_experiences,
            total_experiences=len(classified_experiences),
            
            primary_occupation=primary_occupation,
            career_progression=career_progression,
            total_experience_years=total_years,
            
            classification_time_ms=classification_time,
            total_processing_time_ms=0.0,  # Will be set by calling method
            
            parsing_quality=validation,
            classification_quality=classification_quality
        )
    
    def _classify_work_experience(self, work_exp: WorkExperience, top_k: int = 5) -> ClassifiedWorkExperience:
        """Classify a single work experience"""
        
        # Create normalized text for classification
        normalized_text = self.normalizer.create_classification_text(
            work_exp.job_title, work_exp.company, work_exp.description
        )
        
        # Get O*NET predictions
        predictions = self.onet_classifier.predict(normalized_text, top_k=top_k)
        
        # Extract top prediction
        top_prediction = predictions[0] if predictions else {
            "code": "Unknown",
            "title": "Unknown Occupation", 
            "similarity": 0.0
        }
        
        return ClassifiedWorkExperience(
            job_title=work_exp.job_title,
            company=work_exp.company,
            description=work_exp.description,
            start_date=work_exp.start_date or "",
            end_date=work_exp.end_date or "",
            duration_months=work_exp.duration_months,
            location=work_exp.location,
            is_current=work_exp.is_current,
            
            classification={
                "code": top_prediction["code"],
                "title": top_prediction["title"],
                "confidence": top_prediction["similarity"]
            },
            all_predictions=predictions,
            confidence=top_prediction["similarity"],
            
            raw_text=work_exp.raw_text,
            normalized_text=normalized_text
        )
    
    def _analyze_career(self, experiences: List[ClassifiedWorkExperience]) -> Tuple[Optional[Dict], List[Dict], float]:
        """Analyze career progression and primary occupation"""
        
        if not experiences:
            return None, [], 0.0
        
        # Calculate total experience
        total_months = sum(exp.duration_months or 0 for exp in experiences)
        total_years = round(total_months / 12.0, 1)
        
        # Find primary occupation (most recent or longest)
        primary_exp = experiences[0]  # Most recent (experiences are sorted)
        primary_occupation = {
            "code": primary_exp.classification["code"],
            "title": primary_exp.classification["title"],
            "years_experience": round((primary_exp.duration_months or 0) / 12.0, 1),
            "confidence": primary_exp.confidence
        }
        
        # Analyze career progression (unique occupations over time)
        occupation_history = {}
        
        for exp in reversed(experiences):  # Reverse to chronological order
            code = exp.classification["code"]
            if code not in occupation_history:
                occupation_history[code] = {
                    "code": code,
                    "title": exp.classification["title"],
                    "months": 0,
                    "positions": 0
                }
            
            occupation_history[code]["months"] += exp.duration_months or 0
            occupation_history[code]["positions"] += 1
        
        # Convert to career progression list
        career_progression = []
        for occ_data in occupation_history.values():
            career_progression.append({
                "code": occ_data["code"],
                "title": occ_data["title"],
                "years": round(occ_data["months"] / 12.0, 1),
                "positions": occ_data["positions"]
            })
        
        # Sort by years of experience (descending)
        career_progression.sort(key=lambda x: x["years"], reverse=True)
        
        return primary_occupation, career_progression, total_years
    
    def _calculate_classification_quality(self, experiences: List[ClassifiedWorkExperience]) -> Dict[str, Any]:
        """Calculate classification quality metrics"""
        
        if not experiences:
            return {"quality_score": 0.0, "high_confidence_count": 0, "avg_confidence": 0.0}
        
        confidences = [exp.confidence for exp in experiences]
        avg_confidence = sum(confidences) / len(confidences)
        high_confidence_count = sum(1 for conf in confidences if conf >= 0.8)
        
        quality_score = (avg_confidence * 0.7) + (high_confidence_count / len(experiences) * 0.3)
        
        return {
            "quality_score": round(quality_score, 3),
            "avg_confidence": round(avg_confidence, 3),
            "high_confidence_count": high_confidence_count,
            "total_experiences": len(experiences),
            "high_confidence_ratio": round(high_confidence_count / len(experiences), 3)
        }
    
    def format_analysis_for_api(self, analysis: ResumeAnalysis) -> Dict[str, Any]:
        """Format analysis results for API response"""
        
        # Convert work experiences to API format
        api_experiences = []
        for exp in analysis.work_experiences:
            api_exp = {
                "job_title": exp.job_title,
                "company": exp.company,
                "duration": f"{exp.start_date} to {exp.end_date}",
                "duration_months": exp.duration_months,
                "classification": exp.classification,
                "confidence": round(exp.confidence, 4),
                "raw_text": exp.raw_text[:200] + "..." if len(exp.raw_text) > 200 else exp.raw_text
            }
            api_experiences.append(api_exp)
        
        return {
            "work_experiences": api_experiences,
            "primary_occupation": analysis.primary_occupation,
            "career_progression": analysis.career_progression,
            "summary": {
                "total_experiences": analysis.total_experiences,
                "total_experience_years": analysis.total_experience_years,
                "avg_confidence": analysis.classification_quality.get("avg_confidence", 0.0),
                "high_confidence_experiences": analysis.classification_quality.get("high_confidence_count", 0)
            },
            "processing_metrics": {
                "parsing_time_ms": round(analysis.parsing_time_ms, 1),
                "classification_time_ms": round(analysis.classification_time_ms, 1),
                "total_processing_time_ms": round(analysis.total_processing_time_ms, 1)
            },
            "document_info": {
                "format": analysis.format,
                "page_count": analysis.page_count,
                "char_count": analysis.char_count,
                "parsing_quality": analysis.parsing_quality
            }
        }

def demo_resume_classification():
    """Demonstrate resume classification with sample text"""
    
    sample_resume_text = """John Smith
Senior Software Engineer
john.smith@email.com | (555) 123-4567

PROFESSIONAL EXPERIENCE

Senior Software Engineer | Tech Corp | Jan 2020 - Present  
• Developed and maintained web applications using Python, JavaScript, and React
• Led a team of 4 developers on multiple projects, improving delivery time by 30%
• Implemented CI/CD pipelines and automated testing, reducing bugs by 40%
• Collaborated with product managers and designers on feature requirements

Software Engineer | StartupXYZ | Jun 2018 - Dec 2019
• Built REST APIs and microservices using Node.js and Express  
• Worked with PostgreSQL and MongoDB databases for data storage
• Participated in agile development processes and daily standups
• Contributed to open-source projects and company technical blog

Data Analyst | Analytics Inc | Jan 2017 - May 2018
• Analyzed customer data and created reports for business stakeholders
• Built dashboards and visualizations using Tableau and Power BI
• Performed statistical analysis to identify trends and patterns
• Collaborated with marketing team on campaign effectiveness studies

EDUCATION
Bachelor of Science in Computer Science | State University | 2013-2016"""
    
    print("🎯 Resume Classification Demo")
    print("=" * 60)
    
    try:
        # Initialize classifier
        classifier = ResumeClassifier()
        
        # Classify sample resume
        print("📄 Analyzing sample resume...")
        analysis = classifier.classify_text(sample_resume_text)
        
        # Format for display
        api_result = classifier.format_analysis_for_api(analysis)
        
        print(f"\n📊 Classification Results:")
        print(f"   Total experiences: {api_result['summary']['total_experiences']}")
        print(f"   Total years experience: {api_result['summary']['total_experience_years']}")
        print(f"   Average confidence: {api_result['summary']['avg_confidence']:.3f}")
        print(f"   High confidence experiences: {api_result['summary']['high_confidence_experiences']}")
        
        print(f"\n🎯 Primary Occupation:")
        if analysis.primary_occupation:
            print(f"   {analysis.primary_occupation['code']} - {analysis.primary_occupation['title']}")
            print(f"   Confidence: {analysis.primary_occupation['confidence']:.3f}")
        
        print(f"\n📈 Career Progression:")
        for i, career in enumerate(analysis.career_progression, 1):
            print(f"   {i}. {career['code']} - {career['title']}")
            print(f"      Years: {career['years']}, Positions: {career['positions']}")
        
        print(f"\n💼 Work Experiences:")
        for i, exp in enumerate(analysis.work_experiences, 1):
            print(f"\n   {i}. {exp.job_title} at {exp.company}")
            print(f"      Duration: {exp.start_date} to {exp.end_date}")
            print(f"      Classification: {exp.classification['code']} - {exp.classification['title']}")
            print(f"      Confidence: {exp.confidence:.3f}")
        
        print(f"\n⏱️  Processing Metrics:")
        print(f"   Classification time: {analysis.classification_time_ms:.1f}ms")
        print(f"   Total processing time: {analysis.total_processing_time_ms:.1f}ms")
        
    except Exception as e:
        print(f"❌ Error during demo: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    demo_resume_classification()