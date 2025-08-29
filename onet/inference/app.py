#!/usr/bin/env python3
"""
O*NET Classification API
FastAPI server for job description and resume classification using O*NET codes.
"""

import sys
sys.path.append('.')

import time
import traceback
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from onet.inference.classifier import ONETClassifier
from onet.inference.resume_classifier import ResumeClassifier

# Global classifier instances (loaded once at startup)
job_classifier = None
resume_classifier = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize models at startup"""
    global job_classifier, resume_classifier
    
    print("🚀 Loading O*NET classifiers...")
    
    try:
        # Initialize job classifier
        job_classifier = ONETClassifier("onet/models/retriever_gpu")
        print("✅ Job classifier loaded")
        
        # Initialize resume classifier  
        resume_classifier = ResumeClassifier("onet/models/retriever_gpu")
        print("✅ Resume classifier loaded")
        
        print("🎯 API server ready!")
        
    except Exception as e:
        print(f"❌ Error loading classifiers: {e}")
        traceback.print_exc()
        raise
    
    yield
    
    print("🛑 Shutting down...")

# Create FastAPI app with lifespan
app = FastAPI(
    title="O*NET Classification API",
    description="Classify job descriptions and resume work experiences using O*NET occupation codes",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response Models
class JobClassificationRequest(BaseModel):
    text: str = Field(..., description="Job description text to classify")
    k: int = Field(default=10, ge=1, le=50, description="Number of top results to return")
    threshold: float = Field(default=0.0, ge=0.0, le=1.0, description="Minimum confidence threshold")

class ResumeTextRequest(BaseModel):
    resume_text: str = Field(..., description="Full resume text content")
    extract_all: bool = Field(default=True, description="Extract all work experiences")
    min_confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="Minimum confidence threshold")
    top_k: int = Field(default=5, ge=1, le=20, description="Top-k predictions per experience")

class BatchItem(BaseModel):
    type: str = Field(..., description="Type: 'job' or 'resume_text'")
    text: str = Field(..., description="Text content to classify")

class BatchRequest(BaseModel):
    items: List[BatchItem] = Field(..., description="List of items to classify")
    job_k: int = Field(default=5, description="Top-k for job classifications")
    resume_min_confidence: float = Field(default=0.5, description="Min confidence for resume extraction")

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "job_classifier": job_classifier is not None,
        "resume_classifier": resume_classifier is not None,
        "timestamp": time.time()
    }

# Job classification endpoints
@app.post("/classify/job")
async def classify_job(request: JobClassificationRequest):
    """Classify a job description"""
    
    if job_classifier is None:
        raise HTTPException(status_code=503, detail="Job classifier not available")
    
    start_time = time.time()
    
    try:
        # Get predictions
        predictions = job_classifier.predict(request.text, top_k=request.k)
        
        # Apply threshold filter
        if request.threshold > 0:
            predictions = [p for p in predictions if p["similarity"] >= request.threshold]
        
        processing_time = (time.time() - start_time) * 1000
        
        return {
            "candidates": predictions,
            "total_candidates": len(predictions),
            "processing_time_ms": round(processing_time, 1),
            "query_length": len(request.text),
            "threshold_applied": request.threshold
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification error: {str(e)}")

# Resume classification endpoints
@app.post("/classify/resume")
async def classify_resume_file(
    file: UploadFile = File(..., description="Resume file (PDF, DOCX, TXT)"),
    extract_all: bool = Form(default=True, description="Extract all work experiences"),
    min_confidence: float = Form(default=0.5, description="Minimum confidence threshold"),
    top_k: int = Form(default=5, description="Top-k predictions per experience")
):
    """Classify resume from uploaded file"""
    
    if resume_classifier is None:
        raise HTTPException(status_code=503, detail="Resume classifier not available")
    
    # Validate file type
    allowed_extensions = {'.pdf', '.docx', '.txt'}
    file_extension = Path(file.filename or "").suffix.lower()
    
    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type: {file_extension}. Allowed: {allowed_extensions}"
        )
    
    # Check file size (10MB limit)
    max_size = 10 * 1024 * 1024  # 10MB
    
    try:
        # Read file content
        file_content = await file.read()
        
        if len(file_content) > max_size:
            raise HTTPException(status_code=400, detail="File too large (max 10MB)")
        
        if len(file_content) == 0:
            raise HTTPException(status_code=400, detail="Empty file")
        
        # Classify resume
        analysis = resume_classifier.classify_bytes(
            file_content, 
            file.filename or "resume.txt",
            extract_all=extract_all,
            min_confidence=min_confidence,
            top_k=top_k
        )
        
        # Format for API response
        result = resume_classifier.format_analysis_for_api(analysis)
        result["file_info"] = {
            "filename": file.filename,
            "size_bytes": len(file_content),
            "extension": file_extension
        }
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Resume processing error: {str(e)}")

@app.post("/classify/resume/text")
async def classify_resume_text(request: ResumeTextRequest):
    """Classify resume from text content"""
    
    if resume_classifier is None:
        raise HTTPException(status_code=503, detail="Resume classifier not available")
    
    try:
        # Classify resume
        analysis = resume_classifier.classify_text(
            request.resume_text,
            extract_all=request.extract_all,
            min_confidence=request.min_confidence,
            top_k=request.top_k
        )
        
        # Format for API response
        return resume_classifier.format_analysis_for_api(analysis)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Resume processing error: {str(e)}")

# Batch processing endpoint
@app.post("/classify/batch")
async def classify_batch(request: BatchRequest):
    """Batch classification of multiple items"""
    
    if job_classifier is None or resume_classifier is None:
        raise HTTPException(status_code=503, detail="Classifiers not available")
    
    if len(request.items) > 100:
        raise HTTPException(status_code=400, detail="Too many items (max 100)")
    
    start_time = time.time()
    results = []
    
    try:
        for i, item in enumerate(request.items):
            item_start = time.time()
            
            if item.type == "job":
                # Job classification
                predictions = job_classifier.predict(item.text, top_k=request.job_k)
                
                result = {
                    "index": i,
                    "type": "job",
                    "candidates": predictions,
                    "processing_time_ms": round((time.time() - item_start) * 1000, 1)
                }
                
            elif item.type == "resume_text":
                # Resume text classification
                analysis = resume_classifier.classify_text(
                    item.text,
                    min_confidence=request.resume_min_confidence
                )
                
                result = {
                    "index": i,
                    "type": "resume_text",
                    "analysis": resume_classifier.format_analysis_for_api(analysis),
                    "processing_time_ms": round((time.time() - item_start) * 1000, 1)
                }
                
            else:
                result = {
                    "index": i,
                    "type": item.type,
                    "error": f"Unsupported type: {item.type}",
                    "processing_time_ms": 0.0
                }
            
            results.append(result)
        
        total_time = (time.time() - start_time) * 1000
        
        return {
            "results": results,
            "total_items": len(results),
            "successful_items": len([r for r in results if "error" not in r]),
            "processing_time_ms": round(total_time, 1)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch processing error: {str(e)}")

# Model information endpoints
@app.get("/info/model")
async def model_info():
    """Get model information"""
    
    info = {
        "job_classifier": {
            "available": job_classifier is not None,
            "model_path": "onet/models/retriever_gpu",
            "supported_formats": ["text"]
        },
        "resume_classifier": {
            "available": resume_classifier is not None,
            "supported_file_formats": ["pdf", "docx", "txt"] if resume_classifier else [],
            "max_file_size_mb": 10
        }
    }
    
    if job_classifier is not None:
        info["job_classifier"]["total_occupations"] = len(job_classifier.occupations)
    
    return info

@app.get("/info/occupations")  
async def occupation_info():
    """Get information about available occupations"""
    
    if job_classifier is None:
        raise HTTPException(status_code=503, detail="Job classifier not available")
    
    # Get sample of occupations
    sample_occupations = job_classifier.occupations[:20]
    
    return {
        "total_occupations": len(job_classifier.occupations),
        "sample_occupations": [
            {
                "code": occ["code"],
                "title": occ["title"],
                "description": occ["text"][:100] + "..." if len(occ["text"]) > 100 else occ["text"]
            }
            for occ in sample_occupations
        ]
    }

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return {
        "error": "Endpoint not found",
        "message": "Check the API documentation for available endpoints",
        "available_endpoints": [
            "/classify/job",
            "/classify/resume", 
            "/classify/resume/text",
            "/classify/batch",
            "/info/model",
            "/info/occupations"
        ]
    }

if __name__ == "__main__":
    import uvicorn
    
    print("🚀 Starting O*NET Classification API server...")
    print("📚 API docs will be available at: http://localhost:8000/docs")
    
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )