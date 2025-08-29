# O*NET Classifier Implementation Plan

## Overview
Implement a comprehensive O*NET-SOC code classifier system using ModernBERT + LoRA with two primary objectives:
1. **Job Description Classification**: Classify job postings to O*NET occupation codes
2. **Resume Work Experience Classification**: Extract and classify work experience from resumes to O*NET occupation codes

## Phase 1: Data Preparation & Setup
### 1.1 Project Structure
```
slm/
├── onet/
│   ├── data/
│   │   ├── raw/           # O*NET database files
│   │   ├── processed/     # Cleaned & formatted data
│   │   ├── resumes/       # Resume datasets & samples
│   │   └── exports/       # ONNX models, embeddings
│   ├── database/
│   │   ├── docker-compose.yml
│   │   ├── migrations/    # Atlas migration files
│   │   ├── schema.sql     # Database schema
│   │   └── seed_data.py   # O*NET data loader
│   ├── training/
│   │   ├── prepare_data.py
│   │   ├── prepare_resume_data.py  # Resume work experience extraction
│   │   ├── train_retriever.py
│   │   └── export_model.py
│   ├── resume_parser/
│   │   ├── extractor.py   # Work experience extraction
│   │   ├── parser.py      # Resume parsing utilities
│   │   └── normalizer.py  # Text normalization
│   ├── inference/
│   │   ├── app.py         # FastAPI server
│   │   ├── job_classifier.py      # Job description classification
│   │   ├── resume_classifier.py   # Resume classification
│   │   └── utils.py
│   └── deployment/
│       ├── Dockerfile
│       └── lambda_handler.py
```

### 1.2 Dependencies
Add to pyproject.toml:
- `peft>=0.10.0` (LoRA)
- `onnx>=1.15.0` 
- `onnxruntime>=1.17.0`
- `faiss-cpu>=1.8.0`
- `fastapi>=0.104.0`
- `uvicorn>=0.24.0`
- `scikit-learn>=1.4.0`
- `psycopg>=3.1.0` (PostgreSQL adapter)
- `pdfplumber>=0.9.0` (PDF resume parsing)
- `python-docx>=1.1.0` (Word document parsing)
- `spacy>=3.7.0` (NLP for resume parsing)
- `python-multipart>=0.0.6` (FastAPI file uploads)

### 1.3 Database Setup
- Existing Docker Compose with PostgreSQL 17.5
- O*NET data ingestion via Docker container with psql

### 1.4 Data Acquisition & Ingestion
**Data Status:**
- ✅ O*NET 30.0 Oracle SQL files downloaded to `data/onet/db_30_0_oracle/`
- ✅ Ingestion scripts: `onet.sh` and `execute-db.sh` ready

**Ingestion Process:**
Uses existing bash scripts that execute Oracle SQL files via psql:

1. **onet.sh** - Main orchestrator script that:
   - Iterates through all `.sql` files in `data/onet/db_30_0_oracle/`
   - Calls `execute-db.sh` for each file
   
2. **execute-db.sh** - Executes individual SQL files:
   - Connects to PostgreSQL (Database: `slm`, User: `slm_user`)
   - Runs Oracle SQL via `psql` command

**Docker Container for Ingestion:**
Need PostgreSQL client container with compatible psql version:

```dockerfile
# onet/database/Dockerfile.ingest
FROM postgres:17.5-bookworm

# Copy scripts and data
COPY onet.sh execute-db.sh /scripts/
COPY data/ /data/

WORKDIR /scripts
RUN chmod +x onet.sh execute-db.sh

# Environment for database connection
ENV POSTGRES_DB=slm
ENV POSTGRES_USER=slm_user  
ENV POSTGRES_PASSWORD=secret12345

CMD ["./onet.sh"]
```

**Run Ingestion:**
```bash
# Build ingestion container
docker build -f onet/database/Dockerfile.ingest -t onet-ingest .

# Run ingestion (connect to existing postgres service)
docker run --rm --network slm_slm onet-ingest
```

## Phase 2: Model Training
### 2.1 Data Processing
- Build label text combining title + description + alt titles
- Generate training pairs (positive/negative)
- Create train/validation splits

### 2.2 Model Architecture
- Base: ModernBERT-base (encoder-only)
- Fine-tuning: LoRA on query/value + MLP layers
- Training: Contrastive bi-encoder with in-batch negatives

### 2.3 Training Pipeline
- Implement training loop with proper evaluation
- Save checkpoints and metrics
- Export final model to ONNX with INT8 quantization

## Phase 2B: Resume Processing Pipeline
### 2B.1 Resume Parsing System
- **Document Format Support**: PDF, DOCX, TXT resume formats
- **Work Experience Extraction**: Parse employment history sections
- **Text Normalization**: Clean and standardize job titles and descriptions
- **Date Range Extraction**: Identify employment periods
- **Company Name Extraction**: Extract employer information

### 2B.2 Work Experience Data Structure
```python
WorkExperience = {
    "job_title": str,           # e.g., "Senior Software Engineer"
    "company": str,             # e.g., "Google Inc."
    "description": str,         # Job duties and responsibilities
    "start_date": str,          # e.g., "2020-01"
    "end_date": str,           # e.g., "2023-05" or "Present"
    "duration_months": int,     # Calculated duration
    "raw_text": str            # Original extracted text
}
```

### 2B.3 Resume Training Data Augmentation
- **Synthetic Resume Generation**: Create training data from O*NET job descriptions
- **Real Resume Dataset**: Collect anonymized resume samples (if available)
- **Work Experience Pairs**: Generate positive/negative classification pairs
- **Multi-job Resumes**: Handle resumes with multiple work experiences

### 2B.4 Resume Classification Strategy
- **Experience-Level Classification**: Each work experience → O*NET code
- **Resume-Level Aggregation**: Primary occupation + career progression analysis
- **Confidence Scoring**: Rate classification certainty per experience
- **Career Path Analysis**: Identify occupation transitions over time

## Phase 3: Inference System
### 3.1 Retriever Implementation
- ONNX runtime inference (CPU-optimized)
- PostgreSQL + pgvector for vector similarity search
- FastAPI endpoint with database-backed predictions
- Hybrid approach: pgvector for exact search, optional FAISS for speed

### 3.2 API Design

#### 3.2.1 Job Description Classification
```python
POST /classify/job
{
  "text": "Software Engineer developing web applications",
  "k": 10,  # top-k results
  "threshold": 0.8  # confidence threshold
}

Response:
{
  "candidates": [
    {"code": "15-1252.00", "title": "Software Developers", "score": 0.94},
    ...
  ],
  "processing_time_ms": 150
}
```

#### 3.2.2 Resume Classification
```python
POST /classify/resume
{
  "file": <uploaded_file>,  # PDF/DOCX resume
  "extract_all": true,      # Extract all work experiences
  "min_confidence": 0.7     # Minimum confidence threshold
}

Response:
{
  "work_experiences": [
    {
      "job_title": "Senior Software Engineer",
      "company": "Tech Corp",
      "duration": "2020-01 to 2023-05",
      "duration_months": 40,
      "classification": {
        "code": "15-1252.00",
        "title": "Software Developers", 
        "confidence": 0.91
      },
      "raw_text": "Senior Software Engineer at Tech Corp..."
    },
    ...
  ],
  "primary_occupation": {
    "code": "15-1252.00",
    "title": "Software Developers",
    "years_experience": 3.3
  },
  "career_progression": [
    {"code": "15-1251.00", "years": 1.5},
    {"code": "15-1252.00", "years": 3.3}
  ],
  "processing_time_ms": 2500
}

POST /classify/resume/text
{
  "resume_text": "Full resume text content...",
  "extract_all": true,
  "min_confidence": 0.7
}
# Same response format as above
```

#### 3.2.3 Batch Processing
```python
POST /classify/batch
{
  "items": [
    {"type": "job", "text": "..."},
    {"type": "resume_text", "text": "..."},
    ...
  ]
}

Response:
{
  "results": [...],
  "processing_time_ms": 5200
}
```

## Phase 4: Deployment
### 4.1 Containerization
- Docker image with ONNX runtime
- Minimal dependencies for fast cold starts
- Model artifacts bundled in image

### 4.2 Serverless Options
- AWS Lambda (container image)
- Local development server
- Future: SageMaker Serverless for reranker

## Phase 5: Evaluation & Testing
### 5.1 Metrics
- Top-1, Top-3, Top-5 accuracy
- Hierarchical accuracy (major/minor groups)
- Inference latency benchmarks

### 5.2 Test Suite
- Unit tests for data processing
- Integration tests for API endpoints
- Performance benchmarks

## Phase 0: Database Infrastructure
### 0.1 PostgreSQL Setup
- ✅ Existing Docker Compose with PostgreSQL 17.5 on port 9432
- Database: `slm`, User: `slm_user`, Password: `secret12345`
- Network: `slm_slm`

### 0.2 Vector Extension Setup
Add pgvector extension for embedding storage:
```sql
-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Vector embeddings table (for fast retrieval)  
CREATE TABLE IF NOT EXISTS occupation_embeddings (
    occupation_code VARCHAR(10) PRIMARY KEY,
    embedding vector(768),  -- ModernBERT embedding dimension
    updated_at TIMESTAMP DEFAULT NOW()
);

-- Index for vector similarity search
CREATE INDEX IF NOT EXISTS idx_embeddings_vector 
ON occupation_embeddings USING ivfflat(embedding vector_cosine_ops);
```

### 0.3 O*NET Data Validation
After ingestion, validate O*NET tables exist:
- Check core tables from Oracle SQL files
- Verify data integrity and relationships
- Add custom indexes for ML workload optimization

## Implementation Order
1. **Database Setup**: PostgreSQL + pgvector extension + O*NET data ingestion
2. **Data Pipeline**: Query O*NET tables → training pairs generation
3. **Training**: ModernBERT + LoRA training pipeline
4. **Export**: ONNX conversion + quantization + embedding storage
5. **Resume Parser**: PDF/DOCX parsing + work experience extraction
6. **Resume Training**: Synthetic resume data + model adaptation
7. **Inference System**: FastAPI server with job + resume classification endpoints
8. **Deployment**: Docker + Lambda configuration  
9. **Testing**: Evaluation metrics + test suite for both job and resume classification

## Technical Decisions
- **ModernBERT**: Better than BERT for classification, 8k context window
- **LoRA**: Faster training, smaller adapters, easy deployment
- **ONNX + INT8**: CPU-optimized inference, serverless friendly
- **PostgreSQL + pgvector**: Persistent storage with vector similarity search
- **Docker ingestion**: PostgreSQL 17.5 client container for O*NET data loading
- **Oracle SQL compatibility**: Direct execution of O*NET Oracle format via psql
- **Bi-encoder**: Separates job encoding from label encoding for efficiency
- **Multi-format parsing**: PDF/DOCX/TXT support for comprehensive resume processing
- **SpaCy NLP**: Robust text processing for resume parsing and normalization
- **Experience-level classification**: Individual work experiences rather than full resume classification
- **Career progression tracking**: Temporal analysis of occupation changes over time

## Success Criteria

### Job Description Classification
- Top-1 accuracy > 75% on O*NET validation set
- Top-3 accuracy > 90% on diverse job descriptions
- Inference latency < 200ms for single prediction

### Resume Classification  
- Work experience extraction accuracy > 85% from PDF/DOCX resumes
- Top-1 accuracy > 70% for individual work experiences
- Top-3 accuracy > 85% for individual work experiences
- Resume processing time < 3 seconds per document
- Support for multi-page resumes with 10+ work experiences

### System Performance
- Model size < 500MB (deployable to Lambda)
- API handles 100 concurrent requests
- File upload support up to 10MB resume files
- Batch processing of 50+ items in single request

### Data Quality
- Parse 95%+ of standard resume formats successfully
- Extract work experience from 90%+ of employment sections
- Handle career gaps and overlapping employment periods
- Identify 85%+ of job title variations and company name formats