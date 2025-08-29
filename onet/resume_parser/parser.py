#!/usr/bin/env python3
"""
Resume Parser
Handles parsing of different resume formats (PDF, DOCX, TXT) and extracts raw text content.
"""

import io
import re
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass

try:
    import pdfplumber
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

@dataclass
class ParsedResume:
    """Container for parsed resume data"""
    raw_text: str
    format: str
    page_count: Optional[int] = None
    char_count: int = 0
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.char_count == 0:
            self.char_count = len(self.raw_text)
        if self.metadata is None:
            self.metadata = {}

class ResumeParser:
    """Main resume parsing class supporting multiple file formats"""
    
    def __init__(self):
        self.supported_formats = ['txt', 'pdf', 'docx']
        if not PDF_AVAILABLE:
            self.supported_formats.remove('pdf')
        if not DOCX_AVAILABLE:
            self.supported_formats.remove('docx')
    
    def parse_file(self, file_path: str) -> ParsedResume:
        """Parse a resume file and return structured content"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Resume file not found: {file_path}")
        
        extension = file_path.suffix.lower().lstrip('.')
        
        if extension not in self.supported_formats:
            raise ValueError(f"Unsupported file format: {extension}. Supported: {self.supported_formats}")
        
        if extension == 'pdf':
            return self._parse_pdf(file_path)
        elif extension == 'docx':
            return self._parse_docx(file_path)
        elif extension == 'txt':
            return self._parse_txt(file_path)
        else:
            raise ValueError(f"Unknown file format: {extension}")
    
    def parse_bytes(self, file_bytes: bytes, filename: str) -> ParsedResume:
        """Parse resume from bytes (useful for file uploads)"""
        extension = Path(filename).suffix.lower().lstrip('.')
        
        if extension not in self.supported_formats:
            raise ValueError(f"Unsupported file format: {extension}")
        
        if extension == 'pdf':
            return self._parse_pdf_bytes(file_bytes)
        elif extension == 'docx':
            return self._parse_docx_bytes(file_bytes)
        elif extension == 'txt':
            return self._parse_txt_bytes(file_bytes)
        else:
            raise ValueError(f"Unknown file format: {extension}")
    
    def _parse_pdf(self, file_path: Path) -> ParsedResume:
        """Parse PDF resume file"""
        if not PDF_AVAILABLE:
            raise ImportError("pdfplumber is required for PDF parsing. Install with: pip install pdfplumber")
        
        text_content = []
        page_count = 0
        
        with pdfplumber.open(file_path) as pdf:
            page_count = len(pdf.pages)
            
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    text_content.append(text)
        
        raw_text = '\n\n'.join(text_content)
        
        return ParsedResume(
            raw_text=raw_text,
            format='pdf',
            page_count=page_count,
            metadata={'file_path': str(file_path)}
        )
    
    def _parse_pdf_bytes(self, file_bytes: bytes) -> ParsedResume:
        """Parse PDF from bytes"""
        if not PDF_AVAILABLE:
            raise ImportError("pdfplumber is required for PDF parsing")
        
        text_content = []
        page_count = 0
        
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            page_count = len(pdf.pages)
            
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    text_content.append(text)
        
        raw_text = '\n\n'.join(text_content)
        
        return ParsedResume(
            raw_text=raw_text,
            format='pdf',
            page_count=page_count
        )
    
    def _parse_docx(self, file_path: Path) -> ParsedResume:
        """Parse DOCX resume file"""
        if not DOCX_AVAILABLE:
            raise ImportError("python-docx is required for DOCX parsing. Install with: pip install python-docx")
        
        doc = Document(file_path)
        paragraphs = []
        
        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if text:
                paragraphs.append(text)
        
        raw_text = '\n'.join(paragraphs)
        
        return ParsedResume(
            raw_text=raw_text,
            format='docx',
            page_count=1,  # DOCX doesn't have clear page boundaries
            metadata={'file_path': str(file_path)}
        )
    
    def _parse_docx_bytes(self, file_bytes: bytes) -> ParsedResume:
        """Parse DOCX from bytes"""
        if not DOCX_AVAILABLE:
            raise ImportError("python-docx is required for DOCX parsing")
        
        doc = Document(io.BytesIO(file_bytes))
        paragraphs = []
        
        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if text:
                paragraphs.append(text)
        
        raw_text = '\n'.join(paragraphs)
        
        return ParsedResume(
            raw_text=raw_text,
            format='docx',
            page_count=1
        )
    
    def _parse_txt(self, file_path: Path) -> ParsedResume:
        """Parse plain text resume file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                raw_text = f.read()
        except UnicodeDecodeError:
            # Try with latin-1 encoding as fallback
            with open(file_path, 'r', encoding='latin-1') as f:
                raw_text = f.read()
        
        return ParsedResume(
            raw_text=raw_text,
            format='txt',
            page_count=1,
            metadata={'file_path': str(file_path)}
        )
    
    def _parse_txt_bytes(self, file_bytes: bytes) -> ParsedResume:
        """Parse text from bytes"""
        try:
            raw_text = file_bytes.decode('utf-8')
        except UnicodeDecodeError:
            raw_text = file_bytes.decode('latin-1')
        
        return ParsedResume(
            raw_text=raw_text,
            format='txt',
            page_count=1
        )
    
    def validate_resume(self, parsed_resume: ParsedResume) -> Dict[str, Any]:
        """Validate parsed resume content and return quality metrics"""
        text = parsed_resume.raw_text
        
        validation_result = {
            'is_valid': True,
            'warnings': [],
            'metrics': {
                'char_count': len(text),
                'word_count': len(text.split()),
                'line_count': len(text.split('\n')),
                'has_contact_info': False,
                'has_experience_section': False,
                'has_education_section': False
            }
        }
        
        # Check for basic resume sections
        text_lower = text.lower()
        
        # Contact information patterns
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        phone_pattern = r'(\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})'
        
        if re.search(email_pattern, text) or re.search(phone_pattern, text):
            validation_result['metrics']['has_contact_info'] = True
        
        # Experience section indicators
        experience_keywords = [
            'experience', 'employment', 'work history', 'professional experience',
            'career summary', 'work experience', 'employment history'
        ]
        
        for keyword in experience_keywords:
            if keyword in text_lower:
                validation_result['metrics']['has_experience_section'] = True
                break
        
        # Education section indicators  
        education_keywords = ['education', 'academic', 'degree', 'university', 'college', 'school']
        
        for keyword in education_keywords:
            if keyword in text_lower:
                validation_result['metrics']['has_education_section'] = True
                break
        
        # Validation warnings
        if validation_result['metrics']['char_count'] < 500:
            validation_result['warnings'].append('Resume appears too short (< 500 characters)')
        
        if validation_result['metrics']['word_count'] < 100:
            validation_result['warnings'].append('Resume appears too short (< 100 words)')
        
        if not validation_result['metrics']['has_experience_section']:
            validation_result['warnings'].append('No clear work experience section detected')
        
        if not validation_result['metrics']['has_contact_info']:
            validation_result['warnings'].append('No contact information detected')
        
        # Mark as invalid if critical issues
        if (validation_result['metrics']['char_count'] < 200 or 
            validation_result['metrics']['word_count'] < 50):
            validation_result['is_valid'] = False
        
        return validation_result

def create_sample_resume_text() -> str:
    """Create a sample resume for testing purposes"""
    return """John Smith
Senior Software Engineer
john.smith@email.com | (555) 123-4567
LinkedIn: linkedin.com/in/johnsmith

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

Junior Developer | WebDev Solutions | Jan 2017 - May 2018
• Developed responsive websites using HTML, CSS, and JavaScript
• Maintained legacy PHP applications and performed bug fixes
• Assisted senior developers with database optimization tasks
• Learned modern development practices and version control with Git

EDUCATION

Bachelor of Science in Computer Science | State University | 2013-2016
• Relevant coursework: Data Structures, Algorithms, Database Systems
• GPA: 3.7/4.0

SKILLS
Programming: Python, JavaScript, Java, SQL, HTML/CSS
Frameworks: React, Node.js, Express, Django, Flask  
Databases: PostgreSQL, MongoDB, MySQL
Tools: Git, Docker, AWS, Jenkins, JIRA"""

if __name__ == "__main__":
    # Demo usage
    parser = ResumeParser()
    
    # Test with sample text
    sample_text = create_sample_resume_text()
    
    # Save sample as text file for testing
    sample_file = Path("sample_resume.txt")
    with open(sample_file, 'w') as f:
        f.write(sample_text)
    
    try:
        # Parse the sample file
        parsed = parser.parse_file(sample_file)
        validation = parser.validate_resume(parsed)
        
        print("🧪 Resume Parser Demo")
        print("=" * 40)
        print(f"Format: {parsed.format}")
        print(f"Character count: {parsed.char_count}")
        print(f"Page count: {parsed.page_count}")
        print(f"Valid: {validation['is_valid']}")
        print(f"Warnings: {len(validation['warnings'])}")
        
        if validation['warnings']:
            print("\nWarnings:")
            for warning in validation['warnings']:
                print(f"  - {warning}")
        
        print(f"\nMetrics:")
        for key, value in validation['metrics'].items():
            print(f"  {key}: {value}")
        
        print(f"\nFirst 200 characters:")
        print(f"'{parsed.raw_text[:200]}...'")
        
    finally:
        # Clean up
        if sample_file.exists():
            sample_file.unlink()
    
    print("\n✅ Resume parser demo completed!")