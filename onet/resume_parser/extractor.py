#!/usr/bin/env python3
"""
Work Experience Extractor
Extracts structured work experience information from parsed resume text.
"""

import re
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime, date
import calendar

@dataclass
class WorkExperience:
    """Structured work experience data"""
    job_title: str
    company: str
    description: str
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    duration_months: Optional[int] = None
    location: Optional[str] = None
    is_current: bool = False
    raw_text: str = ""
    confidence_score: float = 0.0

    def __post_init__(self):
        """Calculate duration if dates are provided"""
        if self.start_date and self.end_date and not self.duration_months:
            self.duration_months = self._calculate_duration()
    
    def _calculate_duration(self) -> Optional[int]:
        """Calculate duration in months between start and end dates"""
        try:
            start = self._parse_date(self.start_date)
            end = self._parse_date(self.end_date) if not self.is_current else datetime.now().date()
            
            if start and end:
                years = end.year - start.year
                months = end.month - start.month
                total_months = years * 12 + months
                return max(1, total_months)  # Minimum 1 month
            
        except Exception:
            pass
        
        return None
    
    def _parse_date(self, date_str: str) -> Optional[date]:
        """Parse various date formats"""
        if not date_str or date_str.lower() in ['present', 'current', 'now']:
            return datetime.now().date()
        
        # Common date patterns
        patterns = [
            r'(\w+)\s+(\d{4})',  # "Jan 2020", "January 2020"
            r'(\d{1,2})/(\d{4})', # "01/2020"  
            r'(\d{4})-(\d{1,2})', # "2020-01"
            r'(\d{4})',           # "2020"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, date_str)
            if match:
                try:
                    if len(match.groups()) == 2:
                        month_str, year_str = match.groups()
                        year = int(year_str)
                        
                        # Parse month
                        if month_str.isdigit():
                            month = int(month_str)
                        else:
                            # Convert month name to number
                            month_name = month_str.lower()[:3]
                            month_map = {name.lower()[:3]: num for num, name in enumerate(calendar.month_name) if name}
                            month = month_map.get(month_name, 1)
                        
                        return date(year, month, 1)
                    
                    elif len(match.groups()) == 1:
                        year = int(match.groups()[0])
                        return date(year, 1, 1)
                        
                except (ValueError, KeyError):
                    continue
        
        return None

class WorkExperienceExtractor:
    """Extract work experience from resume text using pattern matching and heuristics"""
    
    def __init__(self):
        # Common section headers for work experience
        self.experience_headers = [
            r'professional\s+experience',
            r'work\s+experience', 
            r'employment\s+history',
            r'career\s+history',
            r'experience',
            r'employment',
            r'work\s+history',
            r'professional\s+background',
            r'career\s+summary',
        ]
        
        # Patterns to identify job entries
        self.job_patterns = [
            # Title | Company | Dates
            r'([A-Z][A-Za-z\s,&.-]+?)\s*\|\s*([A-Z][A-Za-z\s,&.-]+?)\s*\|\s*([A-Za-z0-9\s,-]+)',
            # Title at Company, Dates
            r'([A-Z][A-Za-z\s,&.-]+?)\s+at\s+([A-Z][A-Za-z\s,&.-]+?)[\s,]+([A-Za-z0-9\s,-]+)',
            # Company - Title (Dates)
            r'([A-Z][A-Za-z\s,&.-]+?)\s*-\s*([A-Z][A-Za-z\s,&.-]+?)\s*\(([A-Za-z0-9\s,-]+)\)',
        ]
        
        # Date range patterns
        self.date_patterns = [
            r'(\w+\s+\d{4})\s*[-–—]\s*(\w+\s+\d{4}|present|current)',
            r'(\d{1,2}/\d{4})\s*[-–—]\s*(\d{1,2}/\d{4}|present|current)',
            r'(\d{4})\s*[-–—]\s*(\d{4}|present|current)',
            r'(\w+\s+\d{4})\s*[-–—]\s*(\w+\s+\d{4})',
        ]
        
        # Common bullet point indicators
        self.bullet_patterns = [
            r'^[\s]*[•·▪▫‣⁃]\s*',
            r'^[\s]*[-*]\s*',
            r'^[\s]*\d+\.\s*',
            r'^[\s]*[a-z]\)\s*',
        ]
    
    def extract_experiences(self, resume_text: str) -> List[WorkExperience]:
        """Extract all work experiences from resume text"""
        
        # Step 1: Find and extract experience sections
        experience_sections = self._find_experience_sections(resume_text)
        
        all_experiences = []
        
        for section_text in experience_sections:
            # Step 2: Split section into individual job entries
            job_entries = self._split_into_job_entries(section_text)
            
            # Step 3: Parse each job entry
            for entry_text in job_entries:
                experience = self._parse_job_entry(entry_text)
                if experience:
                    all_experiences.append(experience)
        
        # Step 4: Post-process and clean up
        return self._post_process_experiences(all_experiences)
    
    def _find_experience_sections(self, text: str) -> List[str]:
        """Find sections of text that contain work experience"""
        sections = []
        lines = text.split('\n')
        
        current_section = []
        in_experience_section = False
        
        for line in lines:
            line_clean = line.strip()
            
            # Check if this line is an experience section header
            is_experience_header = any(
                re.search(pattern, line_clean, re.IGNORECASE) 
                for pattern in self.experience_headers
            )
            
            # Check if this line is a different section header (ends experience section)
            is_other_header = (
                re.match(r'^[A-Z][A-Z\s]+$', line_clean) and  # ALL CAPS
                len(line_clean.split()) <= 4 and  # Short header
                not is_experience_header and
                line_clean.lower() not in ['experience', 'employment', 'work history']
            )
            
            if is_experience_header:
                # Start of experience section
                in_experience_section = True
                current_section = [line]
            
            elif is_other_header and in_experience_section:
                # End of experience section, start new section
                if current_section:
                    sections.append('\n'.join(current_section))
                in_experience_section = False
                current_section = []
            
            elif in_experience_section:
                # Continue adding to current experience section
                current_section.append(line)
        
        # Add final section if we were still in experience section
        if current_section and in_experience_section:
            sections.append('\n'.join(current_section))
        
        # If no explicit sections found, try to extract from entire text
        if not sections:
            sections = [text]
        
        return sections
    
    def _split_into_job_entries(self, section_text: str) -> List[str]:
        """Split experience section into individual job entries"""
        lines = section_text.split('\n')
        entries = []
        current_entry = []
        
        for line in lines:
            line_clean = line.strip()
            
            # Skip empty lines and section headers
            if not line_clean or any(
                re.search(pattern, line_clean, re.IGNORECASE) 
                for pattern in self.experience_headers
            ):
                continue
            
            # Check if this line looks like a job title/company header
            is_job_header = self._is_job_header_line(line_clean)
            
            if is_job_header and current_entry:
                # Save previous entry and start new one
                entries.append('\n'.join(current_entry))
                current_entry = [line]
            else:
                # Add to current entry
                current_entry.append(line)
        
        # Add final entry
        if current_entry:
            entries.append('\n'.join(current_entry))
        
        return entries
    
    def _is_job_header_line(self, line: str) -> bool:
        """Determine if a line looks like a job title/company header"""
        
        # Check for common job header patterns
        job_indicators = [
            r'\|',  # Contains pipe separator
            r'\bat\b',  # Contains "at" (job at company)
            r'\b\d{4}\b',  # Contains year
            r'present|current',  # Contains present/current
            r'[-–—]',  # Contains dash
        ]
        
        # Must contain at least one indicator
        has_indicator = any(re.search(pattern, line, re.IGNORECASE) for pattern in job_indicators)
        
        # Should not be a bullet point
        is_bullet = any(re.match(pattern, line) for pattern in self.bullet_patterns)
        
        # Should have reasonable length
        has_reasonable_length = 10 <= len(line) <= 200
        
        return has_indicator and not is_bullet and has_reasonable_length
    
    def _parse_job_entry(self, entry_text: str) -> Optional[WorkExperience]:
        """Parse a single job entry into structured data"""
        
        lines = [line.strip() for line in entry_text.split('\n') if line.strip()]
        
        if not lines:
            return None
        
        # First line is usually job title/company/dates
        header_line = lines[0]
        description_lines = lines[1:] if len(lines) > 1 else []
        
        # Extract job title, company, and dates from header
        job_info = self._parse_job_header(header_line)
        
        if not job_info:
            return None
        
        job_title, company, start_date, end_date, is_current = job_info
        
        # Extract description from remaining lines
        description = self._extract_description(description_lines)
        
        # Calculate confidence score
        confidence = self._calculate_confidence(job_title, company, description, start_date)
        
        return WorkExperience(
            job_title=job_title,
            company=company,
            description=description,
            start_date=start_date,
            end_date=end_date,
            is_current=is_current,
            raw_text=entry_text,
            confidence_score=confidence
        )
    
    def _parse_job_header(self, header_line: str) -> Optional[Tuple[str, str, str, str, bool]]:
        """Parse job title, company, and dates from header line"""
        
        # Try different patterns
        for pattern in self.job_patterns:
            match = re.search(pattern, header_line, re.IGNORECASE)
            if match:
                groups = match.groups()
                
                if len(groups) >= 3:
                    # Extract date information
                    date_str = groups[2]
                    start_date, end_date, is_current = self._parse_date_range(date_str)
                    
                    # Determine which group is title vs company
                    title_candidate = groups[0].strip()
                    company_candidate = groups[1].strip()
                    
                    return (title_candidate, company_candidate, start_date, end_date, is_current)
        
        # Fallback: try to extract dates separately
        date_match = None
        for date_pattern in self.date_patterns:
            date_match = re.search(date_pattern, header_line, re.IGNORECASE)
            if date_match:
                break
        
        if date_match:
            start_date, end_date, is_current = self._parse_date_range(date_match.group())
            
            # Remove date portion to extract title/company
            remaining_text = re.sub(date_match.group(), '', header_line).strip()
            
            # Split remaining text into title and company
            if ' at ' in remaining_text:
                parts = remaining_text.split(' at ', 1)
                return (parts[0].strip(), parts[1].strip(), start_date, end_date, is_current)
            elif '|' in remaining_text:
                parts = remaining_text.split('|', 1)
                return (parts[0].strip(), parts[1].strip(), start_date, end_date, is_current)
            elif '-' in remaining_text:
                parts = remaining_text.split('-', 1)
                return (parts[0].strip(), parts[1].strip(), start_date, end_date, is_current)
        
        return None
    
    def _parse_date_range(self, date_str: str) -> Tuple[str, str, bool]:
        """Parse date range string into start/end dates"""
        
        is_current = bool(re.search(r'present|current|now', date_str, re.IGNORECASE))
        
        for pattern in self.date_patterns:
            match = re.search(pattern, date_str, re.IGNORECASE)
            if match:
                start_raw, end_raw = match.groups()
                start_date = start_raw.strip()
                end_date = end_raw.strip() if not is_current else "Present"
                
                return (start_date, end_date, is_current)
        
        # Fallback: assume entire string is date range
        if '-' in date_str or '–' in date_str or '—' in date_str:
            parts = re.split(r'[-–—]', date_str, 1)
            if len(parts) == 2:
                start_date = parts[0].strip()
                end_date = parts[1].strip()
                is_current = bool(re.search(r'present|current|now', end_date, re.IGNORECASE))
                return (start_date, end_date, is_current)
        
        return ("", "", False)
    
    def _extract_description(self, description_lines: List[str]) -> str:
        """Extract and clean job description from lines"""
        
        cleaned_lines = []
        
        for line in description_lines:
            # Remove bullet point markers
            cleaned_line = line
            for bullet_pattern in self.bullet_patterns:
                cleaned_line = re.sub(bullet_pattern, '', cleaned_line)
            
            cleaned_line = cleaned_line.strip()
            
            if cleaned_line:
                cleaned_lines.append(cleaned_line)
        
        return ' '.join(cleaned_lines)
    
    def _calculate_confidence(self, job_title: str, company: str, description: str, start_date: str) -> float:
        """Calculate confidence score for extracted work experience"""
        
        score = 0.0
        
        # Job title quality (0-0.3)
        if job_title:
            if len(job_title.split()) >= 2:  # Multi-word title
                score += 0.2
            else:
                score += 0.1
            
            # Bonus for common job title words
            title_words = ['manager', 'engineer', 'developer', 'analyst', 'director', 'specialist']
            if any(word in job_title.lower() for word in title_words):
                score += 0.1
        
        # Company quality (0-0.2)
        if company:
            if len(company.split()) >= 2:  # Multi-word company
                score += 0.15
            else:
                score += 0.1
            
            # Bonus for common company indicators
            company_words = ['inc', 'corp', 'llc', 'ltd', 'company', 'technologies']
            if any(word in company.lower() for word in company_words):
                score += 0.05
        
        # Description quality (0-0.3)
        if description:
            word_count = len(description.split())
            if word_count >= 20:
                score += 0.3
            elif word_count >= 10:
                score += 0.2
            elif word_count >= 5:
                score += 0.1
        
        # Date quality (0-0.2)
        if start_date:
            if re.search(r'\d{4}', start_date):  # Contains year
                score += 0.2
            else:
                score += 0.1
        
        return min(1.0, score)
    
    def _post_process_experiences(self, experiences: List[WorkExperience]) -> List[WorkExperience]:
        """Post-process and clean up extracted experiences"""
        
        # Filter out low-confidence extractions
        filtered_experiences = [exp for exp in experiences if exp.confidence_score >= 0.3]
        
        # Sort by start date (most recent first)
        def sort_key(exp):
            if exp.start_date:
                try:
                    parsed_date = exp._parse_date(exp.start_date)
                    return parsed_date if parsed_date else datetime.min.date()
                except:
                    pass
            return datetime.min.date()
        
        filtered_experiences.sort(key=sort_key, reverse=True)
        
        return filtered_experiences

def demo_work_experience_extraction():
    """Demonstrate work experience extraction"""
    
    sample_resume = """PROFESSIONAL EXPERIENCE

Senior Software Engineer | Tech Corp | Jan 2020 - Present
• Developed and maintained web applications using Python, JavaScript, and React
• Led a team of 4 developers on multiple projects, improving delivery time by 30%
• Implemented CI/CD pipelines and automated testing, reducing bugs by 40%

Software Engineer at StartupXYZ, Jun 2018 - Dec 2019
• Built REST APIs and microservices using Node.js and Express
• Worked with PostgreSQL and MongoDB databases for data storage
• Participated in agile development processes and daily standups

Junior Developer | WebDev Solutions | Jan 2017 - May 2018
• Developed responsive websites using HTML, CSS, and JavaScript
• Maintained legacy PHP applications and performed bug fixes"""
    
    extractor = WorkExperienceExtractor()
    experiences = extractor.extract_experiences(sample_resume)
    
    print("🔍 Work Experience Extraction Demo")
    print("=" * 50)
    print(f"Found {len(experiences)} work experiences:\n")
    
    for i, exp in enumerate(experiences, 1):
        print(f"{i}. {exp.job_title} at {exp.company}")
        print(f"   Duration: {exp.start_date} to {exp.end_date}")
        print(f"   Current: {exp.is_current}")
        if exp.duration_months:
            print(f"   Length: {exp.duration_months} months")
        print(f"   Confidence: {exp.confidence_score:.2f}")
        print(f"   Description: {exp.description[:100]}...")
        print()

if __name__ == "__main__":
    demo_work_experience_extraction()