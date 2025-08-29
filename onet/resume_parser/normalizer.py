#!/usr/bin/env python3
"""
Text Normalizer
Normalizes and cleans text from resumes for better classification accuracy.
"""

import re
from typing import List, Dict, Set

class TextNormalizer:
    """Normalize resume text for consistent classification"""
    
    def __init__(self):
        # Common job title synonyms and normalizations
        self.job_title_mappings = {
            # Software Development
            'software dev': 'software developer',
            'sw engineer': 'software engineer',
            'sw developer': 'software developer', 
            'frontend dev': 'frontend developer',
            'backend dev': 'backend developer',
            'fullstack dev': 'full stack developer',
            'full-stack dev': 'full stack developer',
            'web dev': 'web developer',
            'mobile dev': 'mobile developer',
            'app developer': 'application developer',
            
            # Management
            'sr manager': 'senior manager',
            'mgr': 'manager',
            'team lead': 'team leader',
            'tech lead': 'technical lead',
            'scrum master': 'scrum master',
            
            # Analysis
            'data analyst': 'data analyst',
            'business analyst': 'business analyst',
            'systems analyst': 'systems analyst',
            'ba': 'business analyst',
            'qa': 'quality assurance',
            'qa engineer': 'quality assurance engineer',
            
            # Marketing/Sales
            'account mgr': 'account manager',
            'sales rep': 'sales representative',
            'marketing mgr': 'marketing manager',
            
            # Healthcare
            'rn': 'registered nurse',
            'lpn': 'licensed practical nurse',
            'cna': 'certified nursing assistant',
            'md': 'physician',
            'dr': 'doctor',
            
            # Education
            'k-12 teacher': 'elementary school teacher',
            'grade school teacher': 'elementary school teacher',
            'high school teacher': 'secondary school teacher',
            'college instructor': 'postsecondary teacher',
            'university professor': 'postsecondary teacher',
            'prof': 'professor',
        }
        
        # Company name normalizations
        self.company_normalizations = {
            'inc.': 'inc',
            'corp.': 'corp',
            'llc.': 'llc', 
            'ltd.': 'ltd',
            'co.': 'company',
            'corp': 'corporation',
            '&': 'and',
        }
        
        # Common abbreviations to expand
        self.abbreviation_mappings = {
            # Technical
            'api': 'application programming interface',
            'ui': 'user interface',
            'ux': 'user experience',
            'ai': 'artificial intelligence',
            'ml': 'machine learning',
            'db': 'database',
            'ci/cd': 'continuous integration continuous deployment',
            'devops': 'development operations',
            
            # Business
            'roi': 'return on investment',
            'kpi': 'key performance indicator',
            'crm': 'customer relationship management',
            'erp': 'enterprise resource planning',
            'hr': 'human resources',
            'pr': 'public relations',
            
            # Education
            'gpa': 'grade point average',
            'bs': 'bachelor of science',
            'ba': 'bachelor of arts',
            'ms': 'master of science',
            'ma': 'master of arts',
            'phd': 'doctor of philosophy',
            'mba': 'master of business administration',
        }
        
        # Words to remove (noise words)
        self.noise_words = {
            'responsibilities', 'duties', 'included', 'including', 
            'such as', 'etc', 'various', 'multiple', 'several',
            'day-to-day', 'daily', 'ongoing', 'regular',
        }
        
        # Technical skills that should be preserved
        self.preserve_technical = {
            'python', 'java', 'javascript', 'html', 'css', 'sql',
            'react', 'angular', 'vue', 'node.js', 'django', 'flask',
            'aws', 'azure', 'gcp', 'docker', 'kubernetes',
            'mysql', 'postgresql', 'mongodb', 'redis',
            'git', 'jenkins', 'jira', 'confluence',
        }
    
    def normalize_job_title(self, job_title: str) -> str:
        """Normalize job title for consistent classification"""
        
        if not job_title:
            return ""
        
        # Convert to lowercase for processing
        normalized = job_title.lower().strip()
        
        # Remove extra whitespace and special characters
        normalized = re.sub(r'[^\w\s/-]', '', normalized)
        normalized = re.sub(r'\s+', ' ', normalized)
        
        # Apply job title mappings
        for abbrev, full_form in self.job_title_mappings.items():
            normalized = re.sub(r'\b' + re.escape(abbrev) + r'\b', full_form, normalized)
        
        # Handle seniority levels
        if normalized.startswith('sr '):
            normalized = 'senior ' + normalized[3:]
        elif normalized.startswith('jr '):
            normalized = 'junior ' + normalized[3:]
        
        # Remove redundant words
        normalized = re.sub(r'\b(specialist|professional|expert)\b', '', normalized)
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        
        # Capitalize properly
        return ' '.join(word.capitalize() for word in normalized.split())
    
    def normalize_company_name(self, company_name: str) -> str:
        """Normalize company name"""
        
        if not company_name:
            return ""
        
        normalized = company_name.strip()
        
        # Apply company normalizations
        for abbrev, full_form in self.company_normalizations.items():
            # Case-insensitive replacement at word boundaries
            pattern = r'\b' + re.escape(abbrev) + r'\b'
            normalized = re.sub(pattern, full_form, normalized, flags=re.IGNORECASE)
        
        # Remove extra whitespace
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        
        return normalized
    
    def normalize_description(self, description: str) -> str:
        """Normalize job description text"""
        
        if not description:
            return ""
        
        # Start with original text
        normalized = description.strip()
        
        # Remove bullet point markers that might have been missed
        normalized = re.sub(r'^[\s]*[•·▪▫‣⁃-]\s*', '', normalized, flags=re.MULTILINE)
        
        # Expand common abbreviations (preserve case for technical terms)
        for abbrev, full_form in self.abbreviation_mappings.items():
            # Only expand if not a technical term that should be preserved
            if abbrev not in self.preserve_technical:
                pattern = r'\b' + re.escape(abbrev) + r'\b'
                normalized = re.sub(pattern, full_form, normalized, flags=re.IGNORECASE)
        
        # Remove noise words and phrases
        for noise in self.noise_words:
            pattern = r'\b' + re.escape(noise) + r'\b'
            normalized = re.sub(pattern, '', normalized, flags=re.IGNORECASE)
        
        # Clean up extra whitespace and punctuation
        normalized = re.sub(r'\s+', ' ', normalized)
        normalized = re.sub(r'[,;]{2,}', ',', normalized)  # Multiple commas/semicolons
        normalized = re.sub(r'\.{2,}', '.', normalized)    # Multiple periods
        
        # Ensure sentences end properly
        normalized = re.sub(r'([a-z])([A-Z])', r'\1. \2', normalized)  # Add period between sentences
        
        return normalized.strip()
    
    def extract_skills(self, description: str) -> List[str]:
        """Extract technical skills and keywords from description"""
        
        skills = set()
        text_lower = description.lower()
        
        # Technical skills patterns
        skill_patterns = [
            # Programming languages
            r'\b(python|java|javascript|typescript|c\+\+|c#|php|ruby|go|rust|scala|kotlin)\b',
            # Frameworks and libraries  
            r'\b(react|angular|vue|django|flask|spring|express|node\.?js|jquery)\b',
            # Databases
            r'\b(mysql|postgresql|mongodb|redis|oracle|sqlite|cassandra|dynamodb)\b',
            # Cloud platforms
            r'\b(aws|azure|gcp|google cloud|amazon web services|microsoft azure)\b',
            # Tools
            r'\b(git|docker|kubernetes|jenkins|jira|confluence|slack|teams)\b',
            # Methodologies
            r'\b(agile|scrum|kanban|waterfall|devops|ci/cd|tdd|bdd)\b',
        ]
        
        for pattern in skill_patterns:
            matches = re.finditer(pattern, text_lower)
            for match in matches:
                skill = match.group().strip()
                if skill:
                    skills.add(skill)
        
        # Also look for explicitly preserved technical terms
        for tech_term in self.preserve_technical:
            if tech_term in text_lower:
                skills.add(tech_term)
        
        return sorted(list(skills))
    
    def extract_action_words(self, description: str) -> List[str]:
        """Extract action words/verbs that describe responsibilities"""
        
        action_words = set()
        
        # Common action verbs in job descriptions
        action_patterns = [
            r'\b(develop|developed|developing)\b',
            r'\b(manage|managed|managing)\b', 
            r'\b(lead|led|leading)\b',
            r'\b(design|designed|designing)\b',
            r'\b(implement|implemented|implementing)\b',
            r'\b(maintain|maintained|maintaining)\b',
            r'\b(analyze|analyzed|analyzing)\b',
            r'\b(create|created|creating)\b',
            r'\b(build|built|building)\b',
            r'\b(test|tested|testing)\b',
            r'\b(deploy|deployed|deploying)\b',
            r'\b(optimize|optimized|optimizing)\b',
            r'\b(collaborate|collaborated|collaborating)\b',
            r'\b(coordinate|coordinated|coordinating)\b',
            r'\b(supervise|supervised|supervising)\b',
        ]
        
        text_lower = description.lower()
        
        for pattern in action_patterns:
            matches = re.finditer(pattern, text_lower)
            for match in matches:
                # Extract the base form (infinitive)
                verb = match.group().strip()
                base_verb = re.sub(r'(ed|ing)$', '', verb)  # Simple stemming
                if base_verb:
                    action_words.add(base_verb)
        
        return sorted(list(action_words))
    
    def create_classification_text(self, job_title: str, company: str, description: str) -> str:
        """Create optimized text for O*NET classification"""
        
        # Normalize all components
        norm_title = self.normalize_job_title(job_title)
        norm_company = self.normalize_company_name(company)  
        norm_description = self.normalize_description(description)
        
        # Extract key elements
        skills = self.extract_skills(norm_description)
        actions = self.extract_action_words(norm_description)
        
        # Build classification text with emphasis on job title
        parts = []
        
        # Job title gets highest weight (repeat 2x)
        if norm_title:
            parts.append(norm_title)
            parts.append(norm_title)
        
        # Key action words
        if actions:
            parts.append(' '.join(actions[:5]))  # Top 5 actions
        
        # Core description (first 100 words)
        if norm_description:
            desc_words = norm_description.split()[:100]
            parts.append(' '.join(desc_words))
        
        # Technical skills
        if skills:
            parts.append(' '.join(skills[:10]))  # Top 10 skills
        
        # Company name (lower weight)
        if norm_company:
            parts.append(norm_company)
        
        return ' '.join(parts)

def demo_text_normalization():
    """Demonstrate text normalization capabilities"""
    
    normalizer = TextNormalizer()
    
    test_cases = [
        {
            'title': 'Sr. SW Engineer',
            'company': 'TechCorp Inc.',
            'description': '• Developed REST APIs using Python and Django • Led team of 5 devs • Implemented CI/CD pipelines with Jenkins • Collaborated with PM and UX teams on requirements'
        },
        {
            'title': 'Frontend Dev',
            'company': 'StartupXYZ LLC',
            'description': 'Built responsive web apps with React and JS. Worked closely with backend team. Responsibilities included UI/UX implementation, testing, and deployment to AWS.'
        },
        {
            'title': 'RN - ICU',
            'company': 'Metro Hospital',
            'description': 'Provided patient care in intensive care unit. Administered medications, monitored vital signs, collaborated with physicians and healthcare team.'
        }
    ]
    
    print("🧹 Text Normalization Demo")
    print("=" * 60)
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n{i}. Original:")
        print(f"   Title: '{case['title']}'")
        print(f"   Company: '{case['company']}'")  
        print(f"   Description: '{case['description'][:60]}...'")
        
        norm_title = normalizer.normalize_job_title(case['title'])
        norm_company = normalizer.normalize_company_name(case['company'])
        norm_description = normalizer.normalize_description(case['description'])
        classification_text = normalizer.create_classification_text(
            case['title'], case['company'], case['description']
        )
        
        print(f"\n   Normalized:")
        print(f"   Title: '{norm_title}'")
        print(f"   Company: '{norm_company}'")
        print(f"   Description: '{norm_description[:60]}...'")
        
        skills = normalizer.extract_skills(case['description'])
        actions = normalizer.extract_action_words(case['description'])
        
        print(f"   Skills: {skills[:5]}")
        print(f"   Actions: {actions[:5]}")
        print(f"   Classification Text: '{classification_text[:80]}...'")
        print("-" * 40)

if __name__ == "__main__":
    demo_text_normalization()