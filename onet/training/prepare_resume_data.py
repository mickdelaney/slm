#!/usr/bin/env python3
"""
Resume Training Data Preparation
Creates synthetic resume work experience data from O*NET occupations for training.
"""

import sys
sys.path.append('.')

import json
import random
import psycopg
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import re

from onet.resume_parser.normalizer import TextNormalizer

@dataclass
class SyntheticWorkExperience:
    """Synthetic work experience for training"""
    job_title: str
    company: str
    description: str
    start_date: str
    end_date: str
    duration_months: int
    occupation_code: str
    occupation_title: str
    is_current: bool = False

class ResumeDataPreparator:
    """Generate synthetic resume data for training"""
    
    def __init__(self, db_config: Dict[str, str]):
        self.db_config = db_config
        self.normalizer = TextNormalizer()
        self.output_dir = Path("onet/data/resumes")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Common job title variations and synonyms
        self.title_variations = {
            'software': ['Software Engineer', 'Software Developer', 'Programmer', 'Developer', 'Software Architect'],
            'manager': ['Manager', 'Team Lead', 'Director', 'Supervisor', 'Head of'],
            'analyst': ['Analyst', 'Business Analyst', 'Data Analyst', 'Systems Analyst'],
            'engineer': ['Engineer', 'Senior Engineer', 'Lead Engineer', 'Principal Engineer'],
            'specialist': ['Specialist', 'Consultant', 'Expert', 'Professional'],
            'coordinator': ['Coordinator', 'Associate', 'Assistant', 'Administrator'],
        }
        
        # Common company name patterns
        self.company_patterns = [
            "Tech Solutions Inc",
            "Global Systems Corp", 
            "Innovation Labs LLC",
            "Digital Dynamics",
            "Advanced Technologies",
            "Metro Services",
            "National Industries",
            "Regional Healthcare",
            "City Public Schools",
            "University Medical Center",
            "Financial Group",
            "Consulting Partners",
            "Manufacturing Co",
            "Retail Chain Inc",
            "Software Ventures",
        ]
        
        # Date ranges for experience generation
        self.date_ranges = [
            ("Jan 2023", "Present", 12, True),
            ("Mar 2022", "Dec 2023", 21, False),
            ("Jun 2021", "Feb 2022", 8, False),
            ("Sep 2020", "May 2021", 8, False),
            ("Jan 2020", "Aug 2020", 7, False),
            ("Apr 2019", "Dec 2019", 8, False),
            ("Jul 2018", "Mar 2019", 8, False),
            ("Oct 2017", "Jun 2018", 8, False),
            ("Feb 2017", "Sep 2017", 7, False),
            ("May 2016", "Jan 2017", 8, False),
        ]
    
    def connect_db(self):
        """Connect to PostgreSQL database"""
        return psycopg.connect(
            host=self.db_config["host"],
            port=self.db_config["port"],
            dbname=self.db_config["dbname"],
            user=self.db_config["user"],
            password=self.db_config["password"]
        )
    
    def load_occupations(self) -> List[Dict]:
        """Load O*NET occupations from database"""
        print("📊 Loading O*NET occupations from database...")
        
        conn = self.connect_db()
        occupations = []
        
        with conn.cursor() as cur:
            # Get occupation details with sample tasks and work activities
            query = """
            SELECT DISTINCT
                od.onetsoc_code,
                od.title,
                od.description,
                COALESCE(STRING_AGG(DISTINCT ta.task, ' | '), '') as tasks,
                COALESCE(STRING_AGG(DISTINCT wa.work_activity, ' | '), '') as work_activities
            FROM occupation_data od
            LEFT JOIN task_statements ta ON od.onetsoc_code = ta.onetsoc_code
            LEFT JOIN work_activities wa ON od.onetsoc_code = wa.onetsoc_code  
            WHERE od.onetsoc_code IS NOT NULL 
                AND od.title IS NOT NULL
                AND LENGTH(od.title) > 0
            GROUP BY od.onetsoc_code, od.title, od.description
            ORDER BY od.onetsoc_code
            LIMIT 1000
            """
            
            cur.execute(query)
            rows = cur.fetchall()
            
            for row in rows:
                code, title, description, tasks, work_activities = row
                
                occupations.append({
                    'code': code,
                    'title': title,
                    'description': description or '',
                    'tasks': tasks or '',
                    'work_activities': work_activities or ''
                })
        
        conn.close()
        print(f"✅ Loaded {len(occupations)} occupations")
        return occupations
    
    def generate_job_title_variations(self, original_title: str) -> List[str]:
        """Generate variations of job titles"""
        variations = [original_title]
        title_lower = original_title.lower()
        
        # Add seniority levels
        if 'senior' not in title_lower and 'lead' not in title_lower:
            variations.extend([
                f"Senior {original_title}",
                f"Lead {original_title}",
                f"Principal {original_title}"
            ])
        
        if 'junior' not in title_lower and 'associate' not in title_lower:
            variations.extend([
                f"Junior {original_title}",
                f"Associate {original_title}"
            ])
        
        # Add common variations based on keywords
        for keyword, replacements in self.title_variations.items():
            if keyword in title_lower:
                for replacement in replacements:
                    if replacement.lower() not in title_lower:
                        new_title = re.sub(
                            r'\b' + re.escape(keyword) + r'\b', 
                            replacement, 
                            original_title, 
                            flags=re.IGNORECASE
                        )
                        if new_title != original_title:
                            variations.append(new_title)
        
        return list(set(variations))[:5]  # Limit to 5 variations
    
    def generate_company_name(self) -> str:
        """Generate a realistic company name"""
        return random.choice(self.company_patterns)
    
    def generate_job_description(self, occupation: Dict, job_title: str) -> str:
        """Generate realistic job description from O*NET data"""
        
        # Start with normalized job description elements
        description_parts = []
        
        # Add tasks if available
        if occupation.get('tasks'):
            tasks = occupation['tasks'].split(' | ')
            selected_tasks = random.sample(tasks, min(3, len(tasks)))
            for task in selected_tasks:
                # Convert to first person and action-oriented
                task_clean = task.strip().rstrip('.')
                if task_clean:
                    description_parts.append(f"• {task_clean}")
        
        # Add work activities if available
        if occupation.get('work_activities'):
            activities = occupation['work_activities'].split(' | ')
            selected_activities = random.sample(activities, min(2, len(activities)))
            for activity in selected_activities:
                activity_clean = activity.strip().rstrip('.')
                if activity_clean:
                    description_parts.append(f"• {activity_clean}")
        
        # If no tasks/activities, use description
        if not description_parts and occupation.get('description'):
            desc_sentences = occupation['description'].split('.')
            for sentence in desc_sentences[:3]:
                sentence_clean = sentence.strip()
                if len(sentence_clean) > 20:
                    description_parts.append(f"• {sentence_clean}")
        
        # Add some generic action items
        generic_actions = [
            "Collaborated with cross-functional teams to achieve project objectives",
            "Maintained detailed documentation and reports",
            "Participated in team meetings and training sessions",
            "Ensured compliance with industry standards and regulations",
            "Contributed to process improvements and best practices"
        ]
        
        # Add 1-2 generic actions
        description_parts.extend(random.sample(generic_actions, min(2, len(generic_actions))))
        
        return '\n'.join(description_parts[:6])  # Limit to 6 bullet points
    
    def create_synthetic_experiences(self, occupations: List[Dict], num_experiences: int = 5000) -> List[SyntheticWorkExperience]:
        """Create synthetic work experiences"""
        
        print(f"🏭 Generating {num_experiences} synthetic work experiences...")
        
        experiences = []
        
        for i in range(num_experiences):
            # Select random occupation
            occupation = random.choice(occupations)
            
            # Generate job title variations
            title_variations = self.generate_job_title_variations(occupation['title'])
            job_title = random.choice(title_variations)
            
            # Generate company name
            company = self.generate_company_name()
            
            # Generate description
            description = self.generate_job_description(occupation, job_title)
            
            # Select random date range
            start_date, end_date, duration, is_current = random.choice(self.date_ranges)
            
            experience = SyntheticWorkExperience(
                job_title=job_title,
                company=company,
                description=description,
                start_date=start_date,
                end_date=end_date,
                duration_months=duration,
                occupation_code=occupation['code'],
                occupation_title=occupation['title'],
                is_current=is_current
            )
            
            experiences.append(experience)
            
            if (i + 1) % 1000 == 0:
                print(f"  Generated {i + 1:,} experiences...")
        
        print(f"✅ Generated {len(experiences):,} synthetic work experiences")
        return experiences
    
    def create_training_pairs(self, experiences: List[SyntheticWorkExperience]) -> List[Dict]:
        """Create positive and negative training pairs from synthetic experiences"""
        
        print("⚖️  Creating training pairs (positive + negative)...")
        
        training_pairs = []
        
        # Create positive pairs (work experience matches its occupation)
        for exp in experiences:
            # Create classification text using normalizer
            classification_text = self.normalizer.create_classification_text(
                exp.job_title, exp.company, exp.description
            )
            
            # Create label text  
            label_text = f"{exp.occupation_code} | {exp.occupation_title}"
            
            positive_pair = {
                "job_text": classification_text,
                "label_text": label_text,
                "occupation_code": exp.occupation_code,
                "label": 1,  # Positive
                "source": "synthetic_resume"
            }
            
            training_pairs.append(positive_pair)
        
        print(f"✅ Created {len(training_pairs):,} positive pairs")
        
        # Create negative pairs (work experience with wrong occupation)
        print("➖ Creating negative pairs...")
        
        negative_pairs = []
        occupation_codes = list(set(exp.occupation_code for exp in experiences))
        
        for exp in experiences:
            # Select random different occupation for negative pair
            wrong_codes = [code for code in occupation_codes if code != exp.occupation_code]
            wrong_code = random.choice(wrong_codes)
            
            # Find occupation details for wrong code
            wrong_occupation = next(
                (occ for occ in occupations if occ['code'] == wrong_code), 
                None
            )
            
            if wrong_occupation:
                classification_text = self.normalizer.create_classification_text(
                    exp.job_title, exp.company, exp.description
                )
                
                wrong_label_text = f"{wrong_code} | {wrong_occupation['title']}"
                
                negative_pair = {
                    "job_text": classification_text,
                    "label_text": wrong_label_text,
                    "occupation_code": wrong_code,
                    "label": 0,  # Negative
                    "source": "synthetic_resume"
                }
                
                negative_pairs.append(negative_pair)
        
        print(f"✅ Created {len(negative_pairs):,} negative pairs")
        
        # Combine and shuffle
        all_pairs = training_pairs + negative_pairs
        random.shuffle(all_pairs)
        
        print(f"🎯 Total training pairs: {len(all_pairs):,}")
        return all_pairs
    
    def split_and_save_data(self, training_pairs: List[Dict], train_ratio: float = 0.8):
        """Split data into train/validation sets and save"""
        
        print("💾 Splitting and saving training data...")
        
        # Shuffle and split
        random.shuffle(training_pairs)
        split_idx = int(len(training_pairs) * train_ratio)
        
        train_pairs = training_pairs[:split_idx]
        val_pairs = training_pairs[split_idx:]
        
        print(f"📊 Train pairs: {len(train_pairs):,}")
        print(f"📊 Validation pairs: {len(val_pairs):,}")
        
        # Save training pairs
        train_file = self.output_dir / "resume_train_pairs.jsonl"
        with open(train_file, 'w', encoding='utf-8') as f:
            for pair in train_pairs:
                f.write(json.dumps(pair, ensure_ascii=False) + '\n')
        
        # Save validation pairs
        val_file = self.output_dir / "resume_val_pairs.jsonl"
        with open(val_file, 'w', encoding='utf-8') as f:
            for pair in val_pairs:
                f.write(json.dumps(pair, ensure_ascii=False) + '\n')
        
        print(f"✅ Saved training data:")
        print(f"   📁 {train_file}")
        print(f"   📁 {val_file}")
        
        # Save statistics
        stats = {
            "total_pairs": len(training_pairs),
            "train_pairs": len(train_pairs),
            "val_pairs": len(val_pairs),
            "positive_pairs": sum(1 for p in training_pairs if p["label"] == 1),
            "negative_pairs": sum(1 for p in training_pairs if p["label"] == 0),
            "unique_occupations": len(set(p["occupation_code"] for p in training_pairs))
        }
        
        stats_file = self.output_dir / "resume_data_stats.json"
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"📈 Data statistics saved to: {stats_file}")
        return stats

def main():
    """Main execution function"""
    
    # Database configuration
    db_config = {
        "host": "localhost",
        "port": "5433", 
        "dbname": "onet",
        "user": "postgres",
        "password": "password"
    }
    
    print("🎯 Resume Training Data Preparation")
    print("=" * 50)
    
    try:
        # Initialize preparator
        preparator = ResumeDataPreparator(db_config)
        
        # Load occupations from database
        occupations = preparator.load_occupations()
        
        # Generate synthetic work experiences
        experiences = preparator.create_synthetic_experiences(occupations, num_experiences=3000)
        
        # Create training pairs
        training_pairs = preparator.create_training_pairs(experiences)
        
        # Split and save data
        stats = preparator.split_and_save_data(training_pairs)
        
        print("\n🎉 Resume training data preparation completed!")
        print(f"📊 Summary:")
        for key, value in stats.items():
            print(f"   {key}: {value:,}")
        
    except Exception as e:
        print(f"❌ Error during resume data preparation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()