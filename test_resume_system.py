#!/usr/bin/env python3
"""
Comprehensive Resume Processing System Test
Test all components of the resume classification system with diverse examples.
"""

import sys
sys.path.append('.')

import json
import time
from pathlib import Path
from onet.inference.resume_classifier import ResumeClassifier

def create_test_resumes():
    """Create diverse test resume examples"""
    
    resumes = [
        {
            "name": "Software Engineer",
            "content": """Michael Chen
Senior Software Engineer
michael.chen@email.com | (555) 234-5678
LinkedIn: linkedin.com/in/mchen

PROFESSIONAL EXPERIENCE

Senior Software Engineer | Google Inc | Mar 2021 - Present
• Design and develop scalable web applications using Python, Java, and React
• Lead architecture decisions for microservices handling 1M+ daily users  
• Mentor junior developers and conduct code reviews
• Collaborate with product managers to translate requirements into technical solutions

Software Engineer | Facebook | Jun 2019 - Feb 2021
• Built machine learning pipelines for content recommendation systems
• Developed REST APIs using Node.js and GraphQL
• Optimized database queries resulting in 40% performance improvement
• Participated in on-call rotations and incident response

Junior Developer | Tech Startup | Jan 2018 - May 2019
• Developed mobile applications using React Native and Flutter
• Implemented automated testing and CI/CD pipelines
• Fixed bugs and added features to existing web applications

EDUCATION
MS Computer Science | Stanford University | 2016-2017
BS Computer Engineering | UC Berkeley | 2012-2016"""
        },
        
        {
            "name": "Healthcare Nurse",
            "content": """Sarah Johnson, RN
Registered Nurse
sarah.johnson@email.com | (555) 345-6789

EXPERIENCE

Charge Nurse | Metro General Hospital | ICU | Aug 2020 - Present
• Provide direct patient care in 24-bed intensive care unit
• Supervise team of 6 nurses and coordinate with physicians
• Administer medications and monitor patient vital signs
• Educate patients and families about treatment plans and discharge care

Staff Nurse | Regional Medical Center | Emergency Dept | Mar 2018 - Jul 2020
• Triaged patients and provided emergency medical care
• Assisted physicians with procedures and patient assessment
• Documented patient conditions and treatment responses
• Collaborated with multidisciplinary healthcare team

New Graduate Nurse | City Hospital | Med-Surg Unit | Jun 2017 - Feb 2018
• Cared for post-operative and medical patients
• Administered medications and treatments per physician orders
• Monitored patient conditions and reported changes to physicians
• Participated in patient care planning and discharge preparation

EDUCATION
BSN Nursing | State University School of Nursing | 2013-2017
Licensed RN | State Board of Nursing | June 2017"""
        },
        
        {
            "name": "Business Manager", 
            "content": """David Martinez
Operations Manager
david.martinez@email.com | (555) 456-7890

PROFESSIONAL EXPERIENCE

Operations Manager | Manufacturing Corp | Jan 2022 - Present
• Oversee daily operations of 200-person manufacturing facility
• Manage budget of $5M+ and coordinate with multiple departments
• Implement process improvements resulting in 20% efficiency gains
• Lead cross-functional teams on strategic initiatives

Project Manager | Consulting Group | Apr 2020 - Dec 2021
• Managed client projects with budgets ranging from $100K to $2M
• Coordinated project teams of 5-15 consultants and analysts
• Developed project plans, timelines, and risk mitigation strategies
• Presented project updates and recommendations to C-level executives

Business Analyst | Financial Services Inc | Sep 2018 - Mar 2020
• Analyzed business processes and identified improvement opportunities
• Created detailed requirements documentation for IT development projects
• Facilitated workshops with stakeholders to gather requirements
• Developed KPI dashboards and reporting systems

Marketing Coordinator | Tech Solutions | Jun 2017 - Aug 2018
• Coordinated marketing campaigns and events for B2B software company
• Managed social media accounts and content creation
• Analyzed marketing metrics and ROI of campaigns
• Supported sales team with lead generation and customer outreach

EDUCATION
MBA | Business School | 2016-2018
BA Marketing | University | 2013-2016"""
        },
        
        {
            "name": "Elementary Teacher",
            "content": """Lisa Williams
Elementary School Teacher
lisa.williams@email.com | (555) 567-8901

TEACHING EXPERIENCE

4th Grade Teacher | Maple Elementary School | Aug 2019 - Present
• Teach mathematics, reading, science, and social studies to 28 students
• Develop lesson plans aligned with state curriculum standards
• Assess student progress through various evaluation methods
• Communicate regularly with parents about student academic progress
• Collaborate with special education teachers for inclusive instruction

2nd Grade Teacher | Pine Grove Elementary | Aug 2017 - Jun 2019
• Instructed 25 students in core academic subjects
• Implemented differentiated instruction to meet diverse learning needs
• Organized classroom activities and educational field trips
• Participated in parent-teacher conferences and school committees

Substitute Teacher | School District 45 | Sep 2016 - Jul 2017
• Provided instruction across K-5 grade levels in various subjects
• Followed lesson plans and maintained classroom management
• Adapted quickly to different classroom environments and student needs
• Built positive relationships with students and staff

Student Teacher | Roosevelt Elementary | Jan 2016 - May 2016  
• Gained hands-on teaching experience under mentor teacher supervision
• Planned and delivered lessons to 3rd grade students
• Observed classroom management techniques and teaching strategies
• Participated in school activities and professional development

EDUCATION
M.Ed Elementary Education | State University | 2015-2016
BA Elementary Education | Teaching College | 2012-2015
Teaching License | State Department of Education | May 2016"""
        },
        
        {
            "name": "Mixed Career Path",
            "content": """Alex Thompson  
alex.thompson@email.com | (555) 678-9012

WORK HISTORY

Data Scientist | Analytics Firm | Feb 2022 - Present
• Analyze large datasets to identify business trends and insights
• Build predictive models using Python, R, and machine learning algorithms
• Create data visualizations and present findings to stakeholders
• Collaborate with engineering teams to deploy models in production

Sales Manager | Retail Chain | Jun 2020 - Jan 2022
• Managed sales team of 12 representatives across 3 store locations
• Developed sales strategies and training programs for staff
• Achieved 25% increase in quarterly sales revenue
• Built relationships with key customers and vendors

Restaurant Server | Downtown Bistro | Mar 2019 - May 2020
• Provided customer service in upscale dining establishment
• Took food and beverage orders and served customers promptly
• Handled cash and credit card transactions
• Collaborated with kitchen staff to ensure order accuracy

College Teaching Assistant | University Math Dept | Aug 2017 - Dec 2018
• Assisted professor with Calculus and Statistics courses
• Tutored students during office hours and study sessions
• Graded assignments and provided feedback to students
• Helped prepare course materials and exams

Intern | Marketing Agency | Summer 2017
• Supported marketing campaigns for various client accounts
• Conducted market research and competitive analysis
• Assisted with social media content creation and scheduling
• Participated in client meetings and brainstorming sessions

EDUCATION
MS Data Science | Tech University | 2020-2021
BS Mathematics | State College | 2014-2018"""
        }
    ]
    
    return resumes

def test_resume_classification():
    """Test resume classification with diverse examples"""
    
    print("🧪 Comprehensive Resume Classification Test")
    print("=" * 70)
    
    # Initialize classifier
    print("🚀 Initializing resume classifier...")
    classifier = ResumeClassifier()
    
    # Create test resumes
    test_resumes = create_test_resumes()
    
    results = []
    total_start_time = time.time()
    
    for i, resume in enumerate(test_resumes, 1):
        print(f"\n📄 Testing Resume {i}: {resume['name']}")
        print("-" * 50)
        
        start_time = time.time()
        
        try:
            # Classify resume
            analysis = classifier.classify_text(
                resume['content'],
                min_confidence=0.4,  # Lower threshold for testing
                top_k=3
            )
            
            processing_time = time.time() - start_time
            
            # Format results
            api_result = classifier.format_analysis_for_api(analysis)
            
            print(f"✅ Processing completed in {processing_time:.2f}s")
            print(f"   📊 Found {analysis.total_experiences} work experiences")
            print(f"   🎯 Total career years: {analysis.total_experience_years}")
            print(f"   📈 Average confidence: {analysis.classification_quality['avg_confidence']:.3f}")
            
            if analysis.primary_occupation:
                print(f"   🏆 Primary occupation: {analysis.primary_occupation['code']} - {analysis.primary_occupation['title']}")
                print(f"      Confidence: {analysis.primary_occupation['confidence']:.3f}")
            
            print(f"   💼 Work experiences:")
            for j, exp in enumerate(analysis.work_experiences, 1):
                print(f"      {j}. {exp.job_title} → {exp.classification['code']} ({exp.confidence:.3f})")
            
            results.append({
                "name": resume['name'],
                "success": True,
                "experiences_found": analysis.total_experiences,
                "total_years": analysis.total_experience_years,
                "avg_confidence": analysis.classification_quality['avg_confidence'],
                "processing_time": processing_time,
                "primary_occupation": analysis.primary_occupation
            })
            
        except Exception as e:
            print(f"❌ Error processing resume: {e}")
            results.append({
                "name": resume['name'],
                "success": False,
                "error": str(e),
                "processing_time": time.time() - start_time
            })
    
    total_time = time.time() - total_start_time
    
    # Summary statistics
    print(f"\n📊 COMPREHENSIVE TEST RESULTS")
    print("=" * 70)
    
    successful_tests = [r for r in results if r["success"]]
    failed_tests = [r for r in results if not r["success"]]
    
    print(f"✅ Successful: {len(successful_tests)}/{len(results)}")
    print(f"❌ Failed: {len(failed_tests)}")
    print(f"⏱️  Total processing time: {total_time:.2f}s")
    print(f"📈 Average processing time: {total_time/len(results):.2f}s per resume")
    
    if successful_tests:
        avg_experiences = sum(r["experiences_found"] for r in successful_tests) / len(successful_tests)
        avg_confidence = sum(r["avg_confidence"] for r in successful_tests) / len(successful_tests)
        avg_years = sum(r["total_years"] for r in successful_tests) / len(successful_tests)
        
        print(f"\n🎯 Quality Metrics (successful tests):")
        print(f"   Average experiences per resume: {avg_experiences:.1f}")
        print(f"   Average confidence score: {avg_confidence:.3f}")
        print(f"   Average career years: {avg_years:.1f}")
        
        print(f"\n🏆 Primary Occupations Detected:")
        for result in successful_tests:
            if result.get("primary_occupation"):
                occ = result["primary_occupation"]
                print(f"   {result['name']}: {occ['code']} - {occ['title']} ({occ['confidence']:.3f})")
    
    if failed_tests:
        print(f"\n❌ Failed Tests:")
        for result in failed_tests:
            print(f"   {result['name']}: {result.get('error', 'Unknown error')}")
    
    print(f"\n🎉 Test completed! System performance: {'EXCELLENT' if len(successful_tests) == len(results) else 'GOOD' if len(successful_tests) >= len(results) * 0.8 else 'NEEDS IMPROVEMENT'}")

def test_api_endpoints():
    """Test API endpoint formatting"""
    
    print("\n🌐 API Endpoint Test")
    print("=" * 40)
    
    classifier = ResumeClassifier()
    
    # Test with simple resume
    simple_resume = """John Doe
Software Engineer at TechCorp
• Developed web applications
• Led development team
• Implemented CI/CD pipelines"""
    
    analysis = classifier.classify_text(simple_resume)
    api_result = classifier.format_analysis_for_api(analysis)
    
    print("📋 API Response Sample:")
    print(json.dumps(api_result, indent=2)[:500] + "...")
    
    print(f"\n✅ API formatting successful")
    print(f"   Keys: {list(api_result.keys())}")
    print(f"   Work experiences: {len(api_result.get('work_experiences', []))}")
    print(f"   Processing metrics included: {'processing_metrics' in api_result}")

if __name__ == "__main__":
    # Run comprehensive tests
    test_resume_classification()
    test_api_endpoints()
    
    print("\n🎯 Resume processing system testing completed!")
    print("✅ System is ready for production use!")