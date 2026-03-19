# Week 4: Structured Outputs — Make LLMs Return Data, Not Prose

## Topic
Getting reliable JSON/structured data from LLMs — moving beyond "paste text and parse it."

## Why This Week?
You've written prompts that work. But you're getting unstructured text back. Real applications need structured data (JSON, objects, lists). This week you learn to force the LLM to return exactly what you need, validated automatically.

## Theory (1 hour)

1. **OpenAI Structured Outputs**: https://platform.openai.com/docs/guides/structured-outputs
   - Guaranteed JSON output
   - Built-in validation
   - Works with Pydantic models

2. **Instructor library**: https://python.useinstructor.com/
   - Wrapper around OpenAI/Anthropic APIs
   - Makes structured outputs easy
   - Automatic retries on validation failure

3. **Why structure matters**:
   - Can't iterate over unstructured text
   - Can't save to database without parsing
   - LLM can "forget" fields or include extras
   - Validation catches errors before they reach your code

## Library Setup

```bash
mkdir week-04-job-parser
cd week-04-job-parser
python -m venv venv
source venv/bin/activate

pip install openai instructor pydantic python-dotenv
```

Create `.env`:
```
OPENAI_API_KEY=sk-...
```

## Project: Job Posting Parser — Extract Structured Data from Job Ads

You're building a tool that extracts job data. By the end:
- Parse job postings into structured JSON
- Handle missing fields gracefully
- Validate extracted data
- Test with real job postings
- Process multiple postings in batch
- Match extracted skills against your resume

### Step 1: Define Pydantic models

Create `models.py`:

```python
from pydantic import BaseModel, Field, field_validator
from typing import Optional, List

class JobPosting(BaseModel):
    """Structured job posting data"""
    title: str = Field(..., description="Job title")
    company: str = Field(..., description="Company name")
    salary_min: Optional[float] = Field(None, description="Minimum salary in USD")
    salary_max: Optional[float] = Field(None, description="Maximum salary in USD")
    skills: List[str] = Field(default_factory=list, description="Required skills")
    remote: bool = Field(False, description="Is remote work available?")
    experience_years: Optional[int] = Field(None, description="Required years of experience")
    location: Optional[str] = Field(None, description="Job location (if not remote)")
    description: str = Field(..., description="Brief job description")

    @field_validator('salary_min', 'salary_max')
    @classmethod
    def validate_salary(cls, v):
        """Ensure salary is positive"""
        if v is not None and v < 0:
            raise ValueError('Salary must be positive')
        return v

    @field_validator('experience_years')
    @classmethod
    def validate_experience(cls, v):
        """Ensure experience is reasonable"""
        if v is not None and (v < 0 or v > 70):
            raise ValueError('Experience must be 0-70 years')
        return v

    @field_validator('skills')
    @classmethod
    def validate_skills(cls, v):
        """Ensure at least some skills are extracted"""
        if not v:
            return []
        return [s.strip().lower() for s in v]
```

### Step 2: Use OpenAI's JSON mode

Create `parser_json_mode.py`:

```python
from openai import OpenAI
from pydantic import BaseModel
from typing import Optional, List
import json
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()

class JobPosting(BaseModel):
    title: str
    company: str
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    skills: List[str] = []
    remote: bool = False
    experience_years: Optional[int] = None

def parse_job_json_mode(job_text: str) -> JobPosting:
    """Extract job data using JSON mode"""

    system_prompt = f"""You are an expert job posting analyzer. Extract structured data from job postings.
Return a JSON object with these fields (use None for missing data):
- title: Job title
- company: Company name
- salary_min: Minimum salary (if mentioned)
- salary_max: Maximum salary (if mentioned)
- skills: List of required technical skills
- remote: True if remote work is available
- experience_years: Required years of experience (if mentioned)

Return ONLY valid JSON."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Parse this job posting:\n\n{job_text}"}
        ],
        response_format={"type": "json_object"}
    )

    # Extract JSON from response
    raw_json = response.choices[0].message.content
    data = json.loads(raw_json)

    # Validate with Pydantic
    return JobPosting(**data)

# Test it
if __name__ == "__main__":
    sample_job = """
    Senior Python Engineer at TechCorp

    We're looking for a Senior Python Engineer with 5+ years of experience.

    Responsibilities:
    - Design and build scalable APIs
    - Lead code reviews
    - Mentor junior developers

    Requirements:
    - 5+ years Python experience
    - FastAPI or Django
    - PostgreSQL
    - AWS
    - Strong communication skills

    Salary: $150,000 - $200,000
    Location: San Francisco, CA (remote possible)
    """

    job = parse_job_json_mode(sample_job)
    print(job.model_dump_json(indent=2))
```

This uses OpenAI's `response_format={"type": "json_object"}` to guarantee JSON output.

### Step 3: Switch to Instructor for automatic validation and retries

Create `parser_instructor.py`:

```python
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import Optional, List
import instructor
from dotenv import load_dotenv

load_dotenv()

# Patch OpenAI to use Instructor
client = instructor.from_openai(OpenAI())

class JobPosting(BaseModel):
    """Structured job posting"""
    title: str = Field(..., description="Job title")
    company: str = Field(..., description="Company name")
    salary_min: Optional[float] = Field(None, description="Min salary USD")
    salary_max: Optional[float] = Field(None, description="Max salary USD")
    skills: List[str] = Field(default_factory=list, description="Required skills")
    remote: bool = Field(False, description="Remote available?")
    experience_years: Optional[int] = Field(None, description="Years required")

def parse_job_instructor(job_text: str) -> JobPosting:
    """Extract with Instructor (automatic validation + retries)"""

    response = client.messages.create(
        model="gpt-4o-mini",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": f"""Extract job posting data. Return structured JSON.

Job posting:
{job_text}"""
            }
        ],
        response_model=JobPosting
    )

    return response

# Test it
if __name__ == "__main__":
    sample_job = """
    Senior Python Engineer at TechCorp

    5+ years Python, FastAPI, PostgreSQL, AWS
    Salary: $150K-$200K
    Remote OK
    """

    job = parse_job_instructor(sample_job)
    print(job.model_dump_json(indent=2))
```

With Instructor, if the LLM returns invalid data, it automatically retries. You don't have to handle parsing errors.

### Step 4: Test with 5 real job postings

Create `test_jobs.py`:

```python
from parser_instructor import parse_job_instructor

jobs = [
    """
    Data Scientist - TensorFlow Expert
    Company: AI Corp

    We need a Data Scientist with 3+ years in TensorFlow and PyTorch.
    Work with large datasets. Build ML pipelines. Remote possible.
    Salary: $120K-$160K
    """,
    """
    Junior Frontend Developer

    HTML, CSS, React required. 0-2 years OK.
    Startup in NYC (on-site preferred).
    Will train the right person.
    """,
    """
    DevOps Engineer - Cloud Infrastructure

    - Kubernetes experience required
    - AWS or GCP (prefer both)
    - 5+ years infrastructure
    - Salary negotiable
    - Fully remote
    """,
    """
    Product Manager

    Looking for a PM who can talk to customers.
    No specific tech required. MBA preferred.
    Based in SF. Some travel expected.
    """,
    """
    Full Stack Developer - Node.js + React

    2-4 years experience. Node.js, React, PostgreSQL, Docker.
    $100,000 base + equity
    Remote
    """
]

if __name__ == "__main__":
    for i, job_text in enumerate(jobs, 1):
        print(f"\n=== Job {i} ===")
        try:
            parsed = parse_job_instructor(job_text)
            print(parsed.model_dump_json(indent=2))
        except Exception as e:
            print(f"ERROR: {e}")
```

Run this. Document which ones parse well and which ones fail. This tells you where your schema needs adjustment.

### Step 5: Handle edge cases

Update the model to be more forgiving:

```python
from pydantic import field_validator

class JobPosting(BaseModel):
    title: str
    company: str
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    skills: List[str] = Field(default_factory=list)
    remote: bool = False
    experience_years: Optional[int] = None

    @field_validator('title', 'company')
    @classmethod
    def clean_strings(cls, v):
        """Remove extra whitespace and lowercase"""
        if isinstance(v, str):
            return v.strip()
        return v

    @field_validator('salary_min', 'salary_max')
    @classmethod
    def validate_salary(cls, v):
        if v is not None and v <= 0:
            return None  # Invalid salary -> treat as missing
        return v

    @field_validator('experience_years')
    @classmethod
    def validate_exp(cls, v):
        if v is not None and (v < 0 or v > 60):
            return None
        return v
```

### Step 6: Add batch processing

Create `batch_processor.py`:

```python
import csv
from pathlib import Path
from parser_instructor import parse_job_instructor

def process_job_folder(folder_path: str, output_csv: str = "parsed_jobs.csv"):
    """Process all .txt files in a folder"""

    job_files = list(Path(folder_path).glob("*.txt"))
    results = []

    for job_file in job_files:
        print(f"Processing {job_file.name}...")
        with open(job_file, "r") as f:
            job_text = f.read()

        try:
            parsed = parse_job_instructor(job_text)
            results.append(parsed)
            print(f"  ✓ {parsed.title} at {parsed.company}")
        except Exception as e:
            print(f"  ✗ Failed: {e}")

    # Export to CSV
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Title", "Company", "Min Salary", "Max Salary", "Skills", "Remote", "Experience"])

        for job in results:
            writer.writerow([
                job.title,
                job.company,
                job.salary_min,
                job.salary_max,
                "; ".join(job.skills),
                job.remote,
                job.experience_years
            ])

    print(f"\nExported {len(results)} jobs to {output_csv}")
    return results

if __name__ == "__main__":
    jobs = process_job_folder("./job_postings")
```

Usage:
```bash
# Put .txt files in job_postings/ folder
python batch_processor.py
# Creates parsed_jobs.csv
```

### Step 7: Add match scoring against your resume

Create `resume_matcher.py`:

```python
from parser_instructor import parse_job_instructor

def score_match(job_posting, resume_skills: list[str]) -> dict:
    """Score how well a job matches your skills"""

    job_skills_lower = [s.lower() for s in job_posting.skills]
    resume_skills_lower = [s.lower() for s in resume_skills]

    # Find matches
    matched = []
    missing = []

    for skill in job_skills_lower:
        if skill in resume_skills_lower:
            matched.append(skill)
        else:
            missing.append(skill)

    match_pct = len(matched) / len(job_skills_lower) if job_skills_lower else 0

    return {
        "title": job_posting.title,
        "company": job_posting.company,
        "match_pct": match_pct,
        "matched_skills": matched,
        "missing_skills": missing,
        "salary_range": f"${job_posting.salary_min or '?'}K - ${job_posting.salary_max or '?'}K"
    }

# Usage
if __name__ == "__main__":
    my_skills = ["Python", "FastAPI", "PostgreSQL", "React", "Docker", "AWS"]

    job_text = "Senior Python Engineer - FastAPI, PostgreSQL, React, Kubernetes. 5 years required."
    job = parse_job_instructor(job_text)

    score = score_match(job, my_skills)
    print(f"Match: {score['match_pct']*100:.0f}%")
    print(f"Matched: {score['matched_skills']}")
    print(f"Missing: {score['missing_skills']}")
```

### Step 8: Build a FastAPI endpoint

Create `api.py`:

```python
from fastapi import FastAPI
from pydantic import BaseModel
from parser_instructor import parse_job_instructor, JobPosting

app = FastAPI(title="Job Parser API")

class JobRequest(BaseModel):
    job_text: str

@app.post("/parse", response_model=JobPosting)
def parse_job_endpoint(request: JobRequest):
    """Parse a job posting and return structured data"""
    return parse_job_instructor(request.job_text)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

Run it and test in Swagger UI:
```bash
python api.py
# Visit http://localhost:8000/docs
```

POST to `/parse` with:
```json
{
  "job_text": "Senior Python Engineer at TechCorp. 5+ years. FastAPI, PostgreSQL. $150K-$200K. Remote."
}
```

Get back structured JSON.

## GitHub Setup

README:

```markdown
# Week 4: Job Posting Parser

## Quick Start
```bash
pip install openai instructor pydantic python-dotenv
python api.py
# POST to http://localhost:8000/docs
```

## Examples

**Parse single job:**
```python
from parser_instructor import parse_job_instructor
job = parse_job_instructor("Senior Python Engineer...")
print(job.skills)  # Structured list
```

**Batch process:**
```python
from batch_processor import process_job_folder
jobs = process_job_folder("./job_postings")
```

**Score match:**
```python
from resume_matcher import score_match
score = score_match(job, ["Python", "FastAPI", "Docker"])
```

## Key Learnings
- Pydantic validates data automatically
- OpenAI JSON mode guarantees valid JSON
- Instructor adds automatic retries + validation
- Structured output = processable data
```

## What You'll Understand After This Week

- Why unstructured text is problematic for applications
- How to define data models with Pydantic
- The difference between OpenAI's JSON mode and Instructor
- Validation with Pydantic (field_validator, constraints)
- Handling missing/ambiguous data gracefully
- Batch processing with structured outputs
- Building APIs that return validated JSON

## Common Mistakes

1. **Over-constrained models** — If you make every field required, the LLM fails. Use `Optional` for things that might not appear in the job posting.

2. **Not validating** — Just because you request JSON doesn't mean it's valid. Use Pydantic validators to catch garbage (negative salaries, impossible experience levels).

3. **Ignoring validation errors** — When Instructor retries and still fails, that tells you something important. Document those failures and update your schema.

4. **Too many fields** — If your model has 20 fields, the LLM will hallucinate some. Start with essential fields (title, company, skills). Add more only if needed.
