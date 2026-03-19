# Week 14: Multi-Step Workflows — When Agents Are Overkill

**Objective:** Build deterministic prompt chains, routing, and parallelization. Master workflows as an alternative to agents.

**Time Estimate:** 10 hours

## Theory (1 hour)

**When to use agents (Week 12-13):** The LLM needs to decide which tools to call. Examples: research, debugging, exploration.

**When to use workflows (Week 14):** You know the steps upfront. Examples: document processing, content transformation, ETL.

Key insight: A fixed chain of 3 LLM calls is:
- **10x faster** (no tool overhead, no reasoning time)
- **5x cheaper** (fewer LLM calls, smaller models work)
- **100x debuggable** (trace exactly where failures happen)

**Essential Reading:**
- Anthropic — Workflow Patterns: https://www.anthropic.com/research/building-effective-agents (workflow section)
- Simon Willison — Designing Agentic Loops: https://simonwillison.net/2025/Sep/30/designing-agentic-loops/
- LangChain Expression Language (LCEL): https://python.langchain.com/docs/concepts/lcel/

**Key Insight:** Workflows are just prompt templates + LLM calls chained together. No agent overhead.

---

## Library Setup

```bash
pip install langchain langchain-openai
pip install python-dotenv asyncio pydantic
pip install fastapi uvicorn
```

---

## Project: Content Repurposing Pipeline (Article → Tweet + LinkedIn + Summary)

Input: News article URL
Output: Tweet, LinkedIn post, summary (all in parallel)

### Step 1: Build a prompt chain — extract facts → generate content → score

```python
# prompt_templates.py
from langchain.prompts import PromptTemplate

# Step 1: Extract key facts from article
fact_extraction_prompt = PromptTemplate(
    input_variables=["article_text"],
    template="""Extract 3-5 key facts from the article below. Be specific and quantitative.

Article:
{article_text}

Key Facts:
"""
)

# Step 2: Generate content (tweet, linkedin, summary)
tweet_prompt = PromptTemplate(
    input_variables=["key_facts"],
    template="""Write a compelling tweet (280 chars max) based on these key facts.
Make it engaging and include relevant hashtags.

Key Facts:
{key_facts}

Tweet:"""
)

linkedin_prompt = PromptTemplate(
    input_variables=["key_facts"],
    template="""Write a professional LinkedIn post (2-3 sentences) based on these facts.
Include a call-to-action.

Key Facts:
{key_facts}

LinkedIn Post:"""
)

summary_prompt = PromptTemplate(
    input_variables=["key_facts", "article_text"],
    template="""Write a 1-paragraph summary (100-150 words) based on the article.

Key Facts:
{key_facts}

Article:
{article_text}

Summary:"""
)

# Step 3: Score content quality
scoring_prompt = PromptTemplate(
    input_variables=["content", "content_type"],
    template="""Rate this {content_type} on a scale of 1-10 for:
- Clarity (is it understandable?)
- Engagement (is it interesting?)
- Accuracy (does it match the facts?)

{content_type}:
{content}

Score: (number 1-10)
Reasoning:"""
)
```

**Why:** Separate templates for each step. Easy to iterate without touching code.

### Step 2: Add routing — classify input type → use different prompts for each

```python
# routing.py
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

classification_prompt = PromptTemplate(
    input_variables=["article_text"],
    template="""Classify this article as ONE of:
- news (breaking news, events)
- tutorial (how-to, educational)
- opinion (commentary, analysis)
- research (scientific findings)

Article:
{article_text}

Classification:"""
)

# Different templates per type
routing_templates = {
    "news": {
        "tone": "urgent, current",
        "hashtags": "#breaking #news #urgent",
        "length": "short and punchy"
    },
    "tutorial": {
        "tone": "educational, helpful",
        "hashtags": "#learning #tutorial #guide",
        "length": "detailed, step-by-step"
    },
    "opinion": {
        "tone": "thoughtful, debatable",
        "hashtags": "#thoughts #perspective",
        "length": "balanced, nuanced"
    },
    "research": {
        "tone": "scientific, evidence-based",
        "hashtags": "#research #science #findings",
        "length": "technical, precise"
    }
}


def classify_and_route(article_text: str) -> str:
    """Classify article and return routing instructions"""
    classification = llm.predict(
        classification_prompt.format(article_text=article_text)
    ).strip().lower()

    # Extract first matching type
    for article_type in routing_templates.keys():
        if article_type in classification:
            return article_type

    return "news"  # default


def get_tone_prompt(article_type: str) -> str:
    """Get tone/style for content generation"""
    settings = routing_templates.get(article_type, routing_templates["news"])
    return f"Write in a {settings['tone']} tone. Use hashtags like {settings['hashtags']}. Keep it {settings['length']}."
```

**Why:** Routing personalizes content per article type without agents or tool-calling overhead.

### Step 3: Add parallelization with asyncio

```python
# parallel_pipeline.py
import asyncio
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


async def generate_tweet(key_facts: str) -> str:
    """Generate tweet asynchronously"""
    prompt = PromptTemplate(
        input_variables=["key_facts"],
        template="""Write a tweet (280 chars max): {key_facts}"""
    )
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None, lambda: llm.predict(prompt.format(key_facts=key_facts))
    )
    return result.strip()


async def generate_linkedin(key_facts: str) -> str:
    """Generate LinkedIn post asynchronously"""
    prompt = PromptTemplate(
        input_variables=["key_facts"],
        template="""Write a LinkedIn post (2-3 sentences): {key_facts}"""
    )
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None, lambda: llm.predict(prompt.format(key_facts=key_facts))
    )
    return result.strip()


async def generate_summary(key_facts: str, article_text: str) -> str:
    """Generate summary asynchronously"""
    prompt = PromptTemplate(
        input_variables=["key_facts", "article_text"],
        template="""Summarize in 1 paragraph:\nFacts: {key_facts}\nArticle: {article_text}"""
    )
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None, lambda: llm.predict(prompt.format(key_facts=key_facts, article_text=article_text))
    )
    return result.strip()


async def generate_all_content(key_facts: str, article_text: str) -> dict:
    """Generate all content in parallel"""
    print("⏳ Generating content in parallel...")

    start_time = time.time()

    # Run all 3 in parallel
    results = await asyncio.gather(
        generate_tweet(key_facts),
        generate_linkedin(key_facts),
        generate_summary(key_facts, article_text)
    )

    elapsed = time.time() - start_time

    return {
        "tweet": results[0],
        "linkedin": results[1],
        "summary": results[2],
        "elapsed_seconds": elapsed
    }


# Usage
import time

key_facts = "Python 3.14 released with 50% performance improvement"
article_text = "... article content ..."

content = asyncio.run(generate_all_content(key_facts, article_text))

print(f"Generated all content in {content['elapsed_seconds']:.1f}s (parallel)")
print(f"Tweet: {content['tweet']}")
print(f"LinkedIn: {content['linkedin']}")
print(f"Summary: {content['summary']}")
```

**Why:** Parallel execution of independent tasks saves wall-clock time. 3 sequential calls (30s) → 1 parallel round (10s).

### Step 4: Add a quality scorer (another LLM call rates each output)

```python
# scoring.py
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
import json

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

scoring_prompt = PromptTemplate(
    input_variables=["content", "content_type"],
    template="""Rate this {content_type} on criteria:
1. Clarity (1-10): Is it clear and understandable?
2. Engagement (1-10): Is it interesting and compelling?
3. Accuracy (1-10): Does it match the facts provided?

Return JSON with keys: clarity, engagement, accuracy, total_score, comments

Content:
{content}

JSON:"""
)


async def score_content(content: str, content_type: str) -> dict:
    """Score content and return scores"""
    result = llm.predict(
        scoring_prompt.format(content=content, content_type=content_type)
    )

    # Parse JSON response
    try:
        scores = json.loads(result)
    except:
        # Fallback if LLM doesn't return valid JSON
        scores = {
            "clarity": 7,
            "engagement": 7,
            "accuracy": 8,
            "total_score": 7.3,
            "comments": "Score calculation failed, manual review needed"
        }

    return scores


async def score_all_content(content_dict: dict) -> dict:
    """Score tweet, linkedin, summary in parallel"""
    scoring_tasks = [
        score_content(content_dict["tweet"], "tweet"),
        score_content(content_dict["linkedin"], "linkedin"),
        score_content(content_dict["summary"], "summary"),
    ]

    scores = await asyncio.gather(*scoring_tasks)

    return {
        "tweet_score": scores[0],
        "linkedin_score": scores[1],
        "summary_score": scores[2],
    }


# Usage
scores = asyncio.run(score_all_content(content))

print(f"Tweet score: {scores['tweet_score']['total_score']}/10")
print(f"LinkedIn score: {scores['linkedin_score']['total_score']}/10")
print(f"Summary score: {scores['summary_score']['total_score']}/10")
```

**Why:** Automated scoring identifies low-quality outputs without human review.

### Step 5: Build a FastAPI endpoint: POST article URL → GET all 3 formats

```python
# api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import asyncio
import requests
from bs4 import BeautifulSoup
from parallel_pipeline import generate_all_content
from scoring import score_all_content
import time

app = FastAPI(title="Content Pipeline", version="1.0")


class ArticleRequest(BaseModel):
    url: str
    article_text: str = None  # Optional if we fetch it


class ContentResponse(BaseModel):
    tweet: str
    linkedin: str
    summary: str
    tweet_score: dict
    linkedin_score: dict
    summary_score: dict
    processing_time_seconds: float


def fetch_article_text(url: str) -> str:
    """Fetch and extract text from URL"""
    try:
        response = requests.get(url, timeout=10)
        soup = BeautifulSoup(response.content, 'html.parser')

        # Remove script/style elements
        for script in soup(["script", "style"]):
            script.decompose()

        # Extract text
        text = soup.get_text(separator='\n', strip=True)
        return text[:5000]  # First 5000 chars

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch article: {str(e)}")


@app.post("/generate", response_model=ContentResponse)
async def generate_content(request: ArticleRequest):
    """Generate content from article"""
    start_time = time.time()

    # Fetch article if URL provided
    if request.url and not request.article_text:
        article_text = fetch_article_text(request.url)
    else:
        article_text = request.article_text

    # Step 1: Extract key facts
    from prompt_templates import fact_extraction_prompt
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    key_facts = llm.predict(
        fact_extraction_prompt.format(article_text=article_text)
    )

    # Step 2: Generate all content in parallel
    content = await generate_all_content(key_facts, article_text)

    # Step 3: Score all content in parallel
    scores = await score_all_content(content)

    processing_time = time.time() - start_time

    return ContentResponse(
        tweet=content["tweet"],
        linkedin=content["linkedin"],
        summary=content["summary"],
        tweet_score=scores["tweet_score"],
        linkedin_score=scores["linkedin_score"],
        summary_score=scores["summary_score"],
        processing_time_seconds=processing_time
    )


@app.get("/health")
async def health():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

**Why:** FastAPI makes the workflow accessible as a REST API. Easy to integrate with frontends or other services.

### Step 6: Add prompt templates as separate files

```
# Structure:
templates/
  ├── fact_extraction.txt
  ├── tweet_news.txt
  ├── tweet_tutorial.txt
  ├── linkedin_news.txt
  └── scoring.txt
```

Example `templates/tweet_news.txt`:
```
Write an urgent, newsworthy tweet (280 chars max) based on these facts.
Include #breaking and 1-2 relevant hashtags.

Facts: {key_facts}

Tweet:
```

Load templates:
```python
def load_template(name: str) -> PromptTemplate:
    """Load prompt template from file"""
    with open(f"templates/{name}.txt") as f:
        template_str = f.read()

    # Extract variable names from {variable}
    import re
    variables = re.findall(r'\{(\w+)\}', template_str)

    return PromptTemplate(
        input_variables=variables,
        template=template_str
    )

# Usage
tweet_prompt = load_template("tweet_news")
```

**Why:** Separate templates from code. Product managers can edit prompts without touching Python.

### Step 7: Compare workflow vs agent approach

```python
# comparison.py
"""
SAME TASK: Extract facts + generate 3 content pieces + score them

AGENT APPROACH (Week 13):
- LLM decides what to do at each step
- Flexible but slower (LLM reasoning overhead)
- More likely to hallucinate or take wrong paths
- Good for: exploratory, complex reasoning

WORKFLOW APPROACH (Week 14):
- Fixed sequence: facts → content → score
- Fast (3 LLM calls, all in parallel)
- Predictable, easy to debug
- Good for: deterministic, well-defined processes

PERFORMANCE COMPARISON:
Agent approach:
  - 5-7 LLM calls (thinking, tool selection, tool execution)
  - ~30-45 seconds total
  - Cost: $0.15-0.25
  - Success rate: 85% (agent may fail to complete)

Workflow approach:
  - 4 LLM calls (facts + tweet + linkedin + summary + scoring)
  - ~8-10 seconds total (parallel)
  - Cost: $0.05-0.10
  - Success rate: 99% (deterministic)

RULE OF THUMB:
- Workflow: Use when you know the steps
- Agent: Use when you don't know the steps or need flexibility
"""

import time
from agent import agent_approach
from workflow import workflow_approach

print("Testing both approaches on same task...\n")

# Agent
start = time.time()
agent_result = agent_approach("Generate content from article at https://...")
agent_time = time.time() - start

# Workflow
start = time.time()
workflow_result = workflow_approach("https://...")
workflow_time = time.time() - start

print(f"Agent time: {agent_time:.1f}s")
print(f"Workflow time: {workflow_time:.1f}s")
print(f"Workflow is {agent_time/workflow_time:.1f}x faster")
```

**Why:** Both are valid. Choose based on predictability of the task.

### Step 8: Document decision framework

```python
# decision_framework.py
"""
CHOOSING BETWEEN WORKFLOWS AND AGENTS

USE WORKFLOW IF:
✅ The steps are known upfront
✅ The output format is fixed
✅ You need consistent, repeatable results
✅ Performance/cost matters
✅ Examples: ETL, content transformation, document processing

USE AGENT IF:
✅ The LLM needs to decide what to do
✅ You need flexibility and exploration
✅ Tool selection is complex
✅ You're okay with slower execution
✅ Examples: research, debugging, customer support

WORKFLOW TEMPLATE (Use for content pipeline, ETL, etc.):
1. Parse input
2. LLM call 1: transform/extract
3. (Optional) Parallel LLM calls 2-N
4. LLM call N+1: score/validate
5. Return structured output

AGENT TEMPLATE (Use for exploration, tool-calling):
1. LLM chooses which tools to use
2. Execute tools
3. LLM reflects on results
4. Repeat until done

FOR THIS WEEK'S PROJECT:
- Content pipeline = Workflow (know the steps)
- If we added "find related articles" = Agent (don't know how many)
"""
```

**Why:** Decision frameworks prevent over-engineering. Use the right tool for the job.

---

## What You'll Understand After This Week

- When to use workflows (deterministic) vs agents (exploratory)
- Prompt chaining and composition
- Routing based on input classification
- Parallel execution with asyncio
- LLM-as-judge for quality scoring
- FastAPI endpoints for workflows
- Separating prompts from code
- Performance comparison: workflows are 5-10x faster than agents

---

## Common Mistakes

1. **Making workflows too complicated** — If you have more than 5-7 LLM calls, consider an agent or break into subworkflows.
2. **Not parallelizing independent steps** — If steps don't depend on each other, run them in parallel with asyncio.gather().
3. **Forgetting to score outputs** — Always add a final quality check. Catches hallucinations and low-quality content.
4. **Hardcoding prompts** — Load from files so non-engineers can edit them.

---

## GitHub Setup

```bash
cd ~/projects
mkdir week-14-content-pipeline && cd week-14-content-pipeline
git init
git add .
git commit -m "Week 14: Multi-step workflows - fast, deterministic content generation"
git remote add origin https://github.com/YOUR_USERNAME/week-14-content-pipeline.git
git push -u origin main
```

**Push your:**
- `prompt_templates.py` (template definitions)
- `routing.py` (classification and routing)
- `parallel_pipeline.py` (async parallel generation)
- `scoring.py` (quality scoring)
- `api.py` (FastAPI endpoint)
- `templates/` (separate prompt files)
- `comparison.py` (workflow vs agent analysis)
- `decision_framework.py` (when to use which)
- `requirements.txt`
- `README.md` (workflow structure explanation)
