# Week 24: Capstone Project — Build Your Portfolio Piece

## Overview

Weeks 1-23 taught you the building blocks. Week 24 is about assembly: building a complete AI product from scratch, deploying it, and shipping it to the world.

This is the capstone. It's your portfolio piece showing you can go end-to-end: requirements → architecture → implementation → evaluation → deployment.

**Time commitment:** 40 hours (full week, full-time)
**Prerequisites:** All previous weeks (especially 1-23)

---

## The Challenge

Pick **one** of three capstone projects. Build it from zero to production-ready in one week.

---

## Option A: AI Code Documentation Generator

**What it does:**
- User uploads or points to a GitHub repo
- App extracts Python functions, classes, docstrings
- LLM generates professional documentation
- Builds a searchable Q&A interface over the code
- User can ask "What does the auth module do?" and get smart answers

**Tech stack required:**
- GitHub API (fetch code)
- Code parsing (AST)
- RAG over codebase (Week 8-11)
- LLM for generation (Week 5 tool calling)
- Agent for multi-step reasoning (Week 12-13)
- Streamlit UI (Week 6)
- Docker deployment (Week 17)
- Monitoring (Week 19)

**Why build this:**
- Solves real problem (documentation is hard)
- Demonstrates multiple AI techniques
- Impressive portfolio piece
- Potential business angle

**Example interaction:**
```
User: Upload https://github.com/mycompany/auth-service
App: ✓ Cloned and parsed 24 files
     Found: 18 classes, 142 functions
     Generating docs...

Q: What's the authentication flow?
A: The service uses JWT tokens. Users login via POST /auth/login,
   which validates credentials and returns a signed token...
   (generated from analyzing login_user(), validate_token(), etc.)
```

---

## Option B: AI Data Analysis Assistant

**What it does:**
- User uploads CSV/Excel with data
- App allows natural language queries: "What was our best month?"
- Backend writes Python code to analyze
- Generates matplotlib charts
- Creates natural language report
- All in one click

**Tech stack required:**
- File upload (Week 6)
- Structured outputs (Week 4)
- Tool calling / Code execution (Week 5, 12)
- Agents (Week 12-13)
- LLM for reasoning
- Pandas for data manipulation
- Matplotlib for visualization
- Streamlit for UI
- Docker deployment

**Why build this:**
- Business use case (every company has data)
- Combines code generation + visualization
- Shows agent reasoning
- Fun to demo

**Example interaction:**
```
User: Upload sales_2024.csv
App: Loaded 10,000 rows, columns: date, product, revenue, region

Q: What was our best-selling product by region?
A: [Writes Python code to group and aggregate]
   [Generates bar chart]
   [Writes summary]: "Widgets dominated in North America ($5.2M),
    while Gadgets led in Europe ($3.8M)..."
```

---

## Option C: Domain-Specific Knowledge Base (Advanced)

**What it does:**
- Upload domain-specific documents (legal contracts, medical research, finance reports)
- Fine-tuned model for domain language (Week 23)
- Multi-step reasoning for complex queries
- Automated evaluation pipeline with domain test set
- Full deployment with monitoring and cost tracking

**Tech stack required:**
- Document ingestion + chunking (Week 8)
- Vector database (Week 9)
- RAG pipeline (Week 11)
- Fine-tuning (Week 23)
- Structured outputs (Week 4)
- LLM evaluation (Week 10)
- Monitoring (Week 19)
- Cost tracking (Week 20)
- Docker + auth + security (Week 17-18)

**Why build this:**
- Most technically sophisticated
- Highest ROI in enterprise (domain knowledge is valuable)
- Demonstrates mastery of retrieval + fine-tuning
- Real business potential

**Example (Legal):**
```
User: Upload 50 employment contracts
      Generate golden test set of 20 key questions
App: ✓ Indexed 50 contracts
     ✓ Fine-tuned Llama on legal language
     ✓ Evaluated: 85% accuracy on test set

Q: What's the notice period in our employment contracts?
A: Most contracts specify 30 days, except senior roles
   which require 60 days. See clauses:
   - standard.pdf (page 12)
   - senior_roles.pdf (page 8)
```

---

## General Capstone Requirements (All Options)

### Architecture
- **Mermaid diagram** showing data flow
- All components from weeks 1-23:
  - ✓ Structured LLM outputs
  - ✓ Tool calling / code execution
  - ✓ RAG or fine-tuning
  - ✓ Multi-step agents
  - ✓ Evaluation pipeline
  - ✓ Error handling
  - ✓ Monitoring/observability
  - ✓ Cost tracking
  - ✓ Security (auth, validation)

### Code Quality
- Modular (not one giant file)
- Error handling (graceful failures)
- Logging (structured logs, Week 19)
- Type hints
- Functions under 30 lines

### Deployment
- `docker compose up` starts everything
- No hardcoded secrets
- Health checks
- Works on different machines
- Documented setup instructions

### Evaluation
- **Golden test set** (10-20 examples with expected outputs)
- Automated evaluation script
- Metrics dashboard
- Screenshots showing results
- Analysis: "Achieved 82% accuracy, cost $0.15/query"

### Documentation
- **README.md** with:
  - What the app does (1 paragraph)
  - Architecture diagram (Mermaid)
  - How to run it (3 commands)
  - Example usage
  - Evaluation results
- **Architecture notes** explaining design decisions
- **Lessons learned** section

### Bonus: CI/CD
- GitHub Actions workflow
- Runs evaluation on every push
- Shows test results in PR
- Flags if accuracy drops below threshold

---

## Week 24 Timeline (14 Days)

### Days 1-2: Plan Architecture

**Monday:**
1. Pick your option (A, B, or C)
2. Sketch the system:
   - User inputs/outputs
   - Data flow (Mermaid diagram)
   - Which weeks' tech you'll use
3. Create GitHub repo
4. Write `ARCHITECTURE.md`

**Example ARCHITECTURE.md:**
```markdown
# Architecture

## Flow
User → Streamlit UI
     → FastAPI backend
     → RAG retrieval (Qdrant)
     → LLM generation (GPT-4o-mini)
     → Response + cost tracking

## Components
- **Frontend**: Streamlit (Week 6)
- **Backend**: FastAPI (Week 3)
- **LLM**: OpenAI GPT-4o-mini (fallback: Llama via Ollama)
- **Retrieval**: Qdrant (Week 9)
- **Evaluation**: Golden test set + BLEU scoring (Week 10)
- **Monitoring**: Langfuse + cost tracking (Week 19-20)
- **Deployment**: Docker + docker-compose (Week 17)
- **Auth**: API keys + rate limiting (Week 18)
```

**Tuesday:**
1. Create project structure:
```
capstone-project/
├── README.md
├── ARCHITECTURE.md
├── docker-compose.yml
├── backend/
│   ├── Dockerfile
│   ├── main.py
│   ├── requirements.txt
│   ├── app/
│   │   ├── rag.py
│   │   ├── agents.py
│   │   ├── evaluation.py
│   │   └── monitoring.py
│   └── .env.example
├── frontend/
│   ├── Dockerfile
│   ├── app.py
│   └── requirements.txt
├── evaluation/
│   ├── test_set.json
│   ├── run_tests.py
│   └── results.json
└── docs/
    ├── setup.md
    └── examples.md
```

2. Create test data (golden test set)
   - 10-20 high-quality examples
   - Each: input + expected output
   - Save to `evaluation/test_set.json`

### Days 3-5: Build Core Functionality

**Wednesday (Retrieval/RAG Day):**
1. Set up Qdrant in docker-compose
2. Implement document ingestion pipeline
3. Create embedding and retrieval (Week 8-9)
4. Test: embed 10 sample docs, retrieve correctly

**Example:**
```python
# backend/app/rag.py
from qdrant_client import QdrantClient
from openai import OpenAI

class RAGPipeline:
    def __init__(self, collection_name: str = "documents"):
        self.client = QdrantClient(url="http://qdrant:6333")
        self.openai = OpenAI()
        self.collection_name = collection_name

    async def ingest_documents(self, documents: list[str]):
        """Add documents to vector store."""
        for doc in documents:
            embedding = self.openai.embeddings.create(
                input=doc,
                model="text-embedding-3-small"
            ).data[0].embedding

            self.client.upsert(
                collection_name=self.collection_name,
                points=[{
                    "id": hash(doc),
                    "vector": embedding,
                    "payload": {"text": doc}
                }]
            )

    async def retrieve(self, query: str, top_k: int = 3) -> list[str]:
        """Retrieve relevant documents."""
        query_embedding = self.openai.embeddings.create(
            input=query,
            model="text-embedding-3-small"
        ).data[0].embedding

        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=top_k
        )

        return [r.payload["text"] for r in results]
```

**Thursday (Agent/LLM Day):**
1. Implement LLM response generation
2. Add tool calling (Week 5) if needed
3. Implement multi-step reasoning (Week 12-13)
4. Test end-to-end: query → retrieve → answer

**Example:**
```python
# backend/app/agents.py
from openai import OpenAI
import json

class DocumentAgent:
    def __init__(self, rag_pipeline):
        self.rag = rag_pipeline
        self.client = OpenAI()

    async def answer(self, query: str) -> str:
        """Answer using RAG + agent reasoning."""
        # Step 1: Retrieve
        docs = await self.rag.retrieve(query)
        doc_context = "\n".join(docs)

        # Step 2: Generate with context
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": f"Answer based on these documents:\n{doc_context}"
                },
                {"role": "user", "content": query}
            ]
        )

        return response.choices[0].message.content
```

**Friday (Streamlit UI Day):**
1. Build Streamlit frontend (Week 6)
2. Connect to backend
3. Add file upload / input handling
4. Display results nicely

**Example:**
```python
# frontend/app.py
import streamlit as st
import requests

st.title("Code Documentation Generator")

uploaded_file = st.file_uploader("Upload Python file")
if uploaded_file:
    code = uploaded_file.read().decode()
    st.code(code, language="python")

    if st.button("Generate Docs"):
        response = requests.post(
            "http://localhost:8000/generate",
            json={"code": code}
        )
        docs = response.json()["documentation"]
        st.markdown(docs)
```

### Days 6-8: Add Evaluation & Monitoring

**Monday (Evaluation):**
1. Implement evaluation function (Week 10)
   - Compare outputs to golden test set
   - Calculate accuracy/F1/BLEU
2. Create test runner script
3. Run on 10-20 examples
4. Document results

**Example:**
```python
# evaluation/run_tests.py
import json
import requests
from typing import List, Dict

def evaluate_capstone(test_file: str = "test_set.json") -> Dict:
    """Run evaluation on test set."""
    with open(test_file) as f:
        test_cases = json.load(f)

    results = []

    for i, test in enumerate(test_cases):
        # Query the app
        response = requests.post(
            "http://localhost:8000/answer",
            json={"query": test["input"]}
        )

        output = response.json()["answer"]
        expected = test["expected"]

        # Simple evaluation: exact match
        is_correct = output.strip() == expected.strip()

        results.append({
            "test": i + 1,
            "input": test["input"],
            "expected": expected,
            "got": output,
            "correct": is_correct
        })

    accuracy = sum(1 for r in results if r["correct"]) / len(results)

    return {
        "accuracy": accuracy,
        "total_tests": len(results),
        "results": results
    }

if __name__ == "__main__":
    results = evaluate_capstone()
    print(f"Accuracy: {results['accuracy']:.1%}")

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
```

**Tuesday (Monitoring):**
1. Add Langfuse tracing (Week 19)
2. Add cost tracking (Week 20)
3. Create dashboard endpoint
4. Screenshot metrics

**Example endpoint:**
```python
@app.get("/metrics")
async def get_metrics():
    """Return current metrics."""
    return {
        "requests_today": 42,
        "avg_latency_ms": 1250,
        "total_cost_usd": 0.23,
        "error_rate": 0.02
    }
```

**Wednesday (Docker):**
1. Write Dockerfiles for frontend/backend
2. Create docker-compose.yml
3. Test: `docker compose up` starts everything
4. Verify works from fresh container

### Days 9-10: Deployment & Documentation

**Thursday:**
1. Clean up code (remove debug prints, type hints, docstrings)
2. Write comprehensive README
3. Add setup instructions
4. Create architecture diagram (Mermaid)
5. Screenshot the app in action

**README.md template:**
```markdown
# Capstone: [Project Name]

## Overview
One paragraph describing what the app does and why it matters.

## Quick Start

Prerequisites: Docker, Docker Compose

```bash
# Clone repo
git clone https://github.com/YOUR_USERNAME/capstone.git
cd capstone

# Create .env
cp .env.example .env
# Edit .env with API keys

# Run
docker compose up
```

Visit http://localhost:8501

## Architecture

[Include Mermaid diagram]

```
User
  ↓ (Streamlit)
Frontend
  ↓ (HTTP)
Backend (FastAPI)
  ↓ (Python)
RAG + LLM
  ↓ (GPT-4o-mini)
Response
```

## Evaluation Results

- **Test Set Size**: 20 examples
- **Accuracy**: 82%
- **Avg Latency**: 1.2s
- **Cost per Query**: $0.015

Results: `evaluation/results.json`

## Usage Examples

### Example 1: [Your domain]
```
Input: [sample input]
Output: [sample output]
```

## Project Structure

- `backend/`: FastAPI server, RAG pipeline, LLM calls
- `frontend/`: Streamlit UI
- `evaluation/`: Test set and evaluation scripts
- `docker-compose.yml`: One-command setup

## Tech Stack

- LLM: GPT-4o-mini (fallback: Llama 3.1 via Ollama)
- Retrieval: Qdrant (Week 9)
- Framework: FastAPI (Week 3)
- UI: Streamlit (Week 6)
- Monitoring: Langfuse (Week 19)
- Deployment: Docker (Week 17)

## Lessons Learned

1. [Key lesson 1]
2. [Key lesson 2]
3. [Key lesson 3]

## Future Work

- [ ] Add user authentication
- [ ] Deploy to cloud (AWS/GCP/Azure)
- [ ] Fine-tune model on domain data
- [ ] Add streaming responses

## License

MIT
```

**Friday:**
1. Test everything end-to-end
2. Create GitHub repo
3. Push code
4. Write capstone summary

### Days 11-12: Polish & Deploy

**Monday:**
1. Code review (your own code)
   - Any hardcoded values? Move to .env
   - Confusing variable names? Rename
   - Long functions? Break up
   - Error handling? Add try-catch
2. Test error cases
   - Empty input
   - Network timeout
   - Invalid API key
   - LLM refuses to answer
3. Document edge cases in README

**Tuesday:**
1. Deploy somewhere public (optional but impressive)
   - Render.com (free tier)
   - Replit
   - Hugging Face Spaces
   - Modal
2. Add "Live Demo" link to README
3. Get feedback from peers
4. Final polish

### Days 13-14: Final Presentation

**Wednesday:**
1. Write a **project summary** (for LinkedIn/portfolio):
   ```
   Built an end-to-end AI system that [what it does].

   Tech: [list tech you used]

   Results: [accuracy/latency/cost metrics]

   Lessons: [what you learned]
   ```

2. Record a **2-minute demo video** (optional but powerful)
   - Show uploading data
   - Show a few queries
   - Show monitoring dashboard

3. Create **GitHub README** with all sections above

**Thursday:**
1. Final review
2. Push final changes
3. Share on Twitter/LinkedIn with demo
4. Celebrate! 🎉

---

## Evaluation Rubric (Self-Grade)

**Architecture (20 pts)**
- [ ] 5: Clear Mermaid diagram
- [ ] 5: Uses 5+ weeks of tech
- [ ] 5: Modular code structure
- [ ] 5: Error handling + logging

**Implementation (30 pts)**
- [ ] 10: Core feature works end-to-end
- [ ] 10: UI/UX is clean and intuitive
- [ ] 10: No hardcoded secrets, .env used

**Evaluation (20 pts)**
- [ ] 10: Golden test set (10+ examples)
- [ ] 10: Metrics showing accuracy/latency/cost

**Deployment (20 pts)**
- [ ] 5: `docker compose up` works
- [ ] 5: README with setup instructions
- [ ] 5: Works on different machines
- [ ] 5: Health checks, logging

**Documentation (10 pts)**
- [ ] 5: Comprehensive README
- [ ] 5: Architecture explained

**TOTAL: 100 pts**

---

## What You'll Understand After This Week

- **Full product development cycle** — Idea → architecture → build → test → deploy
- **Technical decision-making** — When to use which tech (RAG vs fine-tuning, API vs local, etc.)
- **System integration** — Multiple components working together reliably
- **Evaluation and metrics** — How to measure success beyond "it works"
- **Production thinking** — Error handling, monitoring, cost efficiency
- **Documentation** — How to explain complex systems clearly
- **Portfolio building** — Creating work that impresses others

---

## Common Mistakes

1. **Overscoping (doing too much)**
   - ❌ "I'll build Option A + Option B + fine-tuned model + custom UI framework"
   - ✅ Pick one option, do it really well

2. **No evaluation**
   - ❌ "It works when I tested it"
   - ✅ Formal test set, metrics, compare to baseline

3. **Skipping documentation**
   - ❌ Code only, no README
   - ✅ Someone else can run it without asking

4. **Not monitoring production**
   - ❌ App is deployed but you don't know if it's broken
   - ✅ Logging, alerting, cost tracking

---

## GitHub Push Instructions

```bash
# Final commit
git add .
git commit -m "Week 24: Capstone - [project name]

Architecture: [summary of tech stack]

Evaluation: [accuracy/metrics]

Deployment: Docker + docker-compose

See README.md for full details."

git push origin main
```

---

## What's Next (After Week 24)

Congratulations! You've completed the AI Engineer roadmap. You know:

- ✓ LLM fundamentals (APIs, prompting, tokens)
- ✓ Advanced retrieval (RAG, vector search, reranking)
- ✓ Multi-step reasoning (agents, tool use, chains)
- ✓ Production systems (deployment, monitoring, cost optimization)
- ✓ Specialized models (open-source, fine-tuning, serving at scale)

**Next steps:**
1. **Ship your capstone** — Make it accessible to others
2. **Get feedback** — From peers, mentors, online communities
3. **Iterate** — Add features, improve accuracy, reduce cost
4. **Learn from mistakes** — What would you do differently?
5. **Build your next project** — Apply lessons to a new idea

**Or specialize:**
- **LLM Systems**: Deep dive into agents, planning, reasoning
- **Retrieval**: Document systems, semantic search, entity linking
- **Fine-tuning**: Custom models, domain adaptation, efficiency
- **Deployment**: Serving at scale, multi-modal systems, real-time inference
- **Evaluation**: Benchmarking, alignment, safety testing

You're ready. Now go build something amazing.

---

## Resources

**Example Capstone Projects:**
- GPT Engineer (https://github.com/AntonOsika/gpt-engineer)
- Auto-GPT (https://github.com/Significant-Gravitas/AutoGPT)
- Langchain Templates (https://github.com/langchain-ai/langchain/tree/master/templates)

**Inspiration:**
- ProductHunt
- Hacker News (Show HN)
- GitHub Trending
- Twitter AI community

**Where to Deploy:**
- Render.com (free tier)
- Replit
- Hugging Face Spaces
- Modal.com
- AWS SageMaker
- Google Cloud Run

---

**Final thought:** The difference between a junior and senior engineer isn't knowledge—it's shipping. You now know the tech. Go build something people use.

Good luck! 🚀
