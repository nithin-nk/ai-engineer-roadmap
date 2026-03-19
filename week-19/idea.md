# Week 19: Monitoring + Observability — See Everything

## Overview

Your app is deployed and secure, but you're flying blind. You can't see:
- What's taking so long? (Is it retrieval or LLM?)
- Which queries failed and why?
- How much are LLM calls costing?
- Is Qdrant responding fast enough?

This week you'll add observability: structured logging, LLM call tracing, and dashboards that show the full picture.

**Time commitment:** 8-10 hours
**Prerequisites:** Weeks 17-18

---

## Theory: 1 hour

### Observability vs Monitoring

**Monitoring** = alerts when something is broken
**Observability** = understand why something is broken

For AI apps, you need both:
- Monitor error rates, latency, costs
- Observe: trace a single request through retrieval → LLM → response, see where it slowed down

**Reading (1 hour total):**

1. **Langfuse Overview** — https://langfuse.com/docs/observability/overview
   Focus on: What is Langfuse? How to instrument LLM apps (~20 min).

2. **LangSmith Introduction** — https://smith.langchain.com/
   Understand: Competitors in LLM tracing. What Langfuse does differently (~15 min).

3. **Structlog Documentation** — https://www.structlog.org/
   Read "Getting Started" and "Why Structlog?" (~20 min). Focus on: JSON logs, context binding.

4. **Best Practices** — Observability engineering for AI apps
   Key: Every LLM call should be traced. Every retrieval should be timed. Costs logged.

**Key concepts:**
- **Span** — A single operation (retrieve documents, call LLM, etc.) with start/end time
- **Trace** — Collection of spans for one request (user query → retrieve → LLM → response)
- **Structured logging** — JSON logs with consistent schema, easy to search and aggregate
- **Metrics** — Counters (N requests), gauges (current latency), histograms (distribution of response times)
- **Dashboards** — Visual queries: "requests per hour", "error rate", "cost per day"

---

## Library Setup

```bash
# Install observability libraries
pip install langfuse \
            structlog \
            opentelemetry-api \
            opentelemetry-sdk \
            python-json-logger

# For self-hosted Langfuse (optional, for local development)
# docker run -p 3000:3000 langfuse/langfuse:latest
```

---

## Project: Add Full Observability to Your RAG App

**Goal:** Trace every request end-to-end. See retrieval latency, LLM latency, token usage, costs.

**What you're adding:**
- Structured logging with structlog
- Langfuse integration for LLM tracing
- Custom metrics (latency, tokens, cost)
- Simple dashboard showing request metrics

---

## Step-by-Step

### Step 1: Set Up Structlog for JSON Logging

Create `backend/logging_config.py`:

```python
import structlog
import sys
from datetime import datetime

# Configure structlog globally
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer() if "--debug" in sys.argv else structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
    cache_logger_on_first_use=True,
)

def get_logger(name: str):
    """Get a named logger instance."""
    return structlog.get_logger(name)

# Usage example:
if __name__ == "__main__":
    logger = get_logger("my_app")
    logger.info("server_started", version="1.0", environment="production")
    logger.error("retrieval_failed", error="Qdrant timeout", retry_count=3)
```

Use in your FastAPI app:

```python
from backend.logging_config import get_logger
from fastapi import FastAPI
import time

app = FastAPI()
logger = get_logger("api")

@app.on_event("startup")
async def startup():
    logger.info("app_startup", timestamp=datetime.now().isoformat())

@app.post("/query")
async def query_rag(query: str, current_user: dict):
    """Query with structured logging."""
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    try:
        logger.info(
            "query_received",
            request_id=request_id,
            user=current_user["name"],
            query_length=len(query)
        )

        # Retrieval
        retrieval_start = time.time()
        docs = await retrieve_documents(query)
        retrieval_latency_ms = (time.time() - retrieval_start) * 1000

        logger.info(
            "retrieval_complete",
            request_id=request_id,
            doc_count=len(docs),
            latency_ms=int(retrieval_latency_ms)
        )

        # LLM call
        llm_start = time.time()
        answer = await call_llm(query, docs)
        llm_latency_ms = (time.time() - llm_start) * 1000

        logger.info(
            "llm_response",
            request_id=request_id,
            latency_ms=int(llm_latency_ms)
        )

        total_latency_ms = (time.time() - start_time) * 1000

        logger.info(
            "query_complete",
            request_id=request_id,
            total_latency_ms=int(total_latency_ms),
            status="success"
        )

        return {"answer": answer, "latency_ms": int(total_latency_ms)}

    except Exception as e:
        logger.error(
            "query_failed",
            request_id=request_id,
            error=str(e),
            error_type=type(e).__name__,
            latency_ms=int((time.time() - start_time) * 1000)
        )
        raise
```

**Output (JSON):**
```json
{"timestamp": "2024-01-15T10:30:15Z", "request_id": "a1b2c3d4", "user": "Test User", "query_length": 25, "event": "query_received"}
{"timestamp": "2024-01-15T10:30:15.250Z", "request_id": "a1b2c3d4", "doc_count": 3, "latency_ms": 250, "event": "retrieval_complete"}
{"timestamp": "2024-01-15T10:30:16.500Z", "request_id": "a1b2c3d4", "latency_ms": 1250, "event": "llm_response"}
{"timestamp": "2024-01-15T10:30:16.502Z", "request_id": "a1b2c3d4", "total_latency_ms": 1502, "status": "success", "event": "query_complete"}
```

### Step 2: Set Up Langfuse for LLM Tracing

Sign up at https://langfuse.com (free tier available).

```bash
pip install langfuse
```

In `backend/main.py`:

```python
from langfuse import Langfuse
from langfuse.openai_wrapper import OpenAI
import os

# Initialize Langfuse (use environment variables)
langfuse = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY", ""),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY", ""),
    host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")  # or http://localhost:3000 for self-hosted
)

# Use Langfuse's OpenAI wrapper (drop-in replacement for OpenAI client)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

async def call_llm_with_tracing(query: str, documents: list) -> str:
    """LLM call with automatic tracing to Langfuse."""

    # Create a trace for this request
    trace = langfuse.trace(
        name="rag_query",
        input={"query": query, "doc_count": len(documents)},
        user_id="user-123"  # From your current_user
    )

    # Span: Format prompt
    with trace.span(name="format_prompt") as span:
        system_prompt = "You are a helpful assistant. Answer based on documents:"
        user_message = f"Documents: {documents}\n\nQuestion: {query}"
        span.end(output={"tokens_used": len(system_prompt.split()) + len(user_message.split())})

    # Span: Call LLM (Langfuse automatically captures this)
    with trace.span(name="llm_call") as span:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=0.7
        )
        answer = response.choices[0].message.content

        # Langfuse auto-captures tokens, cost, latency
        span.end(output={"answer": answer})

    # End trace with final result
    trace.end(output={"answer": answer})

    return answer

# Alternative: Manual instrumentation without Langfuse wrapper
async def call_llm_manual_trace(query: str, documents: list) -> str:
    """LLM call with manual Langfuse instrumentation."""
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # Trace the request
    trace = langfuse.trace(
        name="rag_query",
        input={"query": query, "doc_count": len(documents)}
    )

    with trace.span(name="llm_call") as span:
        start_time = time.time()

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": f"Q: {query}"}
            ]
        )

        answer = response.choices[0].message.content

        # Manually log token usage and cost
        prompt_tokens = response.usage.prompt_tokens
        completion_tokens = response.usage.completion_tokens

        span.end(
            output={"answer": answer},
            metadata={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost_usd": (prompt_tokens * 0.00015 + completion_tokens * 0.0006) / 1000  # Example pricing
            }
        )

    return answer
```

**In `docker-compose.yml`:**
```yaml
services:
  backend:
    environment:
      - LANGFUSE_PUBLIC_KEY=${LANGFUSE_PUBLIC_KEY:-}
      - LANGFUSE_SECRET_KEY=${LANGFUSE_SECRET_KEY:-}
      - LANGFUSE_HOST=${LANGFUSE_HOST:-https://cloud.langfuse.com}
```

### Step 3: Instrument Retrieval Pipeline

```python
async def retrieve_documents(query: str, trace=None) -> list:
    """Retrieve documents from Qdrant with tracing."""

    from qdrant_client import QdrantClient

    client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))

    span_name = "retrieve_documents"
    span = trace.span(span_name) if trace else None

    start_time = time.time()

    try:
        # Embed query
        embedding = await embed_query(query)

        # Search Qdrant
        results = client.search(
            collection_name="documents",
            query_vector=embedding,
            limit=3
        )

        documents = [r.payload["text"] for r in results]
        latency_ms = (time.time() - start_time) * 1000

        if span:
            span.end(
                output={
                    "doc_count": len(documents),
                    "latency_ms": int(latency_ms),
                    "search_score": results[0].score if results else None
                }
            )

        logger.info(
            "retrieval_success",
            doc_count=len(documents),
            latency_ms=int(latency_ms)
        )

        return documents

    except Exception as e:
        if span:
            span.end(error=str(e))
        logger.error("retrieval_failed", error=str(e))
        raise

async def embed_query(query: str) -> list:
    """Embed query using OpenAI."""
    from openai import OpenAI

    client = OpenAI()
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    )
    return response.data[0].embedding
```

### Step 4: Add Custom Metrics Tracking

Create `backend/metrics.py`:

```python
from datetime import datetime, timedelta
from typing import Dict, List
import json
from pathlib import Path

class MetricsCollector:
    """Simple in-memory metrics collector."""

    def __init__(self, persistence_file: str = "metrics.jsonl"):
        self.persistence_file = persistence_file
        self.events = []

    def record_request(
        self,
        user: str,
        query_length: int,
        retrieval_latency_ms: int,
        llm_latency_ms: int,
        total_latency_ms: int,
        prompt_tokens: int,
        completion_tokens: int,
        model: str,
        status: str = "success",
        error: str = None
    ):
        """Record a request with metrics."""
        event = {
            "timestamp": datetime.now().isoformat(),
            "user": user,
            "query_length": query_length,
            "retrieval_latency_ms": retrieval_latency_ms,
            "llm_latency_ms": llm_latency_ms,
            "total_latency_ms": total_latency_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "model": model,
            "status": status,
            "error": error
        }

        self.events.append(event)

        # Persist to file
        with open(self.persistence_file, "a") as f:
            f.write(json.dumps(event) + "\n")

    def get_daily_stats(self) -> Dict:
        """Get stats for today."""
        today = datetime.now().date()
        today_events = [
            e for e in self.events
            if datetime.fromisoformat(e["timestamp"]).date() == today
        ]

        if not today_events:
            return {"requests": 0}

        total_tokens = sum(e["prompt_tokens"] + e["completion_tokens"] for e in today_events)
        # Approximate cost (GPT-4o-mini: $0.15/$0.60 per 1M tokens)
        estimated_cost = (
            sum(e["prompt_tokens"] for e in today_events) * 0.15 / 1000000 +
            sum(e["completion_tokens"] for e in today_events) * 0.60 / 1000000
        )

        return {
            "requests": len(today_events),
            "avg_latency_ms": sum(e["total_latency_ms"] for e in today_events) // len(today_events),
            "total_tokens": total_tokens,
            "estimated_cost_usd": round(estimated_cost, 4),
            "error_rate": sum(1 for e in today_events if e["status"] == "error") / len(today_events),
            "models_used": list(set(e["model"] for e in today_events))
        }

    def get_monthly_stats(self) -> Dict:
        """Get stats for this month."""
        now = datetime.now()
        this_month_events = [
            e for e in self.events
            if datetime.fromisoformat(e["timestamp"]).month == now.month
            and datetime.fromisoformat(e["timestamp"]).year == now.year
        ]

        if not this_month_events:
            return {"requests": 0}

        return {
            "requests": len(this_month_events),
            "avg_latency_ms": sum(e["total_latency_ms"] for e in this_month_events) // len(this_month_events),
            "total_tokens": sum(e["prompt_tokens"] + e["completion_tokens"] for e in this_month_events),
            "estimated_cost_usd": round(
                sum(e["prompt_tokens"] for e in this_month_events) * 0.15 / 1000000 +
                sum(e["completion_tokens"] for e in this_month_events) * 0.60 / 1000000,
                2
            )
        }

# Global metrics instance
metrics = MetricsCollector()
```

### Step 5: Log Token Usage and Cost Per Request

```python
from backend.metrics import metrics

@app.post("/query")
async def query_rag(query: str, current_user: dict):
    """Query with full observability."""
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    try:
        # Retrieval
        retrieval_start = time.time()
        docs = await retrieve_documents(query)
        retrieval_latency = (time.time() - retrieval_start) * 1000

        # LLM call
        llm_start = time.time()
        from openai import OpenAI
        client = OpenAI()

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": f"Docs: {docs}\n\nQ: {query}"}
            ]
        )

        answer = response.choices[0].message.content
        llm_latency = (time.time() - llm_start) * 1000

        # Record metrics
        total_latency = (time.time() - start_time) * 1000
        metrics.record_request(
            user=current_user["name"],
            query_length=len(query),
            retrieval_latency_ms=int(retrieval_latency),
            llm_latency_ms=int(llm_latency),
            total_latency_ms=int(total_latency),
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            model="gpt-4o-mini",
            status="success"
        )

        logger.info(
            "query_complete",
            request_id=request_id,
            latency_ms=int(total_latency),
            tokens=response.usage.total_tokens
        )

        return {"answer": answer, "latency_ms": int(total_latency)}

    except Exception as e:
        total_latency = (time.time() - start_time) * 1000
        metrics.record_request(
            user=current_user["name"],
            query_length=len(query),
            retrieval_latency_ms=0,
            llm_latency_ms=0,
            total_latency_ms=int(total_latency),
            prompt_tokens=0,
            completion_tokens=0,
            model="gpt-4o-mini",
            status="error",
            error=str(e)
        )
        raise
```

### Step 6: Create Metrics Dashboard Endpoint

```python
@app.get("/dashboard/metrics")
async def get_metrics():
    """Return current metrics for dashboard."""
    daily = metrics.get_daily_stats()
    monthly = metrics.get_monthly_stats()

    return {
        "today": daily,
        "this_month": monthly,
        "timestamp": datetime.now().isoformat()
    }

# Example response:
# {
#   "today": {
#     "requests": 42,
#     "avg_latency_ms": 1250,
#     "total_tokens": 125000,
#     "estimated_cost_usd": 0.23,
#     "error_rate": 0.02,
#     "models_used": ["gpt-4o-mini"]
#   },
#   "this_month": {
#     "requests": 1200,
#     "avg_latency_ms": 1320,
#     "total_tokens": 3500000,
#     "estimated_cost_usd": 6.75
#   }
# }
```

### Step 7: Simple Alerting (Check Error Rate)

Create `backend/alerting.py`:

```python
import json
from datetime import datetime
from backend.metrics import metrics

def check_error_rate_alert(threshold: float = 0.05) -> dict:
    """Alert if error rate exceeds threshold."""
    daily = metrics.get_daily_stats()

    error_rate = daily.get("error_rate", 0)
    is_alert = error_rate > threshold

    alert = {
        "alert_name": "high_error_rate",
        "triggered": is_alert,
        "threshold": threshold,
        "current_value": error_rate,
        "message": f"Error rate {error_rate:.1%} exceeds {threshold:.1%}" if is_alert else "OK",
        "timestamp": datetime.now().isoformat()
    }

    if is_alert:
        # In production: send email, Slack, etc.
        print(f"🚨 ALERT: {alert['message']}")
        save_alert(alert)

    return alert

def save_alert(alert: dict):
    """Save alert to file."""
    with open("alerts.jsonl", "a") as f:
        f.write(json.dumps(alert) + "\n")

# Run periodically (e.g., every 5 minutes)
import asyncio

async def alert_loop():
    """Periodically check alerts."""
    while True:
        check_error_rate_alert(threshold=0.05)
        await asyncio.sleep(300)  # 5 minutes
```

### Step 8: View Traces and Build Dashboards

**With Langfuse Cloud:**
- Go to https://cloud.langfuse.com/dashboard
- See all traces visualized
- Filter by user, model, latency
- Drill into individual requests
- See cost per user, per model

**With Local Logs:**
```bash
# View today's metrics
curl http://localhost:8000/dashboard/metrics | jq .

# Parse JSON logs for insights
cat backend/metrics.jsonl | jq 'select(.status == "error")'  # Errors only
cat backend/metrics.jsonl | jq '.total_latency_ms' | sort | tail -5  # Slowest requests
```

**Simple Streamlit Dashboard:**

Create `frontend/dashboard.py`:

```python
import streamlit as st
import requests
import pandas as pd
import json
from pathlib import Path

st.set_page_config(page_title="RAG Metrics Dashboard", layout="wide")

st.title("RAG App Metrics Dashboard")

# Fetch metrics from backend
try:
    response = requests.get("http://localhost:8000/dashboard/metrics")
    metrics = response.json()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Today's Requests", metrics["today"].get("requests", 0))

    with col2:
        st.metric(
            "Avg Latency (ms)",
            metrics["today"].get("avg_latency_ms", 0)
        )

    with col3:
        st.metric(
            "Today's Cost",
            f"${metrics['today'].get('estimated_cost_usd', 0):.2f}"
        )

    with col4:
        error_rate = metrics["today"].get("error_rate", 0)
        st.metric("Error Rate", f"{error_rate:.1%}")

    # Show monthly summary
    st.subheader("Monthly Summary")
    col1, col2 = st.columns(2)

    with col1:
        st.metric("Month Requests", metrics["this_month"].get("requests", 0))

    with col2:
        st.metric(
            "Month Cost",
            f"${metrics['this_month'].get('estimated_cost_usd', 0):.2f}"
        )

except Exception as e:
    st.error(f"Failed to fetch metrics: {e}")
```

Run:
```bash
streamlit run frontend/dashboard.py
```

---

## What You'll Understand After This Week

- **Tracing vs logging** — Traces follow a request; logs capture events
- **Observability stack** — Structured logs + trace data + metrics = full visibility
- **Cost tracking** — Log token usage, calculate cost per request, budget forecasting
- **Performance debugging** — Identify bottlenecks (retrieval vs LLM)
- **Langfuse workflow** — Automatic LLM tracing, cost analysis, user behavior
- **Structured data** — JSON logs are queryable; text logs are not
- **Alerting** — React to anomalies (high error rate, unusual latency)

---

## Common Mistakes

1. **Logging raw prompts and responses in production**
   - ❌ `logger.info(f"Prompt: {system_prompt}\n{user_message}")`
   - ✅ `logger.info("query_processed", prompt_length=len(system_prompt), response_length=len(answer))`

2. **Forgetting to log token usage**
   - ❌ Can't calculate costs, can't optimize model choice
   - ✅ Always log `prompt_tokens` and `completion_tokens` from LLM response

3. **Creating traces but not ending them**
   - ❌ Langfuse shows incomplete/hanging traces
   - ✅ Always call `trace.end()` or use `with` statement

4. **Metrics not persisted across restarts**
   - ❌ In-memory list of events lost when container restarts
   - ✅ Write to file (JSONL) or database for persistence

---

## GitHub Push Instructions

```bash
git add backend/logging_config.py backend/metrics.py backend/alerting.py
git commit -m "Week 19: Monitoring + Observability - tracing, metrics, dashboards"

git push origin main
```

---

**Next week:** Add cost control (caching, model routing, cost tracking).
