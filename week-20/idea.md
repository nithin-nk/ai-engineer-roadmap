# Week 20: Cost Control + Caching — Make It Affordable

## Overview

Every LLM API call costs money. A busy RAG app calling GPT-4 for 1000 queries/day can cost $50-200/day. This week you'll:
- Cache identical queries (second user asking same question costs $0)
- Track costs in real-time (know exactly how much you're spending)
- Route queries to cheaper models when possible (easy questions → Llama, hard questions → GPT-4)
- Optimize token usage (shorter prompts, fewer documents)

**Time commitment:** 8-10 hours
**Prerequisites:** Weeks 17-19

---

## Theory: 1 hour

### Caching Strategies

**Exact match cache** — Same input → return cached output instantly
- Best for: FAQ-heavy apps, repeated queries
- Typical hit rate: 20-40% for user-facing apps

**Semantic cache** — Similar questions → return cached answer
- "What is RAG?" and "Define RAG?" hit the same cached answer
- More complex, but higher hit rate (60-80%)

**Token cache** — Reuse KV cache for same documents (vLLM feature)
- Requires vLLM (week 22)

**Reading (1 hour total):**

1. **Redis Quickstart** — https://redis.io/docs/latest/develop/get-started/
   Focus on: SET/GET, expiration (TTL) (~20 min).

2. **LiteLLM Docs** — https://github.com/BerriAI/litellm
   Understand: Unified interface for OpenAI/Anthropic/local models (~15 min).

3. **GPTCache** — https://github.com/zilliztech/GPTCache
   Semantic caching for LLMs (~10 min).

4. **Pricing Understanding** — https://openai.com/api/pricing and https://www.anthropic.com/pricing
   Know exact token costs for each model (~15 min).

**Key concepts:**
- **TTL (Time-to-Live)** — Cache expires after N seconds/hours
- **Hit rate** — Percentage of queries answered from cache
- **Model routing** — Choose model based on query complexity
- **Cost per 1M tokens** — Standard unit for LLM pricing

---

## Library Setup

```bash
# Install caching and cost tracking libraries
pip install redis \
            litellm \
            python-dotenv

# Start Redis (in docker-compose or locally)
# docker run -d -p 6379:6379 redis:latest
```

---

## Project: Add Caching and Cost Tracking to Your RAG App

**Goal:** Cut costs by 40-60% through caching and smart model routing.

**What you're adding:**
- Redis cache (exact-match)
- Real-time cost tracking per model
- Model routing (Llama for easy, GPT-4 for hard)
- Cost dashboard

---

## Step-by-Step

### Step 1: Add Redis to docker-compose.yml

Update your `docker-compose.yml`:

```yaml
services:
  redis:
    image: redis:7-alpine
    container_name: rag-cache
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data
    command: redis-server --appendonly yes
    networks:
      - ai-network
    restart: unless-stopped

  backend:
    # ... your existing config
    depends_on:
      - redis
      - qdrant
    environment:
      - REDIS_URL=redis://redis:6379
      - OPENAI_API_KEY=${OPENAI_API_KEY}

volumes:
  redis_data:

networks:
  ai-network:
    driver: bridge
```

Test connection:
```bash
docker compose up redis -d
redis-cli -h localhost ping
# PONG
```

### Step 2: Implement Exact-Match Cache

Create `backend/cache.py`:

```python
import redis
import json
import hashlib
import os
from typing import Optional
from datetime import datetime, timedelta

class RAGCache:
    """Simple Redis cache for RAG queries."""

    def __init__(self, redis_url: str = "redis://localhost:6379"):
        self.redis_url = redis_url
        try:
            self.client = redis.from_url(redis_url, decode_responses=True)
            self.client.ping()  # Test connection
            print("✓ Connected to Redis")
        except Exception as e:
            print(f"⚠ Redis unavailable: {e}. Caching disabled.")
            self.client = None

    def _get_cache_key(self, query: str, collection: str = "default") -> str:
        """Generate cache key from query hash."""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        return f"rag:{collection}:{query_hash}"

    def get(self, query: str, collection: str = "default") -> Optional[dict]:
        """Retrieve cached answer if exists."""
        if not self.client:
            return None

        key = self._get_cache_key(query, collection)

        try:
            cached = self.client.get(key)
            if cached:
                data = json.loads(cached)
                return {
                    "answer": data["answer"],
                    "cached": True,
                    "cached_at": data["cached_at"]
                }
        except Exception as e:
            print(f"Cache get error: {e}")

        return None

    def set(
        self,
        query: str,
        answer: str,
        ttl_hours: int = 24,
        collection: str = "default",
        metadata: dict = None
    ):
        """Cache answer with TTL (time-to-live)."""
        if not self.client:
            return

        key = self._get_cache_key(query, collection)
        ttl_seconds = ttl_hours * 3600

        data = {
            "answer": answer,
            "cached_at": datetime.now().isoformat(),
            "query": query[:100],  # Store shortened query
            "metadata": metadata or {}
        }

        try:
            self.client.setex(
                key,
                ttl_seconds,
                json.dumps(data)
            )
            print(f"✓ Cached: {query[:50]}... (TTL: {ttl_hours}h)")
        except Exception as e:
            print(f"Cache set error: {e}")

    def clear(self, pattern: str = "rag:*"):
        """Clear cache by pattern."""
        if not self.client:
            return

        try:
            keys = self.client.keys(pattern)
            if keys:
                self.client.delete(*keys)
                print(f"✓ Cleared {len(keys)} cache entries")
        except Exception as e:
            print(f"Cache clear error: {e}")

    def stats(self) -> dict:
        """Get cache statistics."""
        if not self.client:
            return {"status": "disabled"}

        try:
            info = self.client.info()
            keys = self.client.keys("rag:*")
            return {
                "status": "enabled",
                "memory_bytes": info.get("used_memory", 0),
                "cached_queries": len(keys),
                "redis_version": info.get("redis_version", "unknown")
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

# Global cache instance
cache = RAGCache(os.getenv("REDIS_URL", "redis://localhost:6379"))
```

### Step 3: Integrate Cache into Query Endpoint

Update `backend/main.py`:

```python
from backend.cache import cache
import time

@app.post("/query")
@limiter.limit("10/minute")
async def query_rag(
    query: str,
    request: Request,
    current_user: dict = Depends(verify_api_key)
):
    """Query with caching."""
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    # Step 1: Check cache
    cached_result = cache.get(query)
    if cached_result:
        logger.info(
            "cache_hit",
            request_id=request_id,
            user=current_user["name"],
            latency_ms=int((time.time() - start_time) * 1000),
            source="cache"
        )
        return {
            "query": query,
            "answer": cached_result["answer"],
            "cached": True,
            "latency_ms": int((time.time() - start_time) * 1000),
            "cost_usd": 0.0  # Cache hit = no cost
        }

    # Step 2: Cache miss, run full pipeline
    logger.info(
        "cache_miss",
        request_id=request_id,
        user=current_user["name"]
    )

    # Retrieve documents
    retrieval_start = time.time()
    documents = await retrieve_documents(query)
    retrieval_latency = (time.time() - retrieval_start) * 1000

    # Call LLM
    llm_start = time.time()
    from openai import OpenAI
    client = OpenAI()

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are helpful. Answer based on documents."},
            {"role": "user", "content": f"Documents: {documents}\n\nQ: {query}"}
        ]
    )

    answer = response.choices[0].message.content
    llm_latency = (time.time() - llm_start) * 1000

    # Step 3: Cache the result
    cache.set(query, answer, ttl_hours=24, metadata={
        "user": current_user["name"],
        "model": "gpt-4o-mini"
    })

    # Calculate cost
    cost_usd = calculate_cost(
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
        "gpt-4o-mini"
    )

    total_latency = (time.time() - start_time) * 1000

    logger.info(
        "query_complete",
        request_id=request_id,
        source="llm",
        latency_ms=int(total_latency),
        cost_usd=cost_usd,
        tokens=response.usage.total_tokens
    )

    return {
        "query": query,
        "answer": answer,
        "cached": False,
        "latency_ms": int(total_latency),
        "cost_usd": round(cost_usd, 6),
        "tokens_used": response.usage.total_tokens
    }

@app.get("/cache/stats")
async def cache_stats():
    """View cache statistics."""
    return cache.stats()

@app.post("/cache/clear")
async def clear_cache(pattern: str = "rag:*"):
    """Clear cache (admin endpoint, add auth in production)."""
    cache.clear(pattern)
    return {"status": "cleared"}
```

### Step 4: Build Cost Tracker

Create `backend/cost_tracker.py`:

```python
import json
from datetime import datetime
from pathlib import Path

# Model pricing (per 1M tokens, as of Jan 2024)
MODEL_PRICING = {
    "gpt-4o-mini": {
        "input": 0.15,      # $0.15 per 1M input tokens
        "output": 0.60      # $0.60 per 1M output tokens
    },
    "gpt-4o": {
        "input": 5.0,
        "output": 15.0
    },
    "gpt-3.5-turbo": {
        "input": 0.50,
        "output": 1.50
    },
    "claude-3-haiku": {
        "input": 0.80,
        "output": 4.0
    },
    "claude-3-sonnet": {
        "input": 3.0,
        "output": 15.0
    },
    "llama2-7b": {
        "input": 0.08,
        "output": 0.08
    }
}

def calculate_cost(
    prompt_tokens: int,
    completion_tokens: int,
    model: str
) -> float:
    """Calculate cost for a single API call."""
    pricing = MODEL_PRICING.get(model, MODEL_PRICING["gpt-4o-mini"])

    input_cost = (prompt_tokens / 1_000_000) * pricing["input"]
    output_cost = (completion_tokens / 1_000_000) * pricing["output"]

    return input_cost + output_cost

class CostTracker:
    """Track spending across models and time periods."""

    def __init__(self, log_file: str = "cost_log.jsonl"):
        self.log_file = log_file

    def log_request(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        user: str = "unknown",
        cached: bool = False
    ):
        """Log a request with cost calculation."""
        if cached:
            cost = 0.0
        else:
            cost = calculate_cost(prompt_tokens, completion_tokens, model)

        entry = {
            "timestamp": datetime.now().isoformat(),
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "cost_usd": cost,
            "user": user,
            "cached": cached
        }

        # Append to log file
        with open(self.log_file, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def get_costs(self, hours: int = 24) -> dict:
        """Get costs for last N hours."""
        from datetime import timedelta

        cutoff = datetime.now() - timedelta(hours=hours)
        entries = []

        try:
            with open(self.log_file, "r") as f:
                for line in f:
                    entry = json.loads(line)
                    ts = datetime.fromisoformat(entry["timestamp"])
                    if ts > cutoff:
                        entries.append(entry)
        except FileNotFoundError:
            return {"error": "No cost data yet"}

        if not entries:
            return {"period_hours": hours, "total_cost": 0, "requests": 0}

        # Group by model
        by_model = {}
        for entry in entries:
            model = entry["model"]
            if model not in by_model:
                by_model[model] = {"requests": 0, "cost": 0, "tokens": 0}

            by_model[model]["requests"] += 1
            by_model[model]["cost"] += entry["cost_usd"]
            by_model[model]["tokens"] += entry["total_tokens"]

        # Group by user
        by_user = {}
        for entry in entries:
            user = entry["user"]
            if user not in by_user:
                by_user[user] = {"requests": 0, "cost": 0}

            by_user[user]["requests"] += 1
            by_user[user]["cost"] += entry["cost_usd"]

        return {
            "period_hours": hours,
            "total_cost": sum(e["cost_usd"] for e in entries),
            "total_requests": len(entries),
            "total_tokens": sum(e["total_tokens"] for e in entries),
            "by_model": by_model,
            "by_user": by_user,
            "cache_hit_rate": sum(1 for e in entries if e["cached"]) / len(entries) if entries else 0
        }

    def get_daily_forecast(self) -> dict:
        """Forecast daily cost based on hourly rate."""
        hourly = self.get_costs(hours=1)

        if hourly.get("error") or hourly["total_cost"] == 0:
            return {"status": "insufficient_data"}

        hourly_cost = hourly["total_cost"]
        hourly_requests = hourly["total_requests"]

        return {
            "hourly_cost": round(hourly_cost, 4),
            "hourly_requests": hourly_requests,
            "daily_forecast_usd": round(hourly_cost * 24, 2),
            "weekly_forecast_usd": round(hourly_cost * 24 * 7, 2),
            "monthly_forecast_usd": round(hourly_cost * 24 * 30, 2)
        }

# Global tracker
cost_tracker = CostTracker()
```

### Step 5: Add /costs Endpoint

```python
from backend.cost_tracker import cost_tracker

@app.get("/costs/last24h")
async def costs_last_24h():
    """Costs in the last 24 hours."""
    return cost_tracker.get_costs(hours=24)

@app.get("/costs/last7d")
async def costs_last_7d():
    """Costs in the last 7 days."""
    return cost_tracker.get_costs(hours=24 * 7)

@app.get("/costs/forecast")
async def cost_forecast():
    """Cost forecast based on current usage."""
    return cost_tracker.get_daily_forecast()

# Test
# curl http://localhost:8000/costs/last24h | jq
# {
#   "period_hours": 24,
#   "total_cost": 2.45,
#   "total_requests": 145,
#   "total_tokens": 450000,
#   "by_model": {
#     "gpt-4o-mini": {"requests": 100, "cost": 2.0, "tokens": 400000},
#     "gpt-3.5-turbo": {"requests": 45, "cost": 0.45, "tokens": 50000}
#   },
#   "cache_hit_rate": 0.35
# }
```

### Step 6: Implement Model Routing with LiteLLM

```python
from litellm import completion

def route_model(query: str, document_count: int) -> str:
    """Choose model based on query complexity."""

    # Simple heuristic: query length + doc count
    complexity = len(query) + (document_count * 50)

    if complexity < 500:
        # Easy question, cheap model
        return "gpt-3.5-turbo"
    elif complexity < 1500:
        # Medium question
        return "gpt-4o-mini"
    else:
        # Hard question, best model
        return "gpt-4o"

async def query_rag_with_routing(
    query: str,
    current_user: dict,
    request: Request
):
    """Query with automatic model selection."""

    # Check cache
    cached = cache.get(query)
    if cached:
        return {"answer": cached["answer"], "cached": True, "cost": 0}

    # Retrieve documents
    documents = await retrieve_documents(query)

    # Choose model
    model = route_model(query, len(documents))

    logger.info(
        "model_selected",
        model=model,
        query_length=len(query),
        doc_count=len(documents)
    )

    # Call LLM (using litellm for unified interface)
    response = completion(
        model=model,
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": f"Docs: {documents}\n\nQ: {query}"}
        ]
    )

    answer = response.choices[0].message.content

    # Calculate cost
    cost = cost_tracker.calculate_cost(
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
        model
    )

    # Cache result
    cache.set(query, answer)

    # Log cost
    cost_tracker.log_request(
        model=model,
        prompt_tokens=response.usage.prompt_tokens,
        completion_tokens=response.usage.completion_tokens,
        user=current_user["name"]
    )

    return {
        "answer": answer,
        "model": model,
        "cost_usd": round(cost, 6),
        "cached": False
    }
```

### Step 7: Cost Optimization Strategies

Create `backend/optimization.py`:

```python
def suggest_optimizations(cost_data: dict) -> list:
    """Suggest cost-saving improvements."""
    suggestions = []

    cache_hit_rate = cost_data.get("cache_hit_rate", 0)
    if cache_hit_rate < 0.20:
        suggestions.append({
            "issue": "Low cache hit rate",
            "current": f"{cache_hit_rate:.1%}",
            "target": "30-40%",
            "action": "Increase TTL, pre-warm cache with common questions"
        })

    # Check model distribution
    by_model = cost_data.get("by_model", {})
    expensive_count = sum(
        data["requests"] for model, data in by_model.items()
        if "gpt-4" in model
    )
    total_count = sum(data["requests"] for data in by_model.values())

    if total_count > 0 and expensive_count / total_count > 0.5:
        suggestions.append({
            "issue": "High expensive model usage",
            "current": f"{expensive_count / total_count:.1%} using GPT-4",
            "target": "< 20%",
            "action": "Implement model routing for easy queries"
        })

    # Check token usage
    total_cost = cost_data.get("total_cost", 0)
    total_tokens = cost_data.get("total_tokens", 0)
    cost_per_1k_tokens = (total_cost / total_tokens * 1000) if total_tokens > 0 else 0

    if cost_per_1k_tokens > 0.01:
        suggestions.append({
            "issue": "High cost per token",
            "current": f"${cost_per_1k_tokens:.4f} per 1K tokens",
            "target": "< $0.005",
            "action": "Use cheaper model, shorter prompts, fewer document chunks"
        })

    return suggestions if suggestions else [{"status": "optimal"}]

@app.get("/costs/suggestions")
async def cost_suggestions():
    """Get optimization suggestions."""
    cost_data = cost_tracker.get_costs(hours=24 * 7)  # Weekly data
    suggestions = suggest_optimizations(cost_data)
    return {
        "period": "last 7 days",
        "cost_data": cost_data,
        "suggestions": suggestions
    }
```

### Step 8: Measure Savings

Create `test_cost_savings.py`:

```python
import asyncio
import requests
import time

BASE_URL = "http://localhost:8000"
API_KEY = "test-key-123"
headers = {"X-API-Key": API_KEY}

test_queries = [
    "What is RAG?",
    "How does vector search work?",
    "What is semantic similarity?",
    "Explain embeddings",
    "What is RAG?",  # Repeat (should hit cache)
    "How does vector search work?",  # Repeat
] * 5  # Run 5 times

async def test_with_cache():
    """Run queries with caching."""
    start_time = time.time()
    total_cost = 0
    cache_hits = 0

    for i, query in enumerate(test_queries):
        resp = requests.post(
            f"{BASE_URL}/query",
            params={"query": query},
            headers=headers
        ).json()

        cost = resp.get("cost_usd", 0)
        cached = resp.get("cached", False)

        total_cost += cost
        if cached:
            cache_hits += 1

        print(f"Query {i+1}: {'CACHE HIT' if cached else 'API CALL'} cost=${cost:.4f}")

    total_time = time.time() - start_time

    return {
        "total_cost": total_cost,
        "total_time": total_time,
        "cache_hit_rate": cache_hits / len(test_queries),
        "requests": len(test_queries)
    }

if __name__ == "__main__":
    result = asyncio.run(test_with_cache())
    print(f"\nResults:")
    print(f"Total cost: ${result['total_cost']:.2f}")
    print(f"Total time: {result['total_time']:.1f}s")
    print(f"Cache hit rate: {result['cache_hit_rate']:.1%}")
    print(f"Cost per request: ${result['total_cost'] / result['requests']:.4f}")

    # Expected: 60% hit rate, 60% cost reduction
```

---

## What You'll Understand After This Week

- **Cache strategies** — Exact match, TTL, semantic cache
- **Cost tracking** — Log every API call, calculate real costs
- **Model routing** — Choose cheap vs expensive models based on difficulty
- **Pricing structures** — Token pricing, cost per model, bulk discounts
- **Cache hit rate** — Key metric for cost efficiency
- **Cost forecasting** — Predict monthly spend from hourly/daily patterns
- **Optimization** — Every 10% cache hit improvement = 10% cost reduction

---

## Common Mistakes

1. **Not caching failed requests**
   - ❌ Cache both successes and errors (errors might be transient)
   - ✅ Only cache successful responses

2. **TTL too short, cache not effective**
   - ❌ 5-minute TTL for questions people ask repeatedly
   - ✅ 24-hour TTL for most queries, longer for FAQ

3. **Model routing logic too simple**
   - ❌ Always use cheapest model, quality suffers
   - ✅ Balance cost and quality based on query complexity

4. **Forgetting to log cached requests to cost tracker**
   - ❌ Cache hits don't get logged as zero-cost
   - ✅ Log with `cached=True` and `cost=0` so metrics are accurate

---

## GitHub Push Instructions

```bash
git add backend/cache.py backend/cost_tracker.py backend/optimization.py test_cost_savings.py
git commit -m "Week 20: Cost Control + Caching - Redis cache, cost tracking, model routing"

git push origin main
```

---

**Next week:** Run open-source models locally (Ollama, Llama, Mistral).
