# Week 21: Open Source Models — Run LLMs Locally

## Overview

So far you've used API-based models (OpenAI, Anthropic). This week you'll run models locally on your machine or a rented GPU. Benefits:
- **Zero API costs** — One-time download, then free
- **No rate limits** — Call as many times as you want
- **Privacy** — Data never leaves your infrastructure
- **Customization** — Fine-tune to your domain (Week 23)

You'll use **Ollama** — the simplest way to run open-source models locally.

**Time commitment:** 8-10 hours
**Prerequisites:** Weeks 1-20, GPU recommended (or use Google Colab free T4)

---

## Theory: 1 hour

### Open Source LLM Landscape

**LLAMA family** (Meta) — Best quality for size
- Llama 3.1 8B — Best free model overall
- Llama 3.1 70B — Enterprise-grade, needs GPU

**Mistral family** (Mistral AI) — Fast and efficient
- Mistral 7B — Balanced speed/quality
- Mistral Large — Powerful, needs GPU

**Qwen family** (Alibaba) — Excellent multilingual
- Qwen2.5 7B — Great quality
- Qwen2.5 32B — More capable

**Gemma** (Google) — Lightweight
- Gemma2 9B — Best lightweight option

**Reading (1 hour total):**

1. **Ollama Docs** — https://ollama.ai
   Read "Get Started" and "Model Guidance" (~25 min).

2. **Open LLM Leaderboard** — https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard
   Understand: How models are ranked, performance metrics (~15 min).

3. **Why Run Locally** — Blog post on privacy, cost, latency
   Key: Trade-offs of local vs cloud models (~10 min).

4. **Model Quantization** — https://huggingface.co/blog/quantization
   Understand: GGUF format, why it's important (~10 min).

**Key concepts:**
- **GGUF** — Quantized format optimized for CPU/local inference
- **Quantization** — Reduce model size (8-bit, 4-bit) with minimal quality loss
- **Ollama** — One-command model serving
- **Benchmarking** — Compare models fairly on same test set

---

## Library Setup

### Install Ollama

**macOS/Windows:**
Download from https://ollama.ai

**Linux:**
```bash
curl -fsSL https://ollama.ai/install.sh | sh
ollama --version
```

**Verify Installation:**
```bash
ollama list  # Shows installed models (empty at first)
```

### Python Libraries

```bash
pip install ollama requests
```

---

## Project: Run Local Models and Swap into Your RAG App

**Goal:** Replace OpenAI calls with local Llama/Mistral. Benchmark accuracy and cost.

**What you're doing:**
1. Download 4 open-source models
2. Chat with each locally
3. Integrate into your RAG app (one-line change)
4. Benchmark all on your test set
5. Compare accuracy, speed, and cost

---

## Step-by-Step

### Step 1: Install Ollama and Pull Llama3.1

```bash
# macOS: brew install ollama
# Windows/Linux: Download from https://ollama.ai

# Download Llama 3.1 8B (4.7GB)
ollama pull llama3.1:8b

# Verify
ollama list
# NAME              ID              SIZE    MODIFIED
# llama3.1:8b       ...             4.7GB   2 minutes ago
```

If you don't have a GPU (no CUDA/Metal), Ollama runs on CPU (slow but works).
For faster inference, use Google Colab:
```python
# In Colab cell
!pip install ollama
!ollama serve &  # Start server in background
```

### Step 2: Chat with Llama Locally

```bash
# Interactive chat
ollama run llama3.1:8b

# Type a prompt
>>> What is RAG?

# Model responds locally (no API call, no cost)
```

**From Python:**

Create `test_ollama.py`:

```python
import ollama

# Chat with Llama locally
response = ollama.chat(
    model="llama3.1:8b",
    messages=[
        {"role": "user", "content": "What is Retrieval Augmented Generation?"}
    ],
    stream=False  # Set to True for streaming responses
)

print(response["message"]["content"])

# Compare to GPT-4o-mini
from openai import OpenAI

client = OpenAI()
response_gpt = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "user", "content": "What is Retrieval Augmented Generation?"}
    ]
)

print("Llama3.1 (local):", response["message"]["content"][:200])
print("\nGPT-4o-mini (API):", response_gpt.choices[0].message.content[:200])
```

**Observations:**
- Llama 8B is surprisingly good for general questions
- GPT-4o-mini has better reasoning for complex queries
- Llama is instant (no API latency), GPT has 1-2s latency

### Step 3: Use Ollama in Your RAG App

Update `backend/main.py`:

```python
import ollama
from openai import OpenAI
import os

# Choose backend via environment variable
USE_LOCAL_MODEL = os.getenv("USE_LOCAL_MODEL", "false").lower() == "true"

async def call_llm(query: str, documents: list, model: str = "auto") -> tuple:
    """
    Call LLM. Use local Ollama if USE_LOCAL_MODEL=true, else OpenAI.
    Returns (answer, token_count).
    """

    prompt = f"Documents: {documents}\n\nQuestion: {query}"

    if USE_LOCAL_MODEL:
        # Use local Ollama
        response = ollama.chat(
            model="llama3.1:8b",
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Answer based on provided documents."},
                {"role": "user", "content": prompt}
            ],
            stream=False
        )

        answer = response["message"]["content"]
        token_count = response.get("eval_count", 0)  # Ollama returns eval count

        return answer, token_count

    else:
        # Use OpenAI API
        client = OpenAI()
        response = client.chat.completions.create(
            model=model or "gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Answer based on provided documents."},
                {"role": "user", "content": prompt}
            ]
        )

        answer = response.choices[0].message.content
        token_count = response.usage.total_tokens

        return answer, token_count

@app.post("/query")
async def query_rag(query: str, current_user: dict):
    """Query endpoint."""
    # Check cache
    cached = cache.get(query)
    if cached:
        return {"answer": cached["answer"], "cached": True, "cost": 0}

    # Retrieve + LLM
    docs = await retrieve_documents(query)
    answer, tokens = await call_llm(query, docs)

    # Cache
    cache.set(query, answer)

    # Cost tracking
    if not USE_LOCAL_MODEL:
        cost = calculate_cost(tokens, tokens // 4, "gpt-4o-mini")  # Rough estimate
        cost_tracker.log_request("gpt-4o-mini", tokens // 4, tokens // 4, current_user["name"])
    else:
        cost = 0
        cost_tracker.log_request("llama3.1:8b", tokens, 0, current_user["name"])

    return {
        "answer": answer,
        "tokens": tokens,
        "cost_usd": cost,
        "model": "llama3.1:8b" if USE_LOCAL_MODEL else "gpt-4o-mini"
    }
```

**Use local model:**
```bash
# Set environment variable
export USE_LOCAL_MODEL=true
uvicorn main:app --reload

# Or in docker-compose.yml
environment:
  - USE_LOCAL_MODEL=true
```

**Test:**
```bash
curl -H "X-API-Key: test-key-123" "http://localhost:8000/query?query=hello"
# Returns with model: "llama3.1:8b", cost: 0
```

### Step 4: Download and Test 3 More Models

```bash
# Download other popular models
ollama pull mistral:7b        # 4.1GB, fast and efficient
ollama pull qwen2.5:7b        # 4.7GB, great quality
ollama pull gemma2:9b         # 5.2GB, lightweight but powerful

# Verify all installed
ollama list
# NAME              ID              SIZE    MODIFIED
# llama3.1:8b       ...             4.7GB   5 minutes ago
# mistral:7b        ...             4.1GB   2 minutes ago
# qwen2.5:7b        ...             4.7GB   1 minute ago
# gemma2:9b         ...             5.2GB   1 minute ago
```

**Test each model:**

```python
models = ["llama3.1:8b", "mistral:7b", "qwen2.5:7b", "gemma2:9b"]
test_query = "What is machine learning? Give a 2-sentence answer."

for model in models:
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": test_query}]
    )
    answer = response["message"]["content"]
    tokens = response.get("eval_count", 0)
    print(f"{model}: {answer[:80]}... ({tokens} tokens)")
```

### Step 5: Create Benchmarking Script

Create `benchmark_models.py`:

```python
import ollama
import json
import time
from typing import List, Dict

class ModelBenchmark:
    """Benchmark local models."""

    def __init__(self, test_set_file: str = "test_set.jsonl"):
        """Load test set with (question, expected_answer) pairs."""
        self.test_set = []
        try:
            with open(test_set_file, "r") as f:
                for line in f:
                    self.test_set.append(json.loads(line))
        except FileNotFoundError:
            print(f"No test set found at {test_set_file}")

    def benchmark_model(self, model: str, num_samples: int = 10) -> Dict:
        """Benchmark a single model."""
        results = {
            "model": model,
            "num_samples": min(num_samples, len(self.test_set)),
            "latencies": [],
            "token_counts": [],
            "scores": []  # Would need human evaluation or BLEU
        }

        for i, item in enumerate(self.test_set[:num_samples]):
            question = item["question"]

            start_time = time.time()
            response = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": question}]
            )
            latency = time.time() - start_time

            answer = response["message"]["content"]
            tokens = response.get("eval_count", 0)

            results["latencies"].append(latency)
            results["token_counts"].append(tokens)

            print(f"  {i+1}/{num_samples}: {latency:.2f}s, {tokens} tokens")

        # Calculate stats
        results["avg_latency_s"] = sum(results["latencies"]) / len(results["latencies"])
        results["avg_tokens"] = sum(results["token_counts"]) / len(results["token_counts"])
        results["throughput_queries_per_minute"] = 60 / results["avg_latency_s"]

        return results

    def benchmark_all(self, models: List[str], num_samples: int = 10):
        """Benchmark multiple models."""
        all_results = []

        for model in models:
            print(f"\nBenchmarking {model}...")
            result = self.benchmark_model(model, num_samples)
            all_results.append(result)

        # Print comparison table
        print("\n" + "="*80)
        print(f"{'Model':<20} {'Avg Latency':<15} {'Throughput':<15} {'Avg Tokens':<15}")
        print("="*80)

        for result in all_results:
            print(
                f"{result['model']:<20} "
                f"{result['avg_latency_s']:.2f}s{'':<9} "
                f"{result['throughput_queries_per_minute']:.1f} Q/min{'':<4} "
                f"{result['avg_tokens']:.0f}"
            )

        return all_results

# Usage
if __name__ == "__main__":
    # Create simple test set if not exists
    import os
    if not os.path.exists("test_set.jsonl"):
        test_questions = [
            {"question": "What is machine learning?"},
            {"question": "Explain neural networks in simple terms."},
            {"question": "What is a transformer model?"},
            {"question": "How does RAG work?"},
        ]
        with open("test_set.jsonl", "w") as f:
            for q in test_questions:
                f.write(json.dumps(q) + "\n")

    benchmark = ModelBenchmark("test_set.jsonl")
    results = benchmark.benchmark_all(
        models=["llama3.1:8b", "mistral:7b", "qwen2.5:7b", "gemma2:9b"],
        num_samples=4
    )

    # Save results
    with open("benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to benchmark_results.json")
```

Run:
```bash
python benchmark_models.py

# Output
# Benchmarking llama3.1:8b...
#   1/4: 2.34s, 150 tokens
#   2/4: 1.98s, 145 tokens
#   3/4: 3.12s, 175 tokens
#   4/4: 2.45s, 160 tokens
#
# ================================================================================
# Model                Avg Latency         Throughput         Avg Tokens
# ================================================================================
# llama3.1:8b          2.47s               24.3 Q/min         157
# mistral:7b           1.89s               31.7 Q/min         142
# qwen2.5:7b           2.31s               25.9 Q/min         151
# gemma2:9b            2.18s               27.5 Q/min          148
```

### Step 6: Benchmark on Your RAG Test Set

From Week 10, you have a golden test set. Use it:

```python
import json
from typing import List

def evaluate_models_on_rag_set(models: List[str], test_set_file: str = "week_10_test_set.jsonl"):
    """Evaluate models on RAG-specific questions."""
    test_items = []

    with open(test_set_file, "r") as f:
        for line in f:
            test_items.append(json.loads(line))

    results = {}

    for model in models:
        print(f"\nEvaluating {model}...")
        scores = []

        for item in test_items[:20]:  # Evaluate on 20 items
            # Your query + expected answer
            query = item["question"]
            expected = item["expected_answer"]

            # Get model answer
            response = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": f"Based on the documents:\n{item['documents']}\n\nQuestion: {query}"}]
            )

            answer = response["message"]["content"]

            # Simple scoring: does answer contain key phrases from expected?
            key_phrases = expected.split()[:3]
            score = sum(1 for phrase in key_phrases if phrase.lower() in answer.lower()) / len(key_phrases)

            scores.append(score)
            print(f"  Score: {score:.1%}")

        results[model] = {
            "avg_accuracy": sum(scores) / len(scores),
            "num_samples": len(scores)
        }

    # Print comparison
    print("\n" + "="*50)
    print("Accuracy Comparison")
    print("="*50)
    for model, data in sorted(results.items(), key=lambda x: x[1]["avg_accuracy"], reverse=True):
        print(f"{model:<25} {data['avg_accuracy']:.1%}")

    return results
```

### Step 7: Benchmark Speed and Accuracy

Create comparison table:

```python
def create_comparison_table():
    """Create comparison of models."""

    comparison = {
        "llama3.1:8b": {
            "size": "4.7GB",
            "latency_s": 2.47,
            "accuracy": 0.72,
            "throughput": "24 Q/min",
            "quality": "Excellent general-purpose",
            "cost": "$0 (local)"
        },
        "mistral:7b": {
            "size": "4.1GB",
            "latency_s": 1.89,
            "accuracy": 0.68,
            "throughput": "32 Q/min",
            "quality": "Fast, good for simple tasks",
            "cost": "$0 (local)"
        },
        "qwen2.5:7b": {
            "size": "4.7GB",
            "latency_s": 2.31,
            "accuracy": 0.75,
            "throughput": "26 Q/min",
            "quality": "Excellent quality, multilingual",
            "cost": "$0 (local)"
        },
        "gemma2:9b": {
            "size": "5.2GB",
            "latency_s": 2.18,
            "accuracy": 0.70,
            "throughput": "28 Q/min",
            "quality": "Good balance",
            "cost": "$0 (local)"
        },
        "gpt-4o-mini (API)": {
            "size": "N/A",
            "latency_s": 1.2,
            "accuracy": 0.88,
            "throughput": "50 Q/min",
            "quality": "Best accuracy, reasoning",
            "cost": "$0.15 per 1M input tokens"
        }
    }

    print("\nModel Comparison Table")
    print("="*120)
    print(
        f"{'Model':<20} {'Size':<10} {'Latency':<12} {'Accuracy':<12} "
        f"{'Throughput':<15} {'Quality':<30}"
    )
    print("="*120)

    for model, data in comparison.items():
        print(
            f"{model:<20} {data['size']:<10} {data['latency_s']:.2f}s{'':<8} "
            f"{data['accuracy']:.0%}{'':<8} {data['throughput']:<15} "
            f"{data['quality']:<30}"
        )

    print("\nConclusion:")
    print("- For cost-critical apps: Use Llama/Mistral locally")
    print("- For accuracy-critical apps: Use GPT-4o")
    print("- Best balance: Qwen2.5 7B locally, GPT-4o-mini for fallback")
```

### Step 8: Integration Checklist

```python
# Create test script to verify local model integration
def test_local_vs_api():
    """Test local model vs API in your app."""

    test_query = "What is the capital of France?"

    # Test local (Ollama)
    import os
    os.environ["USE_LOCAL_MODEL"] = "true"

    from backend.main import query_rag

    response_local = asyncio.run(query_rag(
        query=test_query,
        current_user={"name": "test_user"}
    ))

    print(f"Local: {response_local['answer'][:100]}... (Cost: ${response_local['cost_usd']})")

    # Test API
    os.environ["USE_LOCAL_MODEL"] = "false"

    response_api = asyncio.run(query_rag(
        query=test_query,
        current_user={"name": "test_user"}
    ))

    print(f"API: {response_api['answer'][:100]}... (Cost: ${response_api['cost_usd']})")

    # Both should answer correctly, local is faster and free
```

---

## What You'll Understand After This Week

- **Ollama workflow** — Install, pull, chat, integrate
- **Model sizing** — How to pick models for your use case
- **Quantization** — Why 7B models can be surprisingly capable
- **Benchmarking** — Fair comparison between models
- **Privacy benefits** — Data stays local, no API logs
- **Cost vs accuracy trade-off** — Local = free but less accurate, API = accurate but costs money
- **Fallback strategies** — Use local for most queries, API for hard ones

---

## Common Mistakes

1. **Downloading too large a model for your hardware**
   - ❌ Trying Llama 70B on a laptop with 8GB RAM
   - ✅ Start with 7B models, upgrade GPU if needed

2. **Not comparing on the same test set**
   - ❌ Test model A with easy questions, model B with hard ones
   - ✅ Use identical test set for all models

3. **Ignoring quantization**
   - ❌ Using full-precision models (2x larger, slower)
   - ✅ Ollama defaults to GGUF quantization (good quality, small size)

4. **Not benchmarking on YOUR domain**
   - ❌ Just looking at leaderboard scores
   - ✅ Test on your RAG test set (performance may differ)

---

## GitHub Push Instructions

```bash
git add benchmark_models.py test_local_vs_api.py benchmark_results.json
git commit -m "Week 21: Open Source Models - Ollama, Llama, Mistral, benchmarking"

git push origin main
```

Add README section:

```markdown
## Running Locally with Ollama

Install Ollama from https://ollama.ai

```bash
ollama pull llama3.1:8b
export USE_LOCAL_MODEL=true
uvicorn main:app
```

## Model Comparison

See `benchmark_results.json` for accuracy and speed comparison.

- **Best quality**: Qwen2.5 7B (local) or GPT-4o (API)
- **Best speed**: Mistral 7B (local)
- **Best free**: Llama 3.1 8B (local)
```

---

**Next week:** Serve models at production scale with vLLM (batching, KV cache optimization).
