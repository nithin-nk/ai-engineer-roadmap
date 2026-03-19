# Week 22: Model Serving with vLLM — Production Speed

## Overview

Ollama is great for development, but for production at scale you need **vLLM**: a serving engine that batches requests, optimizes memory (KV cache), and serves models 5-10x faster than Ollama.

**Key insight:** vLLM uses the same OpenAI API format, so you swap it in with one line of code.

**Time commitment:** 8-10 hours
**Prerequisites:** Week 21 (understand open-source models), GPU access (or Colab/RunPod)

---

## Theory: 1 hour

### Why vLLM?

**Ollama** = Simple, CPU-friendly
- Good for: Development, single requests, no GPU needed

**vLLM** = Production speed, batching
- Good for: High throughput, multiple concurrent requests, GPU

**vLLM Optimizations:**

1. **Continuous Batching** — Process multiple requests in parallel, return as soon as ready
2. **PagedAttention** — Optimize KV cache memory, use much less VRAM
3. **Quantization support** — Run quantized models (AWQ, GPTQ) 2x faster

Example: Serve Llama 7B
- Ollama: ~2s per query
- vLLM: ~0.3s per query (6x faster!)

**Reading (1 hour total):**

1. **vLLM Quickstart** — https://docs.vllm.ai/en/latest/getting_started/quickstart.html
   Focus on: Getting started, OpenAI-compatible server (~20 min).

2. **What is PagedAttention** — Blog post on vLLM website
   Understand: Why vLLM is faster (~15 min).

3. **Quantization in vLLM** — https://docs.vllm.ai/en/latest/user_guide/quant.html
   Learn: GPTQ, AWQ formats, when to use (~15 min).

4. **Benchmarks** — Throughput comparison
   See: Real numbers on model serving speed (~10 min).

**Key concepts:**
- **vLLM server** — Serves models via OpenAI-compatible API
- **PagedAttention** — Clever way to manage KV cache (GPU memory)
- **Quantization** — 4-bit GPTQ: model 4x smaller, 1-2% quality loss
- **Throughput** — Requests per second (measure of production readiness)

---

## Library Setup

**GPU required:**
- NVIDIA: CUDA 12.1+
- AMD: ROCm 5.7+
- No GPU? Use Google Colab (free T4/A100) or RunPod ($0.44/hr with T4)

```bash
# Install vLLM (warning: large, installs PyTorch)
pip install vllm

# Verify GPU is available
python -c "import torch; print(torch.cuda.is_available())"
# True
```

**If no local GPU, use Google Colab:**
```python
!pip install vllm
!git clone https://github.com/vllm-project/vllm.git
!cd vllm && python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-2-7b-hf \
  --gpu-memory-utilization 0.8
```

---

## Project: Deploy a High-Performance Model Server + Benchmark

**Goal:** Serve Llama 7B with vLLM, benchmark concurrent requests, compare to Ollama.

**What you're doing:**
1. Start vLLM server
2. Call from Python with same OpenAI client code (works with existing app!)
3. Send 50 concurrent requests, measure throughput
4. Try quantized model (AWQ/GPTQ), measure speed vs quality
5. Add to docker-compose
6. Document when to use each approach

---

## Step-by-Step

### Step 1: Start vLLM Server (OpenAI-Compatible)

**Local (on GPU machine):**

```bash
# Start vLLM server (listens on 8000)
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-2-7b-hf \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.8 \
  --host 0.0.0.0 \
  --port 8000

# First run downloads model (~14GB for 7B)
# Then waits for requests:
# INFO: Uvicorn running on http://0.0.0.0:8000
# INFO: Application startup complete
```

**On Google Colab:**

```python
!pip install vllm
import subprocess
import time

# Start vLLM in background
process = subprocess.Popen([
    "python", "-m", "vllm.entrypoints.openai.api_server",
    "--model", "meta-llama/Llama-2-7b-hf",
    "--trust-remote-code",
    "--gpu-memory-utilization", "0.9"
], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

time.sleep(30)  # Wait for startup
print("vLLM server running!")
```

### Step 2: Call vLLM with OpenAI Client

Create `test_vllm.py`:

```python
from openai import OpenAI
import time

# Point to vLLM server instead of OpenAI API (same code!)
client = OpenAI(
    api_key="not-needed",
    base_url="http://localhost:8000/v1"
)

# Single request
start = time.time()
response = client.chat.completions.create(
    model="meta-llama/Llama-2-7b-hf",
    messages=[
        {"role": "user", "content": "What is machine learning in 2 sentences?"}
    ],
    max_tokens=100,
    temperature=0.7
)
latency = time.time() - start

print(f"Answer: {response.choices[0].message.content}")
print(f"Latency: {latency:.2f}s")
print(f"Tokens: {response.usage.total_tokens}")

# That's it! Same API, but running locally at 6x speed!
```

**Key insight:** Your existing code doesn't change! Just swap the `base_url`.

### Step 3: Benchmark Concurrent Requests

Create `benchmark_vllm.py`:

```python
import asyncio
import time
from openai import AsyncOpenAI
import numpy as np

# Point to vLLM
client = AsyncOpenAI(
    api_key="not-needed",
    base_url="http://localhost:8000/v1"
)

async def single_request(query: str):
    """Make a single request, return latency."""
    start = time.time()
    response = await client.chat.completions.create(
        model="meta-llama/Llama-2-7b-hf",
        messages=[{"role": "user", "content": query}],
        max_tokens=100,
        temperature=0.7
    )
    latency = time.time() - start
    return latency

async def benchmark_concurrent(num_requests: int = 50):
    """Send N requests concurrently, measure throughput."""
    queries = [
        "What is machine learning?",
        "Explain neural networks.",
        "What is a transformer?",
        "How does attention work?",
    ] * (num_requests // 4)

    print(f"Sending {num_requests} concurrent requests...")

    start_time = time.time()

    # Send all requests at once
    tasks = [single_request(q) for q in queries[:num_requests]]
    latencies = await asyncio.gather(*tasks)

    total_time = time.time() - start_time

    # Calculate metrics
    latencies = np.array(latencies)

    print("\n" + "="*60)
    print(f"Total time: {total_time:.2f}s")
    print(f"Requests: {num_requests}")
    print(f"Throughput: {num_requests / total_time:.1f} requests/sec")
    print(f"P50 latency: {np.percentile(latencies, 50):.3f}s")
    print(f"P95 latency: {np.percentile(latencies, 95):.3f}s")
    print(f"P99 latency: {np.percentile(latencies, 99):.3f}s")
    print("="*60)

    return {
        "num_requests": num_requests,
        "total_time": total_time,
        "throughput": num_requests / total_time,
        "p50": np.percentile(latencies, 50),
        "p95": np.percentile(latencies, 95),
        "p99": np.percentile(latencies, 99)
    }

# Run benchmark
if __name__ == "__main__":
    results = asyncio.run(benchmark_concurrent(num_requests=50))

    # Typical output:
    # Total time: 3.45s
    # Requests: 50
    # Throughput: 14.5 requests/sec
    # P50 latency: 0.065s
    # P95 latency: 0.185s
    # P99 latency: 0.275s
```

Run:
```bash
python benchmark_vllm.py
```

**Comparison:**
- **Ollama** (single-threaded): 50 requests = 50 * 2s = 100s
- **vLLM** (batching): 50 requests = 3.5s (28x faster!)

### Step 4: Try Quantized Model (AWQ/GPTQ)

Quantized models are 4x smaller and 2-4x faster with minimal quality loss.

```bash
# Find quantized models on Hugging Face
# Search: "llama-2-7b-gptq" or "llama-2-7b-awq"

# Example: GPTQ quantized Llama 2 7B
python -m vllm.entrypoints.openai.api_server \
  --model TheBloke/Llama-2-7B-Chat-GPTQ \
  --quantization gptq \
  --gpu-memory-utilization 0.9 \
  --host 0.0.0.0 \
  --port 8000
```

**Benchmark quantized vs full precision:**

```python
import time
from openai import OpenAI

models = {
    "full_precision": "meta-llama/Llama-2-7b-hf",  # 13GB
    "gptq_4bit": "TheBloke/Llama-2-7B-Chat-GPTQ"    # 4GB
}

for name, model in models.items():
    client = OpenAI(api_key="none", base_url="http://localhost:8000/v1")

    # Warm up
    client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=10
    )

    # Benchmark
    latencies = []
    for _ in range(10):
        start = time.time()
        client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "What is AI?"}],
            max_tokens=100
        )
        latencies.append(time.time() - start)

    avg_latency = sum(latencies) / len(latencies)
    print(f"{name}: {avg_latency:.3f}s per request")

# Output:
# full_precision: 0.850s per request
# gptq_4bit: 0.320s per request (2.6x faster!)
```

### Step 5: Connect vLLM to Your RAG App

Update `backend/main.py`:

```python
from openai import OpenAI
import os

# Detect if using vLLM
USE_VLLM = os.getenv("USE_VLLM", "false").lower() == "true"

if USE_VLLM:
    client = OpenAI(
        api_key="not-needed",
        base_url=os.getenv("VLLM_URL", "http://localhost:8000/v1")
    )
else:
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

async def call_llm(query: str, documents: list) -> tuple:
    """Call LLM via vLLM or OpenAI API."""

    if USE_VLLM:
        model = "meta-llama/Llama-2-7b-hf"
    else:
        model = "gpt-4o-mini"

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are helpful. Answer based on documents."},
            {"role": "user", "content": f"Docs: {documents}\n\nQ: {query}"}
        ],
        max_tokens=500,
        temperature=0.7
    )

    answer = response.choices[0].message.content
    tokens = response.usage.total_tokens

    return answer, tokens

# Set env var to enable vLLM
# export USE_VLLM=true
# export VLLM_URL=http://localhost:8000/v1
# python main.py
```

### Step 6: Add vLLM to docker-compose.yml

Update `docker-compose.yml`:

```yaml
version: '3.8'

services:
  vllm:
    # Uses vLLM image with GPU support
    image: vllm/vllm-openai:latest
    container_name: rag-vllm
    ports:
      - "8000:8000"
    environment:
      # Choose model
      - MODEL_NAME=meta-llama/Llama-2-7b-hf
      # Or use quantized: TheBloke/Llama-2-7B-Chat-GPTQ
      - QUANTIZATION=gptq
      - TENSOR_PARALLEL_SIZE=1
    volumes:
      # Cache downloaded models
      - hf_cache:/root/.cache/huggingface
    runtime: nvidia  # GPU support
    networks:
      - ai-network
    restart: unless-stopped

  backend:
    build:
      context: ./backend
      dockerfile: Dockerfile
    environment:
      - USE_VLLM=true
      - VLLM_URL=http://vllm:8000/v1
      - OPENAI_API_KEY=${OPENAI_API_KEY}  # Fallback if vLLM unavailable
    depends_on:
      - vllm
    # ... rest of config

volumes:
  hf_cache:

networks:
  ai-network:
    driver: bridge
```

**Start everything:**
```bash
docker compose up --build

# vLLM server starts (takes 2-3 min to download model)
# Backend connects to vLLM at http://vllm:8000/v1
# Everything works with one command!
```

### Step 7: Benchmark vLLM vs Ollama Throughput

Create `compare_servers.py`:

```python
import asyncio
import time
import numpy as np
from openai import AsyncOpenAI

async def benchmark_server(base_url: str, model: str, name: str, num_requests: int = 30):
    """Benchmark a server (Ollama or vLLM)."""
    client = AsyncOpenAI(api_key="none", base_url=base_url)

    queries = ["What is machine learning?"] * num_requests

    print(f"\nBenchmarking {name} ({model})...")

    start = time.time()
    tasks = []

    for q in queries:
        async def req():
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": q}],
                max_tokens=100
            )
            return time.time()

        tasks.append(req())

    end_times = await asyncio.gather(*tasks)
    total_time = time.time() - start

    print(f"  Total: {total_time:.2f}s")
    print(f"  Throughput: {num_requests / total_time:.1f} req/s")

    return num_requests / total_time

async def compare():
    """Compare Ollama vs vLLM."""

    throughputs = {}

    # Test Ollama
    try:
        tps = await benchmark_server(
            "http://localhost:11434/v1",
            "llama3.1:8b",
            "Ollama"
        )
        throughputs["Ollama"] = tps
    except:
        print("Ollama not running")

    # Test vLLM
    try:
        tps = await benchmark_server(
            "http://localhost:8000/v1",
            "meta-llama/Llama-2-7b-hf",
            "vLLM (full)"
        )
        throughputs["vLLM (full)"] = tps
    except:
        print("vLLM not running")

    # Print results
    print("\n" + "="*50)
    print("Throughput Comparison (requests/sec)")
    print("="*50)
    for name, tps in sorted(throughputs.items(), key=lambda x: x[1], reverse=True):
        print(f"{name:<20} {tps:.1f} req/s")

    return throughputs

if __name__ == "__main__":
    asyncio.run(compare())

# Expected output:
# ==================================================
# Throughput Comparison (requests/sec)
# ==================================================
# vLLM (full)          14.5 req/s
# Ollama               0.8 req/s
# (vLLM is ~18x faster!)
```

### Step 8: Document When to Use Each

Create `DEPLOYMENT_GUIDE.md`:

```markdown
# Model Serving Decision Guide

## Use Ollama When:
- **Development environment** — Quick iteration
- **CPU-only machines** — Ollama works on CPU
- **Single requests** — No concurrency needed
- **Simplicity** — Just `ollama run llama3.1:8b`

**Command:**
```bash
ollama pull llama3.1:8b
ollama run llama3.1:8b
```

**Latency:** ~2 seconds per request

---

## Use vLLM When:
- **Production** — High concurrency expected
- **Multiple users** — Batching improves throughput
- **GPU available** — NVIDIA T4 or better
- **Cost optimization** — Lower latency = lower total cost

**Command:**
```bash
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-2-7b-hf \
  --gpu-memory-utilization 0.8
```

**Latency:** ~0.3 seconds per request (6x faster!)
**Throughput:** 10-15 requests/sec with 50 concurrent

---

## Use OpenAI API When:
- **Best accuracy needed** — GPT-4o for complex reasoning
- **No GPU available** — Colab only has T4 (slow for vLLM)
- **Small number of queries** — Caching makes cost acceptable
- **Enterprise requirements** — SLA, monitoring, support

**Cost:** $0.15-5 per 1M input tokens
**Latency:** 1-2 seconds (API network overhead)
**Upside:** Best accuracy (88%+ on RAG tasks)

---

## Recommended Setup

**Development:**
```
Ollama (local, instant feedback)
```

**Production (low QPS):**
```
vLLM with quantized model on T4 GPU ($0.44/hr)
```

**Production (high QPS or accuracy critical):**
```
vLLM Llama 7B + GPT-4o API fallback
Route easy questions to Llama, hard to GPT-4o
```

**Enterprise:**
```
vLLM fine-tuned Llama (Week 23) for domain tasks
GPT-4o for general/complex queries
```
```

---

## What You'll Understand After This Week

- **vLLM architecture** — Continuous batching, PagedAttention
- **Throughput optimization** — Concurrent requests vs single requests
- **Quantization** — Trade-offs between size, speed, quality
- **Production readiness** — How to serve models at scale
- **Cost-benefit analysis** — When to use local vs API
- **Deployment options** — Docker, Colab, cloud GPUs
- **OpenAI compatibility** — Why vLLM API is same as OpenAI's

---

## Common Mistakes

1. **Running vLLM without GPU**
   - ❌ On CPU: Llama 7B takes 30+ seconds per token
   - ✅ Use GPU (even T4 is fine) or use Ollama on CPU

2. **Not enabling GPU in Docker**
   - ❌ `docker compose up` with vLLM image, but no NVIDIA runtime
   - ✅ Add `runtime: nvidia` to docker-compose service

3. **Comparing single-request latency**
   - ❌ vLLM slower for 1 request than Ollama
   - ✅ vLLM wins at 10+ concurrent requests (batching benefit)

4. **Using full-precision model in production**
   - ❌ 13GB model takes 30-50% VRAM
   - ✅ Use quantized (4GB, 2-3x faster)

---

## GitHub Push Instructions

```bash
git add benchmark_vllm.py compare_servers.py DEPLOYMENT_GUIDE.md
git commit -m "Week 22: vLLM Model Serving - production-scale inference"

git push origin main
```

---

**Next week:** Fine-tune models to your domain (text-to-SQL, custom classification).
