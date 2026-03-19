# Week 17: Docker + Deployment — Ship Your App

## Overview

Docker containerizes your AI applications so they run identically on your laptop, a colleague's machine, and production servers. This week you'll take your Production RAG App from Week 11 and package it (frontend + backend + vector database) into containers that deploy with a single command.

**Time commitment:** 8-10 hours
**Target:** Anyone who completed Week 11 with a working RAG app

---

## Theory: 1 hour

### What is Docker and Why?

Docker packages your application, all its dependencies, and configuration into an **image**. An image is a blueprint. When you run an image, it becomes a **container** — an isolated process with its own filesystem, network, and environment.

**Why containerize?**
- Eliminates "works on my machine, broken in production"
- Easy deployment: same image runs on your laptop, cloud, server
- Easy scaling: spin up 10 copies of your container
- Easy rollback: keep old images, run them if new version breaks

**Reading (1 hour total):**

1. **Docker Getting Started** — https://docs.docker.com/get-started/
   Read parts 1-4 (~30 min). Focus on: What's a container? What's an image? Dockerfile basics.

2. **freeCodeCamp Multi-Agent AI with Docker** — https://www.freecodecamp.org/news/build-and-deploy-multi-agent-ai-with-python-and-docker/
   Skim the Docker sections (~15 min). Look for: Python app in container, env variables, docker-compose.

3. **DataCamp Deploy LLM Apps with Docker** — https://www.datacamp.com/tutorial/deploy-llm-applications-using-docker
   Read the FastAPI + Docker section (~15 min). Focus on: Dockerfile for Python, exposing ports.

**Key concepts:**
- `FROM` — Base image (Python, Ubuntu, etc.)
- `RUN` — Execute commands during build (pip install)
- `COPY` — Copy files from your machine into the container
- `EXPOSE` — Declare which port the app listens on
- `CMD` — Default command to run when container starts
- `docker-compose` — Run multiple containers together (backend, frontend, database)

---

## Library Setup

```bash
# Install Docker Desktop for your OS
# macOS/Windows: https://www.docker.com/products/docker-desktop
# Linux: https://docs.docker.com/engine/install/

# Verify installation
docker --version
docker compose version

# Python libraries for your app (from Week 11)
pip install fastapi uvicorn qdrant-client openai langchain-openai langchain-community python-dotenv streamlit
```

---

## Project: Containerize Your Production RAG App from Week 11

**Goal:** Take your Week 11 RAG app (FastAPI backend, Streamlit frontend, Qdrant vector DB) and run it with `docker compose up`.

**Folder structure you'll create:**
```
rag-app-deployed/
├── docker-compose.yml
├── .dockerignore
├── backend/
│   ├── Dockerfile
│   ├── main.py            (your FastAPI app)
│   ├── requirements.txt
│   ├── .env.example
│   └── app/
│       ├── rag.py
│       ├── retriever.py
│       └── models.py
├── frontend/
│   ├── Dockerfile
│   ├── app.py             (your Streamlit app)
│   ├── requirements.txt
│   └── .env.example
└── qdrant/
    └── storage/           (persistent vector DB)
```

---

## Step-by-Step

### Step 1: Write Dockerfile for FastAPI Backend

Create `backend/Dockerfile`:

```dockerfile
# Use Python 3.11 slim image (small, fast to download)
FROM python:3.11-slim

# Set working directory inside container
WORKDIR /app

# Copy requirements first (Docker caches layers, so dependencies cached if code changes)
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose port (FastAPI will run on 8000)
EXPOSE 8000

# Health check (optional but recommended)
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Run the app
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Key points:**
- `python:3.11-slim` — Lightweight base image (~160MB vs 900MB for full Python)
- `WORKDIR /app` — Creates and changes to /app directory inside container
- Copy requirements before code — Docker layers are cached. If you only change code, pip install is skipped
- `--host 0.0.0.0` — Listen on all interfaces (required for Docker networking)

### Step 2: Write Dockerfile for Streamlit Frontend

Create `frontend/Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

# Streamlit-specific settings: disable telemetry, run in headless mode
ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_SERVER_ENABLECORS=false

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Step 3: Create docker-compose.yml

Create `docker-compose.yml` at the root of your project:

```yaml
version: '3.8'

services:
  # Qdrant vector database
  qdrant:
    image: qdrant/qdrant:latest
    container_name: qdrant
    ports:
      - "6333:6333"
    volumes:
      - ./qdrant/storage:/qdrant/storage
    environment:
      - QDRANT_API_KEY=${QDRANT_API_KEY:-}
    networks:
      - ai-network

  # FastAPI backend
  backend:
    build:
      context: ./backend
      dockerfile: Dockerfile
    container_name: rag-backend
    ports:
      - "8000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - QDRANT_URL=http://qdrant:6333
      - QDRANT_API_KEY=${QDRANT_API_KEY:-}
    depends_on:
      qdrant:
        condition: service_started
    volumes:
      - ./backend:/app
    networks:
      - ai-network
    restart: unless-stopped

  # Streamlit frontend
  frontend:
    build:
      context: ./frontend
      dockerfile: Dockerfile
    container_name: rag-frontend
    ports:
      - "8501:8501"
    environment:
      - BACKEND_URL=http://backend:8000
      - OPENAI_API_KEY=${OPENAI_API_KEY}
    depends_on:
      - backend
    volumes:
      - ./frontend:/app
    networks:
      - ai-network
    restart: unless-stopped

networks:
  ai-network:
    driver: bridge
```

**What's happening:**
- `qdrant` service — Vector database, listens on 6333
- `backend` service — Builds from `./backend/Dockerfile`, listens on 8000, connects to qdrant
- `frontend` service — Builds from `./frontend/Dockerfile`, listens on 8501, connects to backend
- `depends_on` — Frontend waits for backend, backend waits for qdrant
- `networks` — All services on same network, can use service names as hostnames
- `volumes` — Map local folders into containers (for development live reload)
- `environment` — Pass secrets from `.env` file

### Step 4: Create .dockerignore

Create `.dockerignore` at root (tells Docker what to skip when copying files):

```
# Python
__pycache__
*.pyc
*.pyo
*.pyd
.Python
env/
venv/
.venv

# IDE
.vscode
.idea
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db

# Project
.git
.gitignore
.env
.env.local
README.md
.pytest_cache
.coverage
htmlcov/

# Large files
*.zip
*.tar.gz
```

### Step 5: Environment Variables for Secrets

Create `.env` at root (never commit this):

```bash
# .env file (add to .gitignore)
OPENAI_API_KEY=sk-your-key-here
QDRANT_API_KEY=your-qdrant-key
```

In your backend code (`backend/main.py`), read from environment:

```python
import os
from dotenv import load_dotenv

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
```

**Why not hardcode secrets?**
- Never commit `.env` to git
- Docker images shouldn't contain secrets
- Different environments (dev/staging/prod) have different keys

### Step 6: Add Health Check Endpoints

In your `backend/main.py`, add a health check:

```python
from fastapi import FastAPI
from fastapi.responses import JSONResponse

app = FastAPI()

@app.get("/health")
async def health_check():
    """Endpoint for Docker to verify container is healthy."""
    return JSONResponse({"status": "healthy"})

@app.get("/ready")
async def readiness_check():
    """Check if dependencies (Qdrant, OpenAI) are available."""
    try:
        # Test Qdrant connection
        from qdrant_client import QdrantClient
        client = QdrantClient(url="http://qdrant:6333")
        client.get_collections()
        return JSONResponse({"status": "ready"})
    except Exception as e:
        return JSONResponse(
            {"status": "not_ready", "error": str(e)},
            status_code=503
        )
```

Docker's `HEALTHCHECK` periodically calls `/health`. If it fails 3 times, Docker restarts the container.

### Step 7: Multi-Stage Build for Small Images

For production, use multi-stage builds. Update `backend/Dockerfile`:

```dockerfile
# Stage 1: Build
FROM python:3.11-slim AS builder

WORKDIR /app

COPY requirements.txt .

# Install to a specific directory
RUN pip install --user --no-cache-dir -r requirements.txt

# Stage 2: Runtime (only copy what you need)
FROM python:3.11-slim

WORKDIR /app

# Copy Python packages from builder
COPY --from=builder /root/.local /root/.local

# Add local pip packages to PATH
ENV PATH=/root/.local/bin:$PATH

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Why multi-stage?**
- Build stage installs everything (compiler, build tools, etc.)
- Runtime stage only has the final app + installed packages
- Final image is 30-40% smaller

### Step 8: Run docker compose up

```bash
# Create necessary directories
mkdir -p qdrant/storage

# Create .env with your API keys
cp .env.example .env
# Edit .env, add your OPENAI_API_KEY

# Build and start all services
docker compose up --build

# In another terminal, test the app
curl http://localhost:8000/health
curl http://localhost:8501  # Opens Streamlit in browser

# View logs
docker compose logs -f backend
docker compose logs -f frontend

# Stop everything
docker compose down

# Stop and remove volumes (delete database)
docker compose down -v
```

**Expected output:**
```
qdrant-1    | Server running at http://0.0.0.0:6333
rag-backend-1   | INFO:     Uvicorn running on http://0.0.0.0:8000
rag-frontend-1  | You can now view your Streamlit app in your browser.
rag-frontend-1  | URL: http://localhost:8501
```

Visit `http://localhost:8501` in your browser. Streamlit frontend connects to backend at `http://backend:8000` (inside the network).

---

## What You'll Understand After This Week

- **Containerization**: How Docker images are built layer-by-layer and cached
- **Networking**: How containers on the same network communicate by service name
- **Compose**: Running multi-container apps with a single YAML file
- **Environment management**: Passing secrets and config to containers without hardcoding
- **Health checks**: Monitoring container health and restarting on failure
- **Volumes**: Persistent storage (Qdrant data survives container restarts)
- **Deployment readiness**: Your app can now run anywhere (laptop, AWS, DigitalOcean, Render)

---

## Common Mistakes

1. **Hardcoding secrets in Dockerfile or image**
   - ❌ `RUN echo "OPENAI_API_KEY=sk-123" > .env`
   - ✅ Pass via `environment` in docker-compose.yml or `docker run -e` flag

2. **Using `localhost` in container code**
   - ❌ `client = QdrantClient("http://localhost:6333")`
   - ✅ `client = QdrantClient("http://qdrant:6333")` (use service name)

3. **Copying entire directory, including venv and __pycache__**
   - ❌ `COPY . .` without .dockerignore
   - ✅ Use .dockerignore to exclude venv, __pycache__, .git, .env

4. **Forgetting `--host 0.0.0.0` in Dockerfile CMD**
   - ❌ `CMD ["uvicorn", "main:app"]` (defaults to 127.0.0.1, unreachable from other containers)
   - ✅ `CMD ["uvicorn", "main:app", "--host", "0.0.0.0"]`

---

## GitHub Push Instructions

```bash
# Initialize repo (if new)
git init
git add .
git commit -m "Week 17: Docker + Deployment - containerize RAG app"

# Or if existing repo
git add docker-compose.yml backend/Dockerfile frontend/Dockerfile .dockerignore
git commit -m "Week 17: Docker + Deployment - containerize RAG app"

# Push to GitHub
git remote add origin https://github.com/YOUR_USERNAME/week-17-docker-deployment.git
git branch -M main
git push -u origin main

# Make sure .env is in .gitignore
echo ".env" >> .gitignore
git add .gitignore
git commit -m "Add .env to gitignore"
```

**What to include in README.md:**
```markdown
# Week 17: Docker Deployment

## Quick Start

```bash
docker compose up --build
```

Visit http://localhost:8501

## Architecture

- **Frontend**: Streamlit on port 8501
- **Backend**: FastAPI on port 8000
- **Vector DB**: Qdrant on port 6333

## Environment Variables

Create `.env` with:
```
OPENAI_API_KEY=sk-...
```

## Troubleshooting

Containers not communicating?
```bash
docker compose logs backend
docker compose exec backend ping qdrant
```
```

---

**Next week:** Add authentication (API keys, JWT) and security (rate limiting, prompt injection defense).
