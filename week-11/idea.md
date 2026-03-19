# Week 11: Production RAG App — Deploy It

**Objective:** Build a fully deployed RAG system with Qdrant vector DB, FastAPI backend, Streamlit frontend, and Docker orchestration.

**Time Estimate:** 10 hours

## Theory (1 hour)

Moving from local prototype (Week 9-10) to production requires:
- **Persistent Vector DB:** ChromaDB is easy but Qdrant scales. Qdrant persists, distributes, and clusters.
- **API Backend:** FastAPI exposes your RAG as HTTP endpoints. Separates data/logic from UI.
- **Containerization:** Docker packages everything reproducibly. `docker-compose up` starts the full stack.
- **Incremental Indexing:** Hash-based deduplication so re-indexing doesn't re-embed unchanged files.
- **Health Checks:** Endpoints tell orchestrators (Kubernetes, cloud platforms) if services are alive.

**Essential Reading:**
- Qdrant Quickstart: https://qdrant.tech/documentation/quickstart/
- Docker Getting Started: https://docs.docker.com/get-started/ (sections 1-3)
- FastAPI with LangChain: https://python.langchain.com/docs/integrations/frameworks/fastapi/

**Key Insight:** You're building a microservices app: backend (logic) + frontend (UI) + vector DB (data), all isolated in containers.

---

## Library Setup

```bash
pip install fastapi uvicorn pydantic
pip install qdrant-client
pip install streamlit
pip install langchain langchain-openai langchain-community
pip install python-dotenv
```

Docker:
```bash
# Install Docker: https://docs.docker.com/get-started/
# Verify:
docker --version
docker-compose --version
```

---

## Project: Production RAG with API, UI, and Vector Database

You'll deploy a fully containerized RAG system that separates backend, frontend, and database.

### Step 1: Switch from ChromaDB to Qdrant (production vector DB)

```python
# qdrant_setup.py
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import os
import uuid

# Initialize Qdrant client
# Ephemeral (in-memory) for testing, persistent directory for production
client = QdrantClient(
    path="./qdrant_data"  # Persists to disk
)

# Define collection schema
collection_name = "rag_documents"

# Create collection if it doesn't exist
try:
    client.get_collection(collection_name)
    print(f"Collection '{collection_name}' already exists")
except:
    print(f"Creating collection '{collection_name}'...")

    # Embedding size for OpenAI text-embedding-3-small
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=1536,  # text-embedding-3-small dimension
            distance=Distance.COSINE  # Cosine similarity
        )
    )

# Load and embed documents
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

# Load sample PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()
chunks = splitter.split_documents(documents)

# Embed and insert
points = []
for i, chunk in enumerate(chunks):
    # Generate embedding
    embedding = embeddings.embed_query(chunk.page_content)

    # Create point with metadata
    point = PointStruct(
        id=i,
        vector=embedding,
        payload={
            "text": chunk.page_content,
            "source": chunk.metadata.get("source", "unknown"),
            "page": chunk.metadata.get("page", 0),
        }
    )
    points.append(point)

# Insert points into Qdrant
client.upsert(
    collection_name=collection_name,
    points=points
)

print(f"Inserted {len(points)} vectors into Qdrant")

# Test retrieval
query_embedding = embeddings.embed_query("What are the main topics?")
results = client.search(
    collection_name=collection_name,
    query_vector=query_embedding,
    limit=3
)

print(f"\nRetrieved {len(results)} results:")
for result in results:
    print(f"  Score: {result.score:.3f}")
    print(f"  Source: {result.payload['source']} (Page {result.payload['page']})")
    print(f"  Text: {result.payload['text'][:100]}...")
```

**Why:** Qdrant is designed for production. It persists, scales horizontally, and supports filtering by metadata (e.g., "only search page 5").

### Step 2: Add incremental document processing (hash-based deduplication)

```python
# incremental_indexing.py
import hashlib
import json
import os
from pathlib import Path

class DocumentTracker:
    """Track which files have been indexed to avoid re-embedding unchanged files"""

    def __init__(self, tracking_file="indexed_files.json"):
        self.tracking_file = tracking_file
        self.index = self._load_index()

    def _load_index(self):
        """Load file hash index"""
        if os.path.exists(self.tracking_file):
            with open(self.tracking_file) as f:
                return json.load(f)
        return {}

    def compute_hash(self, file_path):
        """Compute SHA256 hash of file"""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    def should_reindex(self, file_path):
        """Check if file has changed since last indexing"""
        current_hash = self.compute_hash(file_path)
        stored_hash = self.index.get(file_path)

        if stored_hash != current_hash:
            return True
        return False

    def mark_indexed(self, file_path):
        """Record file as indexed"""
        self.index[file_path] = self.compute_hash(file_path)
        self._save_index()

    def _save_index(self):
        """Persist index"""
        with open(self.tracking_file, "w") as f:
            json.dump(self.index, f, indent=2)

    def get_changed_files(self, directory):
        """Return only files that have changed"""
        changed = []
        for file_path in Path(directory).glob("**/*"):
            if file_path.is_file() and self.should_reindex(str(file_path)):
                changed.append(file_path)
        return changed


# Usage
tracker = DocumentTracker("indexed_files.json")
changed_files = tracker.get_changed_files("./data")

print(f"Found {len(changed_files)} changed files:")
for f in changed_files:
    print(f"  - {f}")

# Process only changed files
for file_path in changed_files:
    print(f"Indexing {file_path}...")
    # ... load, split, embed, insert ...
    tracker.mark_indexed(str(file_path))

print("Incremental indexing complete!")
```

**Why:** In production, documents update frequently. Hash tracking prevents wasting API calls on unchanged files.

### Step 3: Build FastAPI backend with /ask and /upload endpoints

```python
# backend/main.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from qdrant_client import QdrantClient
import tempfile
from pathlib import Path

app = FastAPI(title="RAG Backend", version="1.0")

# Initialize services
client = QdrantClient(path="./qdrant_data")
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
collection_name = "rag_documents"


class QuestionRequest(BaseModel):
    """Request body for /ask endpoint"""
    query: str
    top_k: int = 3


class AnswerResponse(BaseModel):
    """Response body for /ask endpoint"""
    answer: str
    sources: list  # List of {"source": str, "page": int, "text": str}
    confidence: float  # 0-1 based on retrieval scores


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    qdrant_connected: bool
    collection_exists: bool


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        collections = client.get_collections()
        collection_exists = any(c.name == collection_name for c in collections.collections)

        return HealthResponse(
            status="healthy",
            qdrant_connected=True,
            collection_exists=collection_exists
        )
    except Exception as e:
        return HealthResponse(
            status="unhealthy",
            qdrant_connected=False,
            collection_exists=False
        ), 503


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """Main Q&A endpoint"""
    try:
        # Retrieve documents
        query_embedding = embeddings.embed_query(request.query)
        search_results = client.search(
            collection_name=collection_name,
            query_vector=query_embedding,
            limit=request.top_k
        )

        if not search_results:
            return AnswerResponse(
                answer="No relevant documents found.",
                sources=[],
                confidence=0.0
            )

        # Extract context
        context = "\n---\n".join([
            result.payload["text"] for result in search_results
        ])

        # Generate answer
        prompt = f"""Answer the question based on the context below.
If you can't answer from the context, say "I don't know".

Context:
{context}

Question: {request.query}

Answer:"""

        answer = llm.predict(prompt)

        # Extract sources
        sources = [
            {
                "source": result.payload["source"],
                "page": result.payload.get("page", 0),
                "text": result.payload["text"][:200],
                "score": result.score
            }
            for result in search_results
        ]

        # Calculate confidence (average retrieval score)
        confidence = sum(r.score for r in search_results) / len(search_results)

        return AnswerResponse(
            answer=answer,
            sources=sources,
            confidence=float(confidence)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and index a document"""
    try:
        # Save temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        # Load document (simplified - use appropriate loader)
        from langchain_community.document_loaders import PyPDFLoader
        from langchain.text_splitter import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        # Try PDF, fallback to text
        try:
            loader = PyPDFLoader(tmp_path)
            documents = loader.load()
        except:
            with open(tmp_path) as f:
                documents = [{"page_content": f.read(), "metadata": {}}]

        chunks = splitter.split_documents(documents)

        # Embed and store
        from qdrant_client.models import PointStruct

        points = []
        for i, chunk in enumerate(chunks):
            embedding = embeddings.embed_query(chunk.page_content)
            point = PointStruct(
                id=hash(chunk.page_content) % (10 ** 9),  # Simple ID
                vector=embedding,
                payload={
                    "text": chunk.page_content,
                    "source": file.filename,
                    "page": chunk.metadata.get("page", 0),
                }
            )
            points.append(point)

        client.upsert(collection_name=collection_name, points=points)

        return {
            "status": "success",
            "filename": file.filename,
            "chunks_indexed": len(points)
        }

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

**Why:** FastAPI is modern, fast, and auto-generates OpenAPI docs. Pydantic ensures type safety for requests/responses.

### Step 4: Add Pydantic response models

(Covered in Step 3 above with `QuestionRequest`, `AnswerResponse`, `HealthResponse`)

### Step 5: Build Streamlit frontend that talks to FastAPI

```python
# frontend/app.py
import streamlit as st
import requests
import json
from pathlib import Path

st.set_page_config(page_title="RAG Chat", layout="wide")
st.title("📚 RAG Chat Interface")

# Backend URL (from environment or default)
BACKEND_URL = "http://backend:8000"

# Sidebar: file upload
st.sidebar.header("📄 Document Management")
uploaded_file = st.sidebar.file_uploader(
    "Upload a document",
    type=["pdf", "txt", "md"]
)

if uploaded_file:
    if st.sidebar.button("Upload & Index", key="upload_btn"):
        with st.spinner("Uploading..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getbuffer())}
                response = requests.post(f"{BACKEND_URL}/upload", files=files)

                if response.status_code == 200:
                    data = response.json()
                    st.sidebar.success(
                        f"✅ Indexed {data['chunks_indexed']} chunks from {data['filename']}"
                    )
                else:
                    st.sidebar.error(f"Upload failed: {response.text}")
            except Exception as e:
                st.sidebar.error(f"Connection error: {e}")

# Check backend health
try:
    health = requests.get(f"{BACKEND_URL}/health").json()
    backend_status = "🟢 Connected" if health["status"] == "healthy" else "🔴 Offline"
except:
    backend_status = "🔴 Offline"

st.sidebar.markdown(f"**Backend Status:** {backend_status}")

# Main: Q&A interface
st.header("Ask Questions")

query = st.text_input("Your question:", placeholder="e.g., What are the main findings?")

if query:
    with st.spinner("Searching..."):
        try:
            response = requests.post(
                f"{BACKEND_URL}/ask",
                json={"query": query, "top_k": 3}
            )

            if response.status_code == 200:
                result = response.json()

                # Display answer
                st.subheader("Answer")
                st.write(result["answer"])

                # Confidence indicator
                confidence = result["confidence"]
                st.metric("Retrieval Confidence", f"{confidence:.1%}")

                # Expandable sources
                with st.expander(f"📄 Sources ({len(result['sources'])} documents)"):
                    for i, source in enumerate(result["sources"], 1):
                        st.write(f"**{i}. {source['source']} (Page {source['page']})**")
                        st.write(f"Score: {source['score']:.3f}")
                        st.write(source["text"])
                        st.divider()

            else:
                st.error(f"Error: {response.text}")

        except requests.exceptions.ConnectionError:
            st.error("⚠️ Cannot connect to backend. Is it running?")
        except Exception as e:
            st.error(f"Error: {e}")

# Footer
st.divider()
st.caption("🚀 RAG Chat | Powered by FastAPI + Streamlit + Qdrant")
```

**Why:** Streamlit is perfect for data apps. It auto-refreshes and separates UI from backend logic.

### Step 6: Create docker-compose.yml (backend + frontend + qdrant)

```yaml
# docker-compose.yml
version: '3.8'

services:
  # Qdrant vector database
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"  # HTTP API
      - "6334:6334"  # gRPC
    volumes:
      - ./qdrant_data:/qdrant/storage
    environment:
      - QDRANT_API_KEY=${QDRANT_API_KEY:-}
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:6333/health"]
      interval: 10s
      timeout: 5s
      retries: 3

  # FastAPI backend
  backend:
    build:
      context: ./backend
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - QDRANT_URL=http://qdrant:6333
    volumes:
      - ./qdrant_data:/app/qdrant_data
    depends_on:
      qdrant:
        condition: service_healthy
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 10s
      timeout: 5s
      retries: 3

  # Streamlit frontend
  frontend:
    build:
      context: ./frontend
      dockerfile: Dockerfile
    ports:
      - "8501:8501"
    environment:
      - BACKEND_URL=http://backend:8000
    depends_on:
      - backend
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8501"]
      interval: 10s
      timeout: 5s
      retries: 3

volumes:
  qdrant_data:

networks:
  default:
    name: rag-network
```

**Why:** docker-compose orchestrates all three services. `depends_on` ensures startup order. Health checks enable auto-restart.

### Step 7: Add health check endpoints

(Covered in Step 3 with `/health` endpoint)

Test it:
```bash
curl http://localhost:8000/health
```

Response:
```json
{
  "status": "healthy",
  "qdrant_connected": true,
  "collection_exists": true
}
```

### Step 8: Run docker-compose up — full app starts with one command

```bash
# Create necessary directories
mkdir -p backend frontend qdrant_data

# Create .env file
cat > .env << EOF
OPENAI_API_KEY=sk-...
QDRANT_API_KEY=
EOF

# Build and start all services
docker-compose up --build

# In another terminal, test:
curl http://localhost:8000/health
# Visit http://localhost:8501 in browser
```

**Why:** One command starts everything. Reproducible everywhere: local, CI/CD, cloud.

---

## What You'll Understand After This Week

- How Qdrant scales beyond ChromaDB (persistence, distribution, metadata filtering)
- Incremental indexing with hash tracking (avoid wasted API calls)
- Microservices architecture: backend (logic) + frontend (UI) + database (data)
- FastAPI request/response validation with Pydantic
- Docker basics and multi-container orchestration with docker-compose
- Health checks for reliable service deployment
- How to separate concerns: UI developers can work on Streamlit while backend devs optimize retrieval

---

## Common Mistakes

1. **Forgetting environment variables in docker-compose** — Services can't find `OPENAI_API_KEY`. Use `.env` file.
2. **Using localhost inside containers** — Containers are isolated. Use service names (`http://qdrant:6333`, not `http://localhost:6333`).
3. **Not persisting Qdrant data** — Add `volumes: - ./qdrant_data:/qdrant/storage` or you lose data on restart.
4. **Skipping health checks** — Services start before they're ready. Health checks ensure graceful startup.

---

## GitHub Setup

```bash
cd ~/projects
mkdir week-11-production-rag && cd week-11-production-rag
git init
git add .
git commit -m "Week 11: Production RAG - Qdrant, FastAPI, Streamlit, Docker"
git remote add origin https://github.com/YOUR_USERNAME/week-11-production-rag.git
git push -u origin main
```

**Push your:**
- `docker-compose.yml`
- `backend/main.py` (FastAPI app)
- `backend/Dockerfile`
- `backend/requirements.txt`
- `frontend/app.py` (Streamlit app)
- `frontend/Dockerfile`
- `frontend/requirements.txt`
- `.env.example`
- `README.md` (docker-compose up instructions)
