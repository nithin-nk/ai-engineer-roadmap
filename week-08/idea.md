# Week 8: Chunking + Vector Database — Chat With a PDF

## Topic
Break documents into chunks, store in a vector database, build a basic RAG (Retrieval-Augmented Generation) system.

## Why This Week?
You know embeddings (Week 7). You know LLMs (Week 2). This week you combine them: take a PDF, split it into chunks, embed those chunks, store them, and let the LLM answer questions about the document. This is RAG. This is how ChatGPT can "read" documents. This is the core pattern for all production AI systems.

## Theory (1 hour)

1. **Chunking Strategies for RAG** (Weaviate): https://weaviate.io/blog/chunking-strategies-for-rag
   - Fixed-size chunks: simple but dumb (splits in middle of ideas)
   - Overlap: prevents losing context at chunk boundaries
   - Smart chunking: preserve sentence/paragraph structure

2. **ChromaDB Getting Started**: https://docs.trychroma.com/docs/overview/getting-started
   - In-memory vector database
   - Simple API: add documents → query
   - Perfect for learning (not for production at scale)

3. **Chunking Best Practices** (Unstructured): https://unstructured.io/blog/chunking-for-rag-best-practices
   - Ideal chunk size: 512-1024 tokens (context window matters)
   - Preserve metadata (page numbers, source)
   - Test different chunk sizes

4. **Key Concepts**:
   - Chunking: split document into overlapping pieces
   - Embedding: convert chunks to vectors
   - Storage: save vectors + metadata
   - Retrieval: embed query, find similar chunks, send to LLM
   - Generation: LLM reads retrieved chunks and answers

## Library Setup

```bash
mkdir week-08-pdf-qa
cd week-08-pdf-qa
python -m venv venv
source venv/bin/activate

pip install chromadb pymupdf sentence-transformers openai streamlit python-dotenv
```

Create `.env`:
```
OPENAI_API_KEY=sk-...
```

## Project: PDF Q&A System

You're building a RAG system. By the end:
- Extract text from PDF (preserve page numbers)
- Chunk text with overlap
- Store chunks in ChromaDB
- Retrieve relevant chunks for questions
- Feed to LLM for answers with citations
- Test on answerable and unanswerable questions
- Experiment with chunk sizes
- Build Streamlit UI
- Document failures

### Step 1: Extract text from PDF and preserve page numbers

Create `pdf_processor.py`:

```python
import pymupdf  # Also called fitz

def extract_text_with_pages(pdf_path):
    """Extract text from PDF, tracking which page each text came from"""
    doc = pymupdf.open(pdf_path)

    pages_content = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()

        pages_content.append({
            "page": page_num + 1,  # 1-indexed
            "text": text
        })

    return pages_content

# Test it
if __name__ == "__main__":
    pages = extract_text_with_pages("sample.pdf")

    print(f"Extracted {len(pages)} pages")
    for page in pages[:2]:
        print(f"\nPage {page['page']}:")
        print(page['text'][:200])
```

You'll need a PDF. For testing, download a simple one:
```bash
# Download a short PDF
wget https://arxiv.org/pdf/1706.03762.pdf -O sample.pdf  # Transformer paper
```

### Step 2: Chunk text with fixed-size and overlap

```python
def chunk_text(text, chunk_size=500, overlap=50):
    """
    Split text into overlapping chunks.

    chunk_size: characters per chunk
    overlap: characters of overlap between consecutive chunks
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)

        # Move start by (chunk_size - overlap) to create overlap
        start = end - overlap

    return chunks

# Test it
if __name__ == "__main__":
    text = "This is a sample text. " * 100  # ~2400 characters

    chunks = chunk_text(text, chunk_size=500, overlap=50)

    print(f"Total text: {len(text)} chars")
    print(f"Chunks: {len(chunks)}")
    print(f"\nChunk 0: {chunks[0][:100]}...")
    print(f"\nChunk 1: {chunks[1][:100]}...")
    print(f"\nOverlap check: {chunks[0][-50:]} == {chunks[1][:50]}")
```

Output:
```
Total text: 2400 chars
Chunks: 5
Overlap check: (last 50 chars of chunk 0) == (first 50 chars of chunk 1)
```

The overlap means chunk boundaries don't cut ideas in half.

### Step 3: Store chunks in ChromaDB

```python
import chromadb
from sentence_transformers import SentenceTransformer

def build_knowledge_base(pdf_path, collection_name="pdf_qa"):
    """Extract, chunk, embed, and store PDF in ChromaDB"""

    # Initialize ChromaDB
    client = chromadb.Client()
    collection = client.get_or_create_collection(name=collection_name)

    # Extract pages
    from pdf_processor import extract_text_with_pages, chunk_text
    pages = extract_text_with_pages(pdf_path)

    # Chunk and store
    chunk_id = 0
    for page in pages:
        chunks = chunk_text(page["text"], chunk_size=500, overlap=50)

        for chunk in chunks:
            if len(chunk.strip()) < 10:  # Skip tiny chunks
                continue

            collection.add(
                ids=[f"chunk_{chunk_id}"],
                documents=[chunk],
                metadatas=[{"page": page["page"]}]
            )
            chunk_id += 1

    print(f"Stored {chunk_id} chunks in ChromaDB")
    return client, collection

# Test it
if __name__ == "__main__":
    client, collection = build_knowledge_base("sample.pdf")
    print(f"Collection size: {collection.count()}")
```

ChromaDB will automatically embed your chunks using the default embedding model.

### Step 4: Query ChromaDB and get relevant chunks

```python
def retrieve_relevant_chunks(collection, query, top_k=5):
    """
    Query the knowledge base and return top-k relevant chunks
    """
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )

    # Format results
    retrieved = []
    for i in range(len(results["ids"][0])):
        retrieved.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "page": results["metadatas"][0][i]["page"],
            "distance": results["distances"][0][i]  # Lower = more similar
        })

    return retrieved

# Test it
if __name__ == "__main__":
    from pdf_processor_chunked import build_knowledge_base

    _, collection = build_knowledge_base("sample.pdf")

    query = "What is a transformer?"
    results = retrieve_relevant_chunks(collection, query, top_k=3)

    print(f"Query: '{query}'")
    print("-" * 60)
    for i, result in enumerate(results, 1):
        print(f"\n{i}. Page {result['page']} (distance: {result['distance']:.3f})")
        print(f"   {result['text'][:150]}...")
```

### Step 5: Add an LLM to answer questions with retrieved context

```python
from openai import OpenAI

def answer_question(collection, question, top_k=5):
    """
    Retrieve relevant chunks and ask LLM to answer.
    Include retrieved text as context.
    """
    client = OpenAI()

    # Retrieve relevant chunks
    from qa_system import retrieve_relevant_chunks
    chunks = retrieve_relevant_chunks(collection, question, top_k=top_k)

    # Build context
    context = "\n\n".join([
        f"[Page {c['page']}] {c['text']}"
        for c in chunks
    ])

    # Ask LLM with context
    system_prompt = """You are a helpful assistant. Answer questions based on the provided document context.
If the answer is not in the context, say "I don't know based on the provided document."
Always cite the page number when answering."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"""Document context:
{context}

Question: {question}"""}
        ],
        temperature=0.7
    )

    answer = response.choices[0].message.content

    return {
        "question": question,
        "answer": answer,
        "retrieved_chunks": chunks
    }

# Test it
if __name__ == "__main__":
    from pdf_processor_chunked import build_knowledge_base

    _, collection = build_knowledge_base("sample.pdf")

    result = answer_question(collection, "What is the main topic of this paper?")
    print(f"Q: {result['question']}")
    print(f"A: {result['answer']}")
    print(f"\nUsed {len(result['retrieved_chunks'])} chunks")
```

### Step 6: Test with answerable and unanswerable questions

```python
def test_qa_system(collection):
    """Test with 10 questions: 5 answerable, 5 not in document"""

    answerable = [
        "What is the main topic?",
        "How does this system work?",
        "What are the key components?",
        "What are the results?",
        "Who are the authors?"
    ]

    unanswerable = [
        "What is the capital of France?",
        "How do I make pizza?",
        "What year was Python released?",
        "Who won the Super Bowl?",
        "What's the weather tomorrow?"
    ]

    print("ANSWERABLE QUESTIONS")
    print("=" * 60)
    for q in answerable:
        result = answer_question(collection, q)
        print(f"\nQ: {q}")
        print(f"A: {result['answer'][:200]}...")

    print("\n\nUNANSWERABLE QUESTIONS")
    print("=" * 60)
    for q in unanswerable:
        result = answer_question(collection, q)
        print(f"\nQ: {q}")
        print(f"A: {result['answer'][:200]}...")
        # Check if it correctly says "I don't know"
        if "don't know" in result['answer'].lower():
            print("  ✓ Correctly refused to answer")
        else:
            print("  ✗ HALLUCINATED (bad!)")
```

You'll find that:
- Answerable questions work well
- Some unanswerable questions get correct "I don't know" responses
- Some get hallucinated answers (this is a real problem in RAG)

Document this.

### Step 7: Try different chunk sizes

```python
def compare_chunk_sizes(pdf_path, query, sizes=[256, 512, 1024]):
    """Compare retrieval quality at different chunk sizes"""

    from pdf_processor_chunked import build_knowledge_base

    results = {}

    for size in sizes:
        # Build KB with this chunk size
        client = chromadb.Client()
        collection = client.get_or_create_collection(name=f"chunks_{size}")

        pages = extract_text_with_pages(pdf_path)
        for page in pages:
            chunks = chunk_text(page["text"], chunk_size=size, overlap=size//4)
            for i, chunk in enumerate(chunks):
                collection.add(
                    ids=[f"chunk_{size}_{i}"],
                    documents=[chunk],
                    metadatas=[{"page": page["page"]}]
                )

        # Retrieve and answer
        result = answer_question(collection, query)
        results[size] = result

    # Compare
    print(f"Query: '{query}'")
    print("=" * 60)
    for size, result in results.items():
        print(f"\nChunk size: {size}")
        print(f"Answer: {result['answer'][:150]}...")
        print(f"Pages retrieved: {[c['page'] for c in result['retrieved_chunks']]}")

# Test
if __name__ == "__main__":
    compare_chunk_sizes("sample.pdf", "What is this about?")
```

Typical findings:
- Too small (256): noisy, less context
- Medium (512): good balance
- Large (1024): good for overview questions, might miss details

### Step 8: Build Streamlit UI with file upload and citations

Create `app.py`:

```python
import streamlit as st
import chromadb
from openai import OpenAI
from pdf_processor import extract_text_with_pages, chunk_text
from qa_system import answer_question
from dotenv import load_dotenv
import tempfile

load_dotenv()

st.set_page_config(page_title="PDF Q&A", layout="wide")
st.title("PDF Q&A with RAG")

client = OpenAI()

# Sidebar
with st.sidebar:
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file:
        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getbuffer())
            pdf_path = tmp.name

        # Build knowledge base
        with st.spinner("Processing PDF..."):
            chroma_client = chromadb.Client()
            collection = chroma_client.get_or_create_collection(name="pdf_qa")

            pages = extract_text_with_pages(pdf_path)
            chunk_count = 0

            for page in pages:
                chunks = chunk_text(page["text"], chunk_size=500, overlap=50)
                for i, chunk in enumerate(chunks):
                    if len(chunk.strip()) < 10:
                        continue
                    collection.add(
                        ids=[f"chunk_{chunk_count}"],
                        documents=[chunk],
                        metadatas=[{"page": page["page"]}]
                    )
                    chunk_count += 1

            st.success(f"Processed {len(pages)} pages, {chunk_count} chunks")

        # Store in session state
        st.session_state.collection = collection
        st.session_state.pdf_ready = True

# Main chat
if "pdf_ready" in st.session_state and st.session_state.pdf_ready:
    st.subheader("Ask questions about your PDF")

    if question := st.chat_input("Ask a question..."):
        with st.spinner("Thinking..."):
            # Answer
            result = answer_question(st.session_state.collection, question, top_k=3)

        # Display answer
        st.write("**Answer:**")
        st.write(result["answer"])

        # Show retrieved chunks with expandable sections
        with st.expander(f"Retrieved sources ({len(result['retrieved_chunks'])} chunks)"):
            for i, chunk in enumerate(result["retrieved_chunks"]):
                st.write(f"**Page {chunk['page']}** (relevance: {1 - chunk['distance']:.3f})")
                st.code(chunk['text'][:300] + "...")
else:
    st.info("Upload a PDF to get started")
```

Run it:
```bash
streamlit run app.py
```

Upload a PDF, ask questions, see answers with citations.

## Complete Working RAG System

Here's the full `qa_system.py`:

```python
import chromadb
from openai import OpenAI
from pdf_processor import extract_text_with_pages, chunk_text
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()

def build_knowledge_base(pdf_path, chunk_size=500, overlap=50):
    """Extract, chunk, and store PDF"""
    chroma_client = chromadb.Client()
    collection = chroma_client.get_or_create_collection(name="pdf_qa")

    pages = extract_text_with_pages(pdf_path)
    chunk_count = 0

    for page in pages:
        chunks = chunk_text(page["text"], chunk_size=chunk_size, overlap=overlap)
        for chunk in chunks:
            if len(chunk.strip()) < 10:
                continue
            collection.add(
                ids=[f"chunk_{chunk_count}"],
                documents=[chunk],
                metadatas=[{"page": page["page"]}]
            )
            chunk_count += 1

    return chroma_client, collection

def retrieve_relevant_chunks(collection, query, top_k=5):
    """Get top-k relevant chunks"""
    results = collection.query(query_texts=[query], n_results=top_k)

    retrieved = []
    for i in range(len(results["ids"][0])):
        retrieved.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "page": results["metadatas"][0][i]["page"],
            "distance": results["distances"][0][i]
        })
    return retrieved

def answer_question(collection, question, top_k=5):
    """Answer question using RAG"""
    chunks = retrieve_relevant_chunks(collection, question, top_k=top_k)

    context = "\n\n".join([
        f"[Page {c['page']}] {c['text']}"
        for c in chunks
    ])

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """You are a helpful assistant. Answer based on provided context.
If the answer isn't in the context, say "I cannot find this information in the document."
Always cite page numbers."""
            },
            {
                "role": "user",
                "content": f"""Context:
{context}

Question: {question}"""
            }
        ],
        temperature=0.7
    )

    return {
        "question": question,
        "answer": response.choices[0].message.content,
        "retrieved_chunks": chunks
    }

if __name__ == "__main__":
    # Example usage
    _, collection = build_knowledge_base("sample.pdf")
    result = answer_question(collection, "What is the main topic?")
    print(f"Q: {result['question']}")
    print(f"A: {result['answer']}")
```

## GitHub Setup

README:

```markdown
# Week 8: PDF Q&A with RAG

## Quick Start
```bash
# CLI
python cli.py "sample.pdf" "What is this about?"

# Web UI
streamlit run app.py
```

## What is RAG?
Retrieval-Augmented Generation:
1. Extract chunks from PDF
2. Embed chunks into vectors
3. Find relevant chunks for query
4. Feed chunks to LLM as context
5. LLM answers based on context

## Key Points
- ChromaDB stores vectors automatically
- Chunk overlap prevents cutting ideas
- LLM cites sources (with page numbers)
- Handles "I don't know" cases
- Scales to 100K+ documents with proper indexing

## Test Cases
- Answerable questions: work well
- Unanswerable questions: sometimes hallucinate
- Long questions: need larger context windows
- Multiple PDFs: add to same collection
```

## What You'll Understand After This Week

- How to extract and chunk documents
- The complete RAG pipeline
- Vector database fundamentals (ChromaDB)
- Retrieval quality and chunk size tradeoffs
- Grounding LLM answers in real documents
- Source attribution and citations
- Handling unanswerable questions (and failures)
- Real-world limitations of RAG systems

## Common Mistakes

1. **Poor chunking strategy** — If you split at fixed 500-char boundaries, you cut sentences in half. Use overlap. Better: respect sentence/paragraph boundaries.

2. **No metadata** — Always preserve page numbers, document source, timestamps. When your answer is wrong, you need to know which chunk was used.

3. **Forgetting the LLM can hallucinate** — Even with perfect retrieval, the LLM might make things up if asked about ambiguous things. Always ask for citations.

4. **Treating RAG as perfect** — It's not. Your question might not match any chunks. Retrieved chunks might be irrelevant. The LLM might misunderstand. Test with real use cases and document failures.

5. **ChromaDB for production** — ChromaDB is great for learning. For production, use Pinecone, Weaviate, or Milvus (handles 1M+ vectors, distributed, fast).
