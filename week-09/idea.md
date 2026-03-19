# Week 9: RAG with LangChain — The Industry Standard

**Objective:** Master LangChain for building production RAG pipelines with source tracking and multi-document support.

**Time Estimate:** 10 hours

## Theory (1 hour)

LangChain abstracts away boilerplate for:
- Document loading from 100+ formats (PDF, markdown, CSV, web pages, databases)
- Text splitting strategies (recursive, semantic, token-aware)
- Vector store integrations (ChromaDB, Qdrant, Pinecone, Weaviate)
- RAG chain orchestration (retrieval + LLM generation in one object)

**Essential Reading:**
- LangChain RAG Tutorial: https://python.langchain.com/docs/tutorials/rag/
- Text Splitters Concepts: https://python.langchain.com/docs/concepts/text_splitters/
- LlamaIndex Starter: https://developers.llamaindex.ai/python/framework/getting_started/starter_example/

**Key Concept:** Unlike Week 8's manual RAG, LangChain handles retriever creation, prompt formatting, and chain orchestration automatically.

---

## Library Setup

```bash
pip install langchain langchain-openai langchain-community python-dotenv
pip install chromadb pymupdf pypdf markdown
pip install streamlit  # For UI
```

Create `.env`:
```
OPENAI_API_KEY=sk-...
```

---

## Project: Multi-Document Q&A with Source Citations

You'll build a system that loads 5+ document types, stores them in ChromaDB, and answers questions with exact source attribution.

### Step 1: Load and inspect a PDF

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

print(f"Total pages: {len(documents)}")
print(f"First page content:\n{documents[0].page_content[:500]}")
print(f"Metadata: {documents[0].metadata}")

# Check document structure
for i, doc in enumerate(documents[:3]):
    print(f"--- Page {i} ({len(doc.page_content)} chars) ---")
    print(doc.metadata)
```

**Why:** You need to see what PyPDFLoader extracts — metadata includes page numbers critical for citations.

### Step 2: Split documents with overlap

```python
# Recursive splitting: preserves semantic boundaries (paragraphs, sentences)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]
)

chunks = splitter.split_documents(documents)

print(f"Total chunks: {len(chunks)}")
print(f"Chunk 0:\n{chunks[0].page_content}")
print(f"Chunk 0 metadata: {chunks[0].metadata}")

# Verify overlap
if len(chunks) > 1:
    last_200_of_chunk0 = chunks[0].page_content[-200:]
    first_200_of_chunk1 = chunks[1].page_content[:200]
    overlap = len(set(last_200_of_chunk0) & set(first_200_of_chunk1)) > 0
    print(f"Overlap detected: {overlap}")
```

**Why:** Overlap (200 chars) prevents losing context at chunk boundaries. Recursive splitting preserves semantic meaning.

### Step 3: Store in ChromaDB via LangChain

```python
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# Initialize embeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Create vector store (persists to ./chroma_db)
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print(f"Stored {vectorstore._collection.count()} vectors in ChromaDB")

# Test retrieval
query = "What are the main topics covered?"
results = vectorstore.similarity_search(query, k=3)

for i, result in enumerate(results):
    print(f"\n--- Result {i} ---")
    print(f"Content: {result.page_content[:300]}...")
    print(f"Source: {result.metadata.get('source', 'unknown')}")
    print(f"Page: {result.metadata.get('page', 'unknown')}")
```

**Why:** LangChain's `from_documents()` handles embedding + storage. Metadata (source, page) flows through automatically.

### Step 4: Create a retrieval chain with source documents

```python
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Create chain: retriever + LLM + prompt
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True,
    verbose=True
)

# Query with source tracking
query = "What are the key findings?"
result = qa_chain.invoke({"query": query})

print(f"Answer: {result['result']}")
print(f"\nSources ({len(result['source_documents'])} documents):")
for doc in result['source_documents']:
    print(f"  - {doc.metadata['source']} (page {doc.metadata.get('page', '?')})")
```

**Why:** `return_source_documents=True` gives you what to cite. `chain_type="stuff"` concatenates context (vs map-reduce for large docs).

### Step 5: Load multiple document types

```python
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, CSVLoader, UnstructuredMarkdownLoader
)
import os
from pathlib import Path

documents = []

# Load PDFs
for pdf in Path("./data").glob("*.pdf"):
    loader = PyPDFLoader(str(pdf))
    documents.extend(loader.load())

# Load markdown
for md in Path("./data").glob("*.md"):
    loader = UnstructuredMarkdownLoader(str(md))
    documents.extend(loader.load())

# Load text files
for txt in Path("./data").glob("*.txt"):
    loader = TextLoader(str(txt))
    documents.extend(loader.load())

# Load CSV
if Path("./data/data.csv").exists():
    loader = CSVLoader("./data/data.csv")
    documents.extend(loader.load())

print(f"Loaded {len(documents)} documents from mixed sources")

# Re-index
chunks = splitter.split_documents(documents)
vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory="./chroma_db")
```

**Why:** Real RAG systems need flexibility. Each loader automatically sets metadata (filename, type).

### Step 6: Add source citations with filename and page number

```python
from langchain.prompts import PromptTemplate

# Custom prompt that forces detailed citations
prompt_template = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Always cite the source document and page number.

Context:
{context}

Question: {question}

Answer (with citations):"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# Rebuild chain with custom prompt
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True,
    chain_type_kwargs={"prompt": PROMPT},
    verbose=True
)

result = qa_chain.invoke({"query": "What is the main topic?"})

# Format citations manually
print("ANSWER:")
print(result['result'])
print("\nSOURCES:")
for doc in result['source_documents']:
    source = doc.metadata.get('source', 'unknown').split('/')[-1]
    page = doc.metadata.get('page', '?')
    print(f"  [{source} - Page {page}]")
```

**Why:** Explicit citation prompting + metadata extraction gives production-quality citations.

### Step 7: Build Streamlit UI with file upload and expandable sources

```python
# app.py
import streamlit as st
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

st.title("📚 Multi-Document Q&A")

# Sidebar: upload files
uploaded_files = st.sidebar.file_uploader(
    "Upload documents (PDF, TXT, MD)",
    accept_multiple_files=True,
    type=["pdf", "txt", "md"]
)

if uploaded_files:
    if st.sidebar.button("Index Documents"):
        # Save uploaded files
        for file in uploaded_files:
            with open(f"./data/{file.name}", "wb") as f:
                f.write(file.getbuffer())

        st.sidebar.success(f"Indexed {len(uploaded_files)} files!")

# Main: Q&A interface
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=OpenAIEmbeddings()
)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True
)

query = st.text_input("Ask a question:")

if query:
    result = qa_chain.invoke({"query": query})

    st.write("### Answer")
    st.write(result['result'])

    # Expandable sources
    with st.expander(f"📄 Sources ({len(result['source_documents'])} documents)"):
        for i, doc in enumerate(result['source_documents']):
            source = doc.metadata.get('source', 'unknown').split('/')[-1]
            page = doc.metadata.get('page', '?')
            st.write(f"**{source} (Page {page})**")
            st.write(doc.page_content[:500] + "...")
```

Run: `streamlit run app.py`

**Why:** Expandable sources let users verify answers without cluttering the interface.

### Step 8: Test with questions spanning multiple documents

```python
# test_qa.py
test_queries = [
    "Compare the approaches in document A and document B",
    "What percentages are mentioned across all documents?",
    "Summarize findings from at least 3 different sources",
    "Are there contradictions between sources?",
]

results = []
for query in test_queries:
    result = qa_chain.invoke({"query": query})
    results.append({
        "query": query,
        "answer": result['result'],
        "source_count": len(result['source_documents']),
        "sources": [doc.metadata.get('source') for doc in result['source_documents']]
    })

# Analyze coverage
print("Query Coverage Analysis:")
for r in results:
    print(f"\n❓ {r['query']}")
    print(f"  ✅ Used {r['source_count']} sources: {r['sources']}")
    print(f"  📝 Answer: {r['answer'][:200]}...")

# Check for hallucinations
print("\n\nManual verification needed:")
for r in results:
    print(f"  - Does answer match sources for: {r['query'][:50]}?")
```

**Why:** Multi-document questions reveal hallucinations and verify the chain properly integrates context.

---

## What You'll Understand After This Week

- How LangChain abstracts retriever, splitter, and chain logistics
- Why document metadata (source, page) must flow through the entire pipeline
- The difference between `chain_type="stuff"` (concatenate) vs alternatives for large contexts
- How to build production RAG without reinventing loaders and embeddings
- Why citations require both custom prompts AND metadata extraction

---

## Common Mistakes

1. **Forgetting chunk overlap** — Chunks at boundaries lose context. Use overlap=200 minimum.
2. **Losing metadata** — If loaders don't extract source/page, you can't cite. Check `doc.metadata` at every step.
3. **Wrong embedding model** — `text-embedding-3-small` is fast/cheap; use `text-embedding-3-large` for semantic precision but higher cost.
4. **No retrieval validation** — Always test `vectorstore.similarity_search()` to ensure the retriever finds relevant chunks.

---

## GitHub Setup

```bash
cd ~/projects
mkdir week-09-langchain-rag && cd week-09-langchain-rag
git init
git add .
git commit -m "Week 9: RAG with LangChain - multi-document Q&A with citations"
git remote add origin https://github.com/YOUR_USERNAME/week-09-langchain-rag.git
git push -u origin main
```

**Push your:**
- `app.py` (Streamlit app)
- `test_qa.py` (test harness)
- `.env.example` (no secrets)
- `data/` (sample PDFs/markdown)
- `README.md` (setup instructions)
