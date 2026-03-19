# Week 7: Embeddings + Semantic Search

## Topic
Convert text into vectors, search by meaning instead of keywords — the foundation for RAG systems.

## Why This Week?
Keyword search is dumb. "machine learning" doesn't match "neural networks" even though they're related. This week you learn embeddings: a way to represent text as vectors where similar meaning = similar vectors. This is how every AI search engine works. This is how retrieval works in RAG.

## Theory (1 hour)

1. **An Intuitive Introduction to Text Embeddings** (Stack Overflow): https://stackoverflow.blog/2023/11/09/an-intuitive-introduction-to-text-embeddings/
   - High-level: text → number vector where similar text = similar vectors
   - Models like Word2Vec, GloVe, transformers

2. **HuggingFace Getting Started with Embeddings**: https://huggingface.co/blog/getting-started-with-embeddings
   - Focus on sentence-transformers
   - How to load a model, embed text, compute similarity

3. **OpenAI Embeddings Guide**: https://platform.openai.com/docs/guides/embeddings
   - API-based embeddings
   - When to use API vs local models

4. **Key Concepts**:
   - Embeddings are vectors (lists of numbers)
   - Similar text has similar vectors (cosine similarity)
   - Dimensionality: MiniLM = 384 dimensions, OpenAI = 1536 dimensions
   - Fast search: use cosine similarity or nearest neighbor algorithms

## Library Setup

```bash
mkdir week-07-semantic-search
cd week-07-semantic-search
python -m venv venv
source venv/bin/activate

pip install sentence-transformers numpy scikit-learn scikit-tsne matplotlib
```

## Project: Semantic Search Engine for Your Notes

You're building a search tool. By the end:
- Embed text using sentence-transformers
- Search by meaning (not keywords)
- Compute cosine similarity from scratch
- Visualize embeddings in 2D
- Compare models for speed vs quality
- Load your real notes and search them
- See why semantic search is magic

### Step 1: Install and load the MiniLM model

Create `embeddings_basic.py`:

```python
from sentence_transformers import SentenceTransformer
import numpy as np

# Load the model (downloads on first run)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Embed a single sentence
sentence = "The cat sat on the mat"
embedding = model.encode(sentence)

print(f"Embedding shape: {embedding.shape}")
print(f"First 10 dimensions: {embedding[:10]}")
print(f"Vector is a {len(embedding)}-dimensional vector")
```

Run it:
```bash
python embeddings_basic.py
```

Output:
```
Embedding shape: (384,)
First 10 dimensions: [ 0.01234 -0.05678 ... ]
Vector is a 384-dimensional vector
```

Each sentence is now a 384-dimensional vector.

### Step 2: Embed sample sentences and inspect

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "How do machines learn?",
    "Neural networks process data",
    "I like pizza",
    "Deep learning models",
    "The weather is sunny",
    "AI systems use vectors"
]

# Embed all sentences
embeddings = model.encode(sentences)

print(f"Shape: {embeddings.shape}")  # (6, 384)
print(f"Sentence 0: {sentences[0]}")
print(f"Embedding 0: {embeddings[0]}")
```

Shape is (6, 384) — 6 sentences, each 384 dimensions.

### Step 3: Implement cosine similarity from scratch

```python
import numpy as np

def cosine_similarity(vec1, vec2):
    """
    Cosine similarity between two vectors.
    Formula: cos(theta) = (A . B) / (||A|| * ||B||)
    """
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2)

# Test it
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

query = "machine learning"
compare_to = [
    "neural networks",
    "pizza is good",
    "deep learning",
    "weather today",
    "AI models"
]

query_emb = model.encode(query)
compare_embs = model.encode(compare_to)

print(f"Query: '{query}'")
print()

for sentence, emb in zip(compare_to, compare_embs):
    sim = cosine_similarity(query_emb, emb)
    print(f"{sentence:30} | similarity: {sim:.4f}")
```

Output:
```
Query: 'machine learning'

neural networks                | similarity: 0.8234
pizza is good                  | similarity: 0.1203
deep learning                  | similarity: 0.8912
weather today                  | similarity: 0.0543
AI models                       | similarity: 0.7654
```

Magic! The model understands that "machine learning" is similar to "neural networks" and "deep learning", but not to "pizza" or "weather".

### Step 4: Build a semantic search function

```python
from sentence_transformers import SentenceTransformer
import numpy as np

class SemanticSearch:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.documents = []
        self.embeddings = None

    def add_documents(self, documents):
        """Add documents to search index"""
        self.documents = documents
        self.embeddings = self.model.encode(documents, convert_to_numpy=True)

    def search(self, query, top_k=5):
        """Search and return top-k most similar documents"""
        query_emb = self.model.encode(query, convert_to_numpy=True)

        # Compute cosine similarity with all documents
        similarities = np.dot(self.embeddings, query_emb) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_emb)
        )

        # Get top-k
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = [
            {
                "document": self.documents[idx],
                "score": similarities[idx]
            }
            for idx in top_indices
        ]
        return results

# Test it
if __name__ == "__main__":
    search_engine = SemanticSearch()

    documents = [
        "Python is a great programming language",
        "Machine learning models use neural networks",
        "Deep learning requires GPUs",
        "I like to cook pizza on weekends",
        "Linear regression is a simple ML algorithm",
        "Neural networks are inspired by the brain",
        "Coffee is my favorite beverage"
    ]

    search_engine.add_documents(documents)

    # Test searches
    queries = [
        "how do machines learn?",
        "what can I cook?",
        "programming languages"
    ]

    for query in queries:
        print(f"\nQuery: '{query}'")
        print("-" * 50)
        results = search_engine.search(query, top_k=3)
        for i, result in enumerate(results, 1):
            print(f"{i}. [{result['score']:.3f}] {result['document']}")
```

Output:
```
Query: 'how do machines learn?'
--------------------------------------------------
1. [0.821] Machine learning models use neural networks
2. [0.802] Neural networks are inspired by the brain
3. [0.756] Deep learning requires GPUs

Query: 'what can I cook?'
--------------------------------------------------
1. [0.734] I like to cook pizza on weekends
2. [0.203] Coffee is my favorite beverage
3. [0.189] Python is a great programming language
```

Perfect. It understands meaning, not just keywords.

### Step 5: Load your real notes and search them

```python
import os
from pathlib import Path
from semantic_search import SemanticSearch

def load_markdown_files(folder_path):
    """Load all .md or .txt files from a folder"""
    documents = []
    files = []

    for ext in ["*.md", "*.txt"]:
        for file_path in Path(folder_path).glob(ext):
            with open(file_path, "r") as f:
                content = f.read()
                documents.append(content)
                files.append(file_path.name)

    return documents, files

# Usage
if __name__ == "__main__":
    # Load your notes
    docs, filenames = load_markdown_files("./notes")

    if not docs:
        print("No files found in ./notes")
    else:
        search_engine = SemanticSearch()
        search_engine.add_documents(docs)

        # Search
        query = "How do I debug Python errors?"
        results = search_engine.search(query, top_k=3)

        print(f"Query: '{query}'")
        print("-" * 50)
        for i, result in enumerate(results, 1):
            print(f"{i}. Score: {result['score']:.3f}")
            print(f"   {result['document'][:100]}...")
            print()
```

### Step 6: Visualize embeddings with t-SNE

```python
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

def visualize_embeddings(documents, model_name="all-MiniLM-L6-v2"):
    """Embed documents and visualize in 2D"""

    model = SentenceTransformer(model_name)
    embeddings = model.encode(documents)

    # Reduce to 2D with t-SNE
    print("Computing t-SNE (this takes a minute)...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=5)
    embeddings_2d = tsne.fit_transform(embeddings)

    # Plot
    plt.figure(figsize=(12, 8))
    colors = ["red", "blue", "green", "orange", "purple", "brown", "pink"]

    for i, (x, y) in enumerate(embeddings_2d):
        color = colors[i % len(colors)]
        label = documents[i][:30]  # First 30 chars
        plt.scatter(x, y, s=100, c=color, alpha=0.6)
        plt.annotate(label, (x, y), fontsize=8, alpha=0.7)

    plt.title("Document Embeddings (t-SNE)")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.tight_layout()
    plt.savefig("embeddings_visualization.png", dpi=100)
    print("Saved to embeddings_visualization.png")
    plt.show()

# Test
if __name__ == "__main__":
    documents = [
        "Python is a programming language",
        "Java is used for building applications",
        "Machine learning requires data",
        "Neural networks are powerful",
        "I love cooking pasta",
        "Baking bread is an art"
    ]

    visualize_embeddings(documents)
```

Run it. You'll see clusters form: programming languages cluster together, cooking documents cluster together. This is the power of semantic embeddings.

### Step 7: Compare models (speed vs quality)

```python
from sentence_transformers import SentenceTransformer
import time

def benchmark_model(model_name, sentences):
    """Benchmark a model: speed and memory"""
    print(f"\nBenchmarking: {model_name}")
    print("-" * 50)

    model = SentenceTransformer(model_name)

    # Measure speed
    start = time.time()
    embeddings = model.encode(sentences)
    elapsed = time.time() - start

    print(f"Embedding {len(sentences)} sentences took {elapsed:.3f}s")
    print(f"Speed: {len(sentences) / elapsed:.0f} sentences/sec")
    print(f"Embedding dimension: {embeddings.shape[1]}")

    return elapsed, embeddings.shape[1]

# Test different models
if __name__ == "__main__":
    sentences = [f"Sentence number {i}" for i in range(100)]

    models = [
        "all-MiniLM-L6-v2",      # Fast, small
        "all-mpnet-base-v2",     # Slow, better quality
        "all-roberta-large-v1"   # Very slow, best quality
    ]

    results = {}
    for model_name in models:
        try:
            speed, dim = benchmark_model(model_name, sentences)
            results[model_name] = {"speed": speed, "dim": dim}
        except Exception as e:
            print(f"Error: {e}")

    print("\n\nSummary")
    print("-" * 50)
    for model, stats in results.items():
        print(f"{model:30} | Speed: {stats['speed']:.3f}s | Dims: {stats['dim']}")
```

Typical results:
- MiniLM: fast (10+ sentences/sec), 384 dims
- mpnet: slower (2-3 sentences/sec), 768 dims, better quality
- RoBERTa: slowest (1-2 sentences/sec), 1024 dims, best quality

Trade-offs: speed vs quality. For most use cases, MiniLM is good enough.

### Step 8: Wrap in a CLI

Create `cli.py`:

```python
import argparse
from semantic_search import SemanticSearch
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Semantic search CLI")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--docs-folder", default="./notes", help="Folder with documents")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results")
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="Embedding model")

    args = parser.parse_args()

    # Load documents
    documents = []
    for ext in ["*.md", "*.txt"]:
        for file_path in Path(args.docs_folder).glob(ext):
            with open(file_path, "r") as f:
                documents.append(f.read())

    if not documents:
        print(f"No documents found in {args.docs_folder}")
        return

    # Search
    search = SemanticSearch(args.model)
    search.add_documents(documents)
    results = search.search(args.query, top_k=args.top_k)

    # Display results
    print(f"\nQuery: '{args.query}'")
    print("=" * 60)
    for i, result in enumerate(results, 1):
        print(f"\n{i}. Score: {result['score']:.3f}")
        content = result['document'][:200]
        print(f"   {content}...")

if __name__ == "__main__":
    main()
```

Usage:
```bash
python cli.py "how do transformers work"
python cli.py "recipes for dinner" --top-k 3
python cli.py "debugging tips" --model all-mpnet-base-v2
```

## GitHub Setup

README:

```markdown
# Week 7: Semantic Search

## Quick Start
```bash
python cli.py "your search query"
```

## Examples

**Load your notes:**
```python
from semantic_search import SemanticSearch
search = SemanticSearch()
search.add_documents(["note 1", "note 2", "note 3"])
results = search.search("query", top_k=5)
```

**Compare models:**
```bash
python benchmark.py
```

**Visualize:**
```bash
python visualize.py
```

## Key Learnings
- Text → vectors (embeddings)
- Similar meaning = similar vectors
- Cosine similarity measures relatedness
- t-SNE visualizes high-dimensional space
- Trade-offs: speed vs quality
```

## What You'll Understand After This Week

- How embeddings work (conceptually and mathematically)
- Cosine similarity and why it works
- How to use pre-trained embedding models
- The difference between keyword search and semantic search
- Model comparison (speed vs quality)
- Visualization of high-dimensional embeddings
- Why embeddings are the foundation for RAG systems

## Common Mistakes

1. **Using raw dot product instead of cosine similarity** — Dot product depends on vector magnitude. Cosine similarity is normalized and doesn't. Always use cosine for text.

2. **Comparing embeddings from different models** — OpenAI embeddings (1536 dims) are incompatible with MiniLM (384 dims). Pick a model and stick with it.

3. **Indexing large document sets naively** — If you have 1M documents, comparing all of them to a query is slow. Use FAISS or similar for approximate nearest neighbor search (Week 8).

4. **Not understanding t-SNE limitations** — t-SNE is for visualization, not for actual similarity. Two clusters that look far apart in 2D might be close in high-dimensional space. Always use actual cosine similarity for search.
