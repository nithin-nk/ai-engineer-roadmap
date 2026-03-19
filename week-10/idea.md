# Week 10: Advanced RAG — Evaluate and Improve

**Objective:** Build systematic RAG evaluation, identify failures, and implement reranking, query rewriting, and hallucination guards.

**Time Estimate:** 10 hours

## Theory (1 hour)

Most RAG systems are evaluated by intuition ("the answers look good"). Production systems need:
- **Evaluation Metrics:** RAGAS (faithfulness, answer relevancy, context recall) using LLM-as-judge
- **Failure Analysis:** Which questions fail? Why? (bad retrieval vs bad generation)
- **Reranking:** Retrieve 10 candidates, rerank with a cross-encoder to keep only the best 3
- **Query Rewriting:** Rephrase ambiguous user queries to improve retrieval
- **Hallucination Blocking:** Refuse to answer if no relevant context exists

**Essential Reading:**
- RAGAS Framework: https://docs.ragas.io/
- Cohere Reranking: https://docs.cohere.com/docs/reranking-with-cohere
- Pinecone RAG Retrieval Quality: https://www.pinecone.io/learn/retrieval-augmented-generation/

**Key Insight:** You can't improve what you don't measure. A 5-point improvement in retrieval accuracy compounds.

---

## Library Setup

```bash
pip install ragas sentence-transformers torch
pip install cohere-python  # For reranking (optional)
pip install langchain langchain-openai langchain-community
pip install pandas matplotlib
```

---

## Project: Evaluate Week 9 RAG and Improve It Systematically

You'll create a golden test set, baseline your system, implement improvements, and measure gains.

### Step 1: Create a golden test set (20 question-answer pairs)

```python
# golden_dataset.py
import json

# Mix difficulty levels and question types
test_set = [
    # Easy (factual, direct answer in context)
    {
        "question": "What is the title of the main document?",
        "ground_truth": "Expected exact answer",
        "difficulty": "easy"
    },
    # Hard (multi-hop, requires combining info from 2+ chunks)
    {
        "question": "How do the findings in Section 2 contradict the claims in Appendix A?",
        "ground_truth": "Expected synthesized answer",
        "difficulty": "hard"
    },
    # Unanswerable (should return "I don't know")
    {
        "question": "What is the author's favorite color?",
        "ground_truth": "I don't know / Not mentioned in the documents",
        "difficulty": "unanswerable"
    },
    # Adversarial (answer should avoid common hallucinations)
    {
        "question": "What specific date is mentioned for the launch event?",
        "ground_truth": "Exact date or 'No specific date mentioned'",
        "difficulty": "adversarial"
    },
]

# Expand to 20+ pairs from your actual documents
with open("golden_dataset.json", "w") as f:
    json.dump(test_set, f, indent=2)

print(f"Created golden dataset with {len(test_set)} test cases")
```

**Why:** A golden dataset is your source of truth for measuring improvement. Mix difficulties to catch different failure modes.

### Step 2: Baseline your Week 9 RAG system

```python
# baseline_eval.py
import json
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

# Load golden dataset
with open("golden_dataset.json") as f:
    test_cases = json.load(f)

# Initialize RAG from Week 9
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=OpenAIEmbeddings()
)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True,
    verbose=False
)

# Run baseline
results = []
for test_case in test_cases:
    result = qa_chain.invoke({"query": test_case["question"]})
    results.append({
        "question": test_case["question"],
        "ground_truth": test_case["ground_truth"],
        "predicted_answer": result['result'],
        "retrieved_contexts": [doc.page_content for doc in result['source_documents']],
        "source_count": len(result['source_documents']),
        "difficulty": test_case.get("difficulty", "unknown")
    })

# Save results
with open("baseline_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"Baseline evaluation complete. Results saved to baseline_results.json")
print(f"\nSample results:")
for r in results[:3]:
    print(f"\n❓ {r['question']}")
    print(f"  Ground Truth: {r['ground_truth'][:100]}")
    print(f"  Predicted: {r['predicted_answer'][:100]}")
    print(f"  Sources: {r['source_count']}")
```

**Why:** Baseline captures the current state. You'll measure against this after improvements.

### Step 3: Evaluate with RAGAS (faithfulness, answer relevancy, context recall)

```python
# ragas_eval.py
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall
from datasets import Dataset
import json

# Load your baseline results
with open("baseline_results.json") as f:
    baseline = json.load(f)

# Convert to RAGAS format
ragas_data = {
    "question": [r["question"] for r in baseline],
    "answer": [r["predicted_answer"] for r in baseline],
    "contexts": [r["retrieved_contexts"] for r in baseline],
    "ground_truth": [r["ground_truth"] for r in baseline]
}

dataset = Dataset.from_dict(ragas_data)

# Run evaluation (requires OpenAI API calls)
results = evaluate(
    dataset=dataset,
    metrics=[faithfulness, answer_relevancy, context_recall]
)

print("RAGAS Evaluation Results:")
print(results)

# Save results
results.to_csv("ragas_baseline_scores.csv")

# Breakdown by difficulty
print("\n\nScores by Difficulty:")
for difficulty in ["easy", "hard", "unanswerable", "adversarial"]:
    subset = [r for r in baseline if r["difficulty"] == difficulty]
    print(f"\n{difficulty.upper()}: {len(subset)} questions")
    # Calculate average scores for this subset
```

**Why:** RAGAS provides standardized metrics. Faithfulness catches hallucinations. Answer relevancy catches off-topic answers. Context recall shows if retrieval is working.

### Step 4: Identify failures — analyze which questions failed and why

```python
# failure_analysis.py
import json

with open("baseline_results.json") as f:
    results = json.load(f)
with open("ragas_baseline_scores.csv") as f:
    scores = f.readlines()

failures = []

for i, result in enumerate(results):
    question = result["question"]
    predicted = result["predicted_answer"]
    ground_truth = result["ground_truth"]

    # Simple failure detection (in production, use RAGAS scores)
    answer_too_short = len(predicted) < 10
    says_dont_know = "don't know" in predicted.lower() and "should know" in ground_truth

    # Failure: didn't retrieve relevant context
    if len(result["retrieved_contexts"]) == 0 or all(
        len(ctx) < 50 for ctx in result["retrieved_contexts"]
    ):
        failures.append({
            "failure_type": "POOR_RETRIEVAL",
            "question": question,
            "predicted": predicted,
            "contexts_retrieved": len(result["retrieved_contexts"])
        })
    # Failure: hallucinated despite good retrieval
    elif answer_too_short and len(result["retrieved_contexts"]) > 0:
        failures.append({
            "failure_type": "INCOMPLETE_ANSWER",
            "question": question,
            "predicted": predicted,
            "ground_truth": ground_truth
        })
    # Failure: refused to answer when it should
    elif says_dont_know and ground_truth not in ["I don't know", "Not mentioned"]:
        failures.append({
            "failure_type": "OVERLY_CAUTIOUS",
            "question": question,
            "predicted": predicted,
            "ground_truth": ground_truth
        })

print(f"Found {len(failures)} failure modes:\n")

failure_types = {}
for failure in failures:
    ftype = failure["failure_type"]
    failure_types[ftype] = failure_types.get(ftype, 0) + 1

for ftype, count in sorted(failure_types.items(), key=lambda x: x[1], reverse=True):
    print(f"  {ftype}: {count}")

# Print top failures to fix
print("\n\nTop failures to fix:")
for failure in failures[:5]:
    print(f"\n  [{failure['failure_type']}] {failure['question'][:60]}")
    print(f"    Predicted: {failure['predicted'][:100]}")
```

**Why:** Categorizing failures (retrieval vs generation) guides which fix to apply.

### Step 5: Add a cross-encoder reranker (retrieve 10, rerank to 3)

```python
# reranking.py
from sentence_transformers import CrossEncoder
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# Load base vectorstore
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=OpenAIEmbeddings()
)

# Initialize cross-encoder (reranker)
# This model: given (query, document), scores relevance 0-1
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-12-v2')

def retrieve_and_rerank(query, k_initial=10, k_final=3):
    """Retrieve top-10, rerank to top-3"""

    # Step 1: Dense retrieval (fast, broad)
    candidates = vectorstore.similarity_search(query, k=k_initial)

    # Step 2: Rerank with cross-encoder (slow, precise)
    texts = [doc.page_content for doc in candidates]

    # Cross-encoder expects list of (query, passage) pairs
    pairs = [[query, text] for text in texts]
    rerank_scores = reranker.predict(pairs)

    # Sort by score
    ranked_with_scores = sorted(
        zip(candidates, rerank_scores),
        key=lambda x: x[1],
        reverse=True
    )

    # Return top-k
    final_docs = [doc for doc, score in ranked_with_scores[:k_final]]
    final_scores = [score for doc, score in ranked_with_scores[:k_final]]

    return final_docs, final_scores

# Test reranking
test_query = "What is the main finding?"
docs, scores = retrieve_and_rerank(test_query)

print(f"Reranked {len(docs)} documents for: '{test_query}'")
for i, (doc, score) in enumerate(zip(docs, scores)):
    print(f"\n  {i+1}. Score: {score:.3f}")
    print(f"     {doc.page_content[:200]}...")
```

**Why:** Cross-encoders are 100x slower than bi-encoders but far more accurate. Retrieve 10 broad, rerank to 3 precise.

### Step 6: Add query rewriting for better retrieval

```python
# query_rewriting.py
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Rewrite prompt: clarify ambiguous queries
rewrite_prompt = PromptTemplate(
    input_variables=["question"],
    template="""You are an expert query optimizer.
    Rewrite the following user question to be clearer and more specific for semantic search.
    Keep it under 15 words. Only output the rewritten question, nothing else.

    Original: {question}
    Rewritten:"""
)

def rewrite_query(user_question):
    """Rewrite ambiguous query for better retrieval"""
    rewritten = llm.predict_values(
        rewrite_prompt.format(question=user_question)
    )["text"].strip()
    return rewritten

# Test on ambiguous queries
ambiguous = [
    "What are they talking about?",  # Vague pronoun
    "How much?",  # Incomplete
    "Tell me stuff",  # Too broad
]

print("Query Rewriting Examples:")
for q in ambiguous:
    rewritten = rewrite_query(q)
    print(f"\n  Original:   '{q}'")
    print(f"  Rewritten:  '{rewritten}'")
```

**Why:** Users ask vague questions. Rewriting clarifies intent before retrieval.

### Step 7: Add hallucination guard — refuse if no context

```python
# hallucination_guard.py
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Guard prompt: check if answer is grounded
guard_prompt = PromptTemplate(
    input_variables=["answer", "context"],
    template="""Given the provided context, is the following answer grounded in the context?
    Answer "YES" or "NO" only.

    Context:
    {context}

    Answer: {answer}

    Is this answer grounded in the context? (YES/NO):"""
)

def check_hallucination(answer, contexts):
    """Check if answer is grounded in retrieved contexts"""
    combined_context = "\n---\n".join(contexts)

    check = llm.predict_values(
        guard_prompt.format(answer=answer, context=combined_context)
    )["text"].strip()

    is_grounded = "YES" in check.upper()
    return is_grounded

# Integrate into QA chain
def guarded_qa(query, qa_chain):
    """Run QA with hallucination check"""
    result = qa_chain.invoke({"query": query})

    answer = result['result']
    contexts = [doc.page_content for doc in result['source_documents']]

    is_grounded = check_hallucination(answer, contexts)

    if not is_grounded:
        return {
            "answer": "I don't have enough information to answer this question accurately.",
            "original_answer": answer,
            "grounded": False,
            "reason": "Answer not grounded in retrieved context"
        }

    return {
        "answer": answer,
        "grounded": True
    }

# Test
result = guarded_qa("What is the answer?", qa_chain)
print(f"Grounded: {result['grounded']}")
print(f"Answer: {result['answer']}")
```

**Why:** LLM-as-judge can detect when answers go beyond the context.

### Step 8: Re-run evaluation and compare before/after

```python
# improvement_comparison.py
import json
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall
from datasets import Dataset

# Run improved system on same 20 test cases
improved_results = []

# ... run qa_chain with reranking + query rewriting + hallucination guard ...

improved_data = {
    "question": [r["question"] for r in improved_results],
    "answer": [r["predicted_answer"] for r in improved_results],
    "contexts": [r["retrieved_contexts"] for r in improved_results],
    "ground_truth": [r["ground_truth"] for r in improved_results]
}

improved_dataset = Dataset.from_dict(improved_data)
improved_scores = evaluate(
    dataset=improved_dataset,
    metrics=[faithfulness, answer_relevancy, context_recall]
)

# Compare
print("=" * 60)
print("BASELINE vs IMPROVED COMPARISON")
print("=" * 60)
print(f"\nFaithfulness:      {baseline_faithfulness:.3f} → {improved_scores['faithfulness']:.3f}")
print(f"Answer Relevancy:  {baseline_relevancy:.3f} → {improved_scores['answer_relevancy']:.3f}")
print(f"Context Recall:    {baseline_recall:.3f} → {improved_scores['context_recall']:.3f}")

improvement = {
    "faithfulness": (improved_scores['faithfulness'] - baseline_faithfulness) * 100,
    "answer_relevancy": (improved_scores['answer_relevancy'] - baseline_relevancy) * 100,
    "context_recall": (improved_scores['context_recall'] - baseline_recall) * 100
}

print(f"\n📈 Improvements:")
for metric, pct_change in improvement.items():
    symbol = "✅" if pct_change > 0 else "❌"
    print(f"  {symbol} {metric}: {pct_change:+.1f}%")

with open("improvement_report.json", "w") as f:
    json.dump({
        "baseline": baseline_scores,
        "improved": improved_scores,
        "change_percent": improvement
    }, f, indent=2)
```

**Why:** Systematic before/after measurement proves improvements work.

---

## What You'll Understand After This Week

- How to build a golden evaluation dataset (not just intuition)
- RAGAS metrics and what each one measures
- Failure categorization (retrieval failure vs generation failure)
- Cross-encoder reranking: why it's slower but much more accurate
- Query rewriting as a cheap way to improve retrieval
- Hallucination detection using LLM-as-judge
- How small improvements in retrieval compound to big gains in answer quality

---

## Common Mistakes

1. **Evaluating on live questions without ground truth** — You need `ground_truth` answers. Use domain experts to label 20 representative questions.
2. **Only measuring faithfulness, not relevancy** — An answer can be faithful but not answer the question. Track all three metrics.
3. **Forgetting to rerank when retrieving more** — If you retrieve 10 docs instead of 3, rerank or you'll send bad context to the LLM.
4. **Tuning on test set** — Change prompts/parameters, re-evaluate, but don't overfit. Reserve a holdout set.

---

## GitHub Setup

```bash
cd ~/projects
mkdir week-10-rag-evaluation && cd week-10-rag-evaluation
git init
git add .
git commit -m "Week 10: RAG Evaluation - metrics, reranking, query rewriting, hallucination guards"
git remote add origin https://github.com/YOUR_USERNAME/week-10-rag-evaluation.git
git push -u origin main
```

**Push your:**
- `golden_dataset.json` (test cases)
- `baseline_eval.py` (baseline harness)
- `ragas_eval.py` (metric evaluation)
- `failure_analysis.py` (categorize failures)
- `reranking.py` (cross-encoder integration)
- `query_rewriting.py` (query enhancement)
- `hallucination_guard.py` (grounding check)
- `improvement_comparison.py` (before/after)
- `README.md` (how to run the full pipeline)
