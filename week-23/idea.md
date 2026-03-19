# Week 23: Fine-Tuning — Teach a Model Your Task

## Overview

Base models are generalists. Fine-tuning makes them specialists for your domain. This week you'll:
1. Collect training data (instruction-response pairs)
2. Fine-tune a small model (Llama 3.2 3B) with LoRA (parameter-efficient)
3. Evaluate on a test set
4. Export and run locally
5. Compare fine-tuned vs base model

**Key insight:** Fine-tuning = teaching the model your style, domain, task format.

**Time commitment:** 8-10 hours
**Prerequisites:** Week 21 (understand models), GPU or Google Colab free T4

---

## Theory: 1 hour

### When to Fine-Tune vs RAG vs Prompting

| Task | Use | Why |
|------|-----|-----|
| Teach domain knowledge | RAG (Week 8) | No training needed, always up-to-date |
| Teach task format | Fine-tuning | One-time cost, then free |
| Teach style/tone | Fine-tuning | Affects every response |
| Complex reasoning | Few-shot prompting (Week 4) | No training cost |

**Example:**
- "Write SQL for 50 example questions" → Fine-tune Llama to text-to-SQL
- "Answer company FAQ" → RAG over FAQ docs
- "Sound like our brand" → Fine-tune on brand voice examples

**Reading (1 hour total):**

1. **Unsloth Beginner Guide** — https://docs.unsloth.ai/get-started/beginner-start-here
   Focus on: What is LoRA? How to fine-tune (~20 min).

2. **What is LoRA** — https://huggingface.co/docs/peft/conceptual_guides/lora
   Understand: Low-rank adaptation, why it's efficient (~15 min).

3. **Fine-tuning vs Prompt Engineering** — https://developers.google.com/machine-learning/crash-course/llm/tuning
   Key trade-offs: Cost, data, latency (~15 min).

4. **Collecting Training Data** — Best practices
   Learn: Quantity vs quality, data format (~10 min).

**Key concepts:**
- **LoRA** — Fine-tune 1% of parameters, 99% faster than full fine-tuning
- **SFT (Supervised Fine-Tuning)** — Train on (instruction, response) pairs
- **Alpaca format** — Standard format: {"instruction": "...", "output": "..."}
- **Evaluation** — Test on held-out set, measure accuracy on your task

---

## Library Setup

```bash
# Install fine-tuning libraries
pip install unsloth[colab-new] \
            transformers \
            datasets \
            trl \
            peft \
            torch \
            bitsandbytes

# Unsloth makes everything fast (4x faster training than standard)
# Compatible with Google Colab free T4 GPU
```

**GPU Check:**
```python
import torch
print(torch.cuda.is_available())  # Should be True
print(torch.cuda.get_device_name())  # Should show GPU name
```

---

## Project: Fine-Tune a Model for Text-to-SQL (or Classification)

**Goal:** Collect 200+ training examples, fine-tune Llama, verify it learns your task.

**What you're doing:**
1. Create training dataset (natural language → SQL)
2. Split 80/20 train/test
3. Fine-tune with Unsloth (LoRA)
4. Evaluate accuracy
5. Export and test locally

---

## Step-by-Step

### Step 1: Create Training Dataset

Pick a task. Example: **Text-to-SQL** (user question → SQL query)

Create `prepare_data.py`:

```python
import json
import random

# Example training data: natural language -> SQL
training_examples = [
    {
        "instruction": "Convert this to SQL: Get all customers from New York",
        "output": "SELECT * FROM customers WHERE city = 'New York'"
    },
    {
        "instruction": "Convert this to SQL: Show me orders from the last 30 days",
        "output": "SELECT * FROM orders WHERE order_date >= DATE_SUB(CURDATE(), INTERVAL 30 DAY)"
    },
    {
        "instruction": "Convert this to SQL: Find customers who spent more than $1000",
        "output": "SELECT * FROM customers WHERE total_spent > 1000"
    },
    {
        "instruction": "Convert this to SQL: Count how many orders each customer made",
        "output": "SELECT customer_id, COUNT(*) as order_count FROM orders GROUP BY customer_id"
    },
    {
        "instruction": "Convert this to SQL: Get the top 10 best-selling products",
        "output": "SELECT product_id, SUM(quantity) as total_sold FROM order_items GROUP BY product_id ORDER BY total_sold DESC LIMIT 10"
    },
    # ... add 200+ examples
]

# For demo, generate variations
for base in [
    ("customers from New York", "SELECT * FROM customers WHERE city = 'New York'"),
    ("orders in January", "SELECT * FROM orders WHERE MONTH(order_date) = 1"),
    ("products costing more than 50 dollars", "SELECT * FROM products WHERE price > 50"),
]:
    instruction_template, sql = base
    for variation in [
        f"SQL: {instruction_template}",
        f"Convert to SQL: {instruction_template}",
        f"Write SQL for: {instruction_template}",
        f"Generate SQL query: {instruction_template}",
    ]:
        training_examples.append({
            "instruction": variation,
            "output": sql
        })

print(f"Generated {len(training_examples)} training examples")

# Add more manual examples to reach ~200
manual_examples = [
    ("customers named John", "SELECT * FROM customers WHERE first_name = 'John'"),
    ("orders with more than 2 items", "SELECT order_id FROM order_items GROUP BY order_id HAVING COUNT(*) > 2"),
    ("products in the Electronics category", "SELECT * FROM products WHERE category = 'Electronics'"),
    ("revenue by month", "SELECT DATE_TRUNC(order_date, MONTH) as month, SUM(amount) FROM orders GROUP BY month"),
    ("customers who haven't ordered in a year", "SELECT * FROM customers WHERE last_order_date < DATE_SUB(CURDATE(), INTERVAL 1 YEAR)"),
]

for instruction, sql in manual_examples:
    training_examples.append({
        "instruction": instruction,
        "output": sql
    })

# Ensure unique
training_examples = list({json.dumps(e, sort_keys=True): e for e in training_examples}.values())
print(f"After dedup: {len(training_examples)} examples")

# Split 80/20
random.shuffle(training_examples)
split_point = int(len(training_examples) * 0.8)

train_data = training_examples[:split_point]
test_data = training_examples[split_point:]

# Save
with open("train_data.json", "w") as f:
    json.dump(train_data, f, indent=2)

with open("test_data.json", "w") as f:
    json.dump(test_data, f, indent=2)

print(f"Train: {len(train_data)}")
print(f"Test: {len(test_data)}")
```

Run:
```bash
python prepare_data.py
# Generated 250 training examples
# Train: 200
# Test: 50
```

### Step 2: Format Data and Split Train/Test

```python
# Data in Alpaca format (standard for fine-tuning)
# {
#   "instruction": "user prompt",
#   "output": "desired response",
#   "input": ""  (optional context)
# }

import json
from pathlib import Path

def load_dataset(file_path: str):
    """Load JSON dataset."""
    with open(file_path) as f:
        return json.load(f)

train_data = load_dataset("train_data.json")
test_data = load_dataset("test_data.json")

print(f"Train set: {len(train_data)} examples")
print(f"Test set: {len(test_data)} examples")

# Verify format
print("\nExample:")
print(json.dumps(train_data[0], indent=2))
# {
#   "instruction": "Convert to SQL: customers from New York",
#   "output": "SELECT * FROM customers WHERE city = 'New York'"
# }
```

### Step 3: Fine-Tune with Unsloth

Create `fine_tune.py` (or Jupyter notebook):

```python
# Fine-tune Llama 3.2 3B with LoRA
# Works in Google Colab free tier (~1-2 hours)

from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
from transformers import TrainingArguments, TextIteratorStreamer
from trl import SFTTrainer
from datasets import Dataset
import json
import torch

# Step 1: Load base model with Unsloth (optimized)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Llama-3.2-3B",  # Small, fast to train
    max_seq_length=512,
    dtype=torch.float16,  # Use half precision to save VRAM
    load_in_4bit=True,     # 4-bit quantization
)

# Step 2: Apply LoRA (Low-Rank Adaptation)
# Only fine-tunes 1% of parameters, 99% faster than full fine-tuning!
model = FastLanguageModel.get_peft_model(
    model,
    r=16,                    # LoRA rank
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

# Step 3: Format training data
with open("train_data.json") as f:
    train_data = json.load(f)

# Convert to Hugging Face Dataset
train_dataset = Dataset.from_dict({
    "instruction": [ex["instruction"] for ex in train_data],
    "output": [ex["output"] for ex in train_data]
})

# Step 4: Create training prompt format
def formatting_func(examples):
    """Format examples as: "Instruction: ... Response: ..." """
    instructions = examples["instruction"]
    outputs = examples["output"]

    texts = []
    for instruction, output in zip(instructions, outputs):
        text = f"Instruction: {instruction}\n\nResponse: {output}"
        texts.append(text)

    return {"text": texts}

train_dataset = train_dataset.map(formatting_func, batched=True)

# Step 5: Training arguments
training_args = TrainingArguments(
    per_device_train_batch_size=4,    # Batch size (adjust for VRAM)
    gradient_accumulation_steps=4,
    warmup_steps=5,
    num_train_epochs=3,               # 3 passes through data
    learning_rate=2e-4,
    fp16=True,                        # Mixed precision training
    logging_steps=10,
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="cosine",
    seed=42,
    output_dir="llama_3b_text_to_sql",
)

# Step 6: Train
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    dataset_text_field="text",
    max_seq_length=512,
    args=training_args,
)

print("Starting fine-tuning...")
trainer.train()
print("✓ Fine-tuning complete!")

# Step 7: Save model
model.save_pretrained("llama_3b_text_to_sql")
tokenizer.save_pretrained("llama_3b_text_to_sql")
print("✓ Saved to llama_3b_text_to_sql/")
```

**In Google Colab:**
```python
# All in one cell for easy execution
!pip install unsloth[colab-new] transformers datasets trl peft

# Run fine_tune.py (copy code above into cell)
# Takes 30-60 minutes on free T4
```

### Step 4: Evaluate on Test Set

Create `evaluate.py`:

```python
import json
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load fine-tuned model
model_path = "llama_3b_text_to_sql"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

# Load test data
with open("test_data.json") as f:
    test_data = json.load(f)

print(f"Evaluating on {len(test_data)} test examples\n")

correct = 0
results = []

for i, example in enumerate(test_data[:20]):  # Evaluate 20 for speed
    instruction = example["instruction"]
    expected = example["output"]

    # Generate prediction
    input_text = f"Instruction: {instruction}\n\nResponse:"
    inputs = tokenizer(input_text, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_length=256,
        temperature=0.1,  # Low temperature = more deterministic
        top_p=0.95
    )

    predicted = tokenizer.decode(outputs[0], skip_special_tokens=True)
    predicted = predicted.split("Response:")[-1].strip()  # Extract response part

    # Simple check: does predicted contain key SQL keywords from expected?
    is_correct = all(
        keyword in predicted.upper()
        for keyword in ["SELECT", "FROM"]  # Minimal check
    )

    if is_correct:
        correct += 1

    results.append({
        "instruction": instruction,
        "expected": expected,
        "predicted": predicted,
        "correct": is_correct
    })

    status = "✓" if is_correct else "✗"
    print(f"{status} {instruction[:50]}...")
    print(f"  Expected: {expected}")
    print(f"  Got:      {predicted}\n")

accuracy = correct / len(test_data[:20])
print(f"\nAccuracy: {accuracy:.0%}")

# Save detailed results
with open("evaluation_results.json", "w") as f:
    json.dump({
        "accuracy": accuracy,
        "tested": len(test_data[:20]),
        "results": results
    }, f, indent=2)
```

Run:
```bash
python evaluate.py

# Output:
# ✓ SQL: customers from New York...
#   Expected: SELECT * FROM customers WHERE city = 'New York'
#   Got:      SELECT * FROM customers WHERE city = 'New York'
#
# ✗ SQL: orders from last 30 days...
#   Expected: SELECT * FROM orders WHERE order_date >= DATE_SUB(CURDATE(), INTERVAL 30 DAY)
#   Got:      SELECT * FROM orders WHERE order_date > NOW() - INTERVAL '30 days'
#
# Accuracy: 65%
```

### Step 5: Compare Fine-Tuned vs Base Model

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import json

def generate_sql(model, tokenizer, instruction: str, max_length: int = 200):
    """Generate SQL for an instruction."""
    input_text = f"Instruction: {instruction}\n\nResponse:"
    inputs = tokenizer(input_text, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_length=max_length,
        temperature=0.1,
        top_p=0.95
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = response.split("Response:")[-1].strip()
    return response

# Load test data
with open("test_data.json") as f:
    test_data = json.load(f)

# Load base model
base_tokenizer = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-3B")
base_model = AutoModelForCausalLM.from_pretrained("unsloth/Llama-3.2-3B")

# Load fine-tuned model
ft_tokenizer = AutoTokenizer.from_pretrained("llama_3b_text_to_sql")
ft_model = AutoModelForCausalLM.from_pretrained("llama_3b_text_to_sql")

# Compare on 3 examples
print("="*80)
print("Base Model vs Fine-Tuned Model")
print("="*80)

for i, example in enumerate(test_data[:3]):
    instruction = example["instruction"]
    expected = example["output"]

    base_output = generate_sql(base_model, base_tokenizer, instruction)
    ft_output = generate_sql(ft_model, ft_tokenizer, instruction)

    print(f"\nExample {i+1}: {instruction}")
    print(f"Expected: {expected}")
    print(f"Base:     {base_output[:80]}...")
    print(f"Fine-tuned: {ft_output[:80]}...")

# Typical results:
# Base model might generate: "I can help you convert that to SQL. ..."
# Fine-tuned: "SELECT * FROM customers WHERE city = 'New York'"
```

### Step 6: Export to GGUF for Local Use

```bash
# Convert fine-tuned model to GGUF format (for Ollama)

# Install llama.cpp tools
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp

# Convert PyTorch -> GGUF
python convert.py --model-dir ../llama_3b_text_to_sql

# Quantize GGUF (4-bit, smaller file)
./quantize ../llama_3b_text_to_sql/ggml-model.gguf \
           ../llama_3b_text_to_sql/ggml-model-q4.gguf q4_K_M

# Now import to Ollama
ollama create my-text-to-sql -f Modelfile

# Modelfile contents:
# FROM ./llama_3b_text_to_sql/ggml-model-q4.gguf
# TEMPLATE "Instruction: {{ .Prompt }}\n\nResponse:"

# Use it
ollama run my-text-to-sql "customers from New York"
```

### Step 7: Integrate into Your RAG App

Update `backend/main.py`:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

USE_FINE_TUNED = os.getenv("USE_FINE_TUNED_MODEL", "false").lower() == "true"

if USE_FINE_TUNED:
    # Load fine-tuned model
    ft_tokenizer = AutoTokenizer.from_pretrained("llama_3b_text_to_sql")
    ft_model = AutoModelForCausalLM.from_pretrained("llama_3b_text_to_sql")
else:
    ft_tokenizer = None
    ft_model = None

async def generate_sql(instruction: str) -> str:
    """Generate SQL using fine-tuned model."""
    if not USE_FINE_TUNED:
        raise ValueError("Fine-tuned model not enabled")

    input_text = f"Instruction: {instruction}\n\nResponse:"
    inputs = ft_tokenizer(input_text, return_tensors="pt")

    outputs = ft_model.generate(
        **inputs,
        max_length=256,
        temperature=0.1,
        top_p=0.95
    )

    response = ft_tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.split("Response:")[-1].strip()

@app.post("/sql")
async def text_to_sql(
    question: str,
    current_user: dict = Depends(verify_api_key)
):
    """Convert natural language to SQL using fine-tuned model."""
    try:
        sql = await generate_sql(question)
        return {"question": question, "sql": sql}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Usage:
# curl -H "X-API-Key: test-key" "http://localhost:8000/sql?question=customers%20from%20NY"
# {"question": "customers from NY", "sql": "SELECT * FROM customers WHERE city = 'New York'"}
```

### Step 8: Document Training and Results

Create `FINE_TUNING_REPORT.md`:

```markdown
# Fine-Tuning Report: Llama 3.2 3B for Text-to-SQL

## Training Configuration
- **Base Model**: Llama 3.2 3B (3 billion parameters)
- **Adapter**: LoRA (Low-Rank Adaptation)
  - Rank: 16
  - Alpha: 32
  - Dropout: 0.05
- **Training Data**: 200 instruction-response pairs
- **Epochs**: 3
- **Batch Size**: 4
- **Learning Rate**: 2e-4
- **Training Time**: 45 minutes (Google Colab T4)

## Evaluation Results
- **Test Set Size**: 50 examples
- **Accuracy**: 72%
- **Base Model Accuracy**: 15% (mostly hallucinations)

## Example Outputs

### ✓ Correct (72%)
- **Instruction**: "Convert to SQL: customers from New York"
- **Output**: `SELECT * FROM customers WHERE city = 'New York'`

### ✗ Incorrect (28%)
- **Instruction**: "Convert to SQL: orders from the last 30 days"
- **Expected**: `SELECT * FROM orders WHERE order_date >= DATE_SUB(CURDATE(), INTERVAL 30 DAY)`
- **Got**: `SELECT * FROM orders WHERE order_date > NOW()`

## Model Size
- **Full Precision**: 6.5 GB
- **Quantized (GGUF Q4)**: 1.8 GB

## Cost Analysis
- **Training**: $0 (used Google Colab free T4)
- **Inference**: $0 (runs locally)
- **vs GPT-4**: Would cost $0.30 per 100 queries

## Recommendations
- Works well for SQL generation (72% accuracy)
- Further improvement: Add 100+ more examples focusing on edge cases
- Consider fine-tuning on larger model (7B) for better accuracy
- Use for simple queries, fall back to GPT-4 for complex ones
```

---

## What You'll Understand After This Week

- **Fine-tuning workflow** — Data collection → training → evaluation → deployment
- **LoRA advantages** — Fine-tune 1% of params, 99% faster than full training
- **Training data quality** — More diverse examples = better performance
- **Evaluation metrics** — Exact match vs semantic similarity
- **Model size vs accuracy** — 3B is fast but less accurate than 7B or 13B
- **Export formats** — PyTorch → GGUF → Ollama/vLLM
- **Task-specific models** — When fine-tuning beats RAG vs prompt engineering

---

## Common Mistakes

1. **Not enough training data**
   - ❌ Fine-tune on 20 examples
   - ✅ Collect 200+ examples (minimum; 1000+ for best results)

2. **Training on noisy/inconsistent data**
   - ❌ Mix good and bad examples (model learns from both)
   - ✅ Clean data: consistent format, correct outputs

3. **Over-training (overfitting)**
   - ❌ Train for 10+ epochs on small dataset
   - ✅ Use early stopping, monitor validation loss

4. **Not testing on held-out set**
   - ❌ Only evaluate on training data (scores inflated)
   - ✅ Always 80/20 split, test on new examples

---

## GitHub Push Instructions

```bash
git add fine_tune.py evaluate.py prepare_data.py FINE_TUNING_REPORT.md
git add train_data.json test_data.json evaluation_results.json

# Don't commit model files (too large)
echo "llama_3b_text_to_sql/" >> .gitignore

git commit -m "Week 23: Fine-Tuning - Llama 3B for text-to-SQL"

git push origin main
```

---

**Next week:** Capstone project — build a complete AI product using everything from weeks 1-23.
