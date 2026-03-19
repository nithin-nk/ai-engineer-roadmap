# Week 1: FastAPI Crash Course

## Topic
Building REST APIs with FastAPI — the foundation for all AI applications you'll build.

## Why This Week?
Every AI app you build needs to expose its logic over an API. FastAPI is the gold standard because it's fast, it validates your data automatically, and it gives you a UI to test with immediately. This week you're learning the plumbing.

## Theory (1 hour)

Read these in order:
1. **FastAPI Official Tutorial** (first 5 sections): https://fastapi.tiangolo.com/tutorial/
   - Focus: What are path params, query params, request bodies?
   - You need to understand `@app.get()`, `@app.post()`, and how FastAPI parses URLs

2. **Pydantic docs** (first example): https://docs.pydantic.dev/latest/#a-simple-example
   - Focus: How does Pydantic validate data? Why does it matter?
   - Key insight: Pydantic will reject invalid data before your code even runs

3. **Understand the WHY**:
   - Path parameters: `/expenses/42` — the ID is in the URL
   - Query parameters: `/expenses?category=food` — filters in the query string
   - Request bodies: POST data as JSON in the message body
   - Validation: Pydantic checks types, ranges, and patterns automatically

## Library Setup

```bash
# Create a new project directory
mkdir week-01-expense-api
cd week-01-expense-api
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install fastapi uvicorn pydantic
```

## Project: Personal Expense Tracker API

You're building a REST API that stores expenses. By the end, you'll have:
- Create, read, delete expenses
- Filter by category and amount
- Summarize spending by category

### Step 1: Create a basic FastAPI app with a health check endpoint

Create `main.py`:

```python
from fastapi import FastAPI

app = FastAPI(title="Expense Tracker")

@app.get("/health")
def health_check():
    """Simple health check to verify the API is running"""
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

Run it:
```bash
python main.py
```

Visit http://localhost:8000/docs in your browser. You should see the Swagger UI with your `/health` endpoint. Try clicking "Try it out" and then "Execute". You just made your first API call.

### Step 2: Define Pydantic models for expenses

Add this to `main.py` (at the top, after imports):

```python
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime

class Expense(BaseModel):
    """Model for an expense"""
    amount: float = Field(..., gt=0, description="Amount must be positive")
    category: str = Field(..., description="Category of expense")
    description: str
    date: datetime

    class Config:
        # Example for documentation
        json_schema_extra = {
            "example": {
                "amount": 25.50,
                "category": "food",
                "description": "Lunch at cafe",
                "date": "2024-01-15T12:30:00"
            }
        }

class ExpenseResponse(Expense):
    """Response model includes an ID"""
    id: int
```

The `Field(..., gt=0)` means "this field is required, and must be greater than 0". Pydantic will reject negative amounts automatically.

### Step 3: Build CRUD endpoints - POST, GET, GET by ID, DELETE

Add this storage at the top (we'll use a dict, not a database):

```python
# In-memory storage (resets when app restarts)
expenses_db = {}
next_id = 1
```

Add these endpoints:

```python
@app.post("/expenses", response_model=ExpenseResponse)
def create_expense(expense: Expense):
    """Create a new expense"""
    global next_id
    expenses_db[next_id] = {**expense.dict(), "id": next_id}
    result = expenses_db[next_id]
    next_id += 1
    return result

@app.get("/expenses", response_model=list[ExpenseResponse])
def get_expenses():
    """Get all expenses"""
    return list(expenses_db.values())

@app.get("/expenses/{expense_id}", response_model=ExpenseResponse)
def get_expense(expense_id: int):
    """Get a specific expense by ID"""
    if expense_id not in expenses_db:
        raise HTTPException(status_code=404, detail="Expense not found")
    return expenses_db[expense_id]

@app.delete("/expenses/{expense_id}")
def delete_expense(expense_id: int):
    """Delete an expense"""
    if expense_id not in expenses_db:
        raise HTTPException(status_code=404, detail="Expense not found")
    del expenses_db[expense_id]
    return {"detail": "Deleted"}
```

Import HTTPException at the top:
```python
from fastapi import FastAPI, HTTPException
```

### Step 4: Add filtering - GET /expenses?category=food&min_amount=10

Replace the `get_expenses` function:

```python
@app.get("/expenses", response_model=list[ExpenseResponse])
def get_expenses(
    category: Optional[str] = None,
    min_amount: Optional[float] = None,
    max_amount: Optional[float] = None,
):
    """Get expenses with optional filters"""
    results = list(expenses_db.values())

    if category:
        results = [e for e in results if e["category"].lower() == category.lower()]

    if min_amount is not None:
        results = [e for e in results if e["amount"] >= min_amount]

    if max_amount is not None:
        results = [e for e in results if e["amount"] <= max_amount]

    return results
```

Now test in Swagger UI: `/expenses?category=food&min_amount=10`

### Step 5: Store data in a JSON file

Create a simple file persistence system. Add this helper:

```python
import json
import os

DB_FILE = "expenses.json"

def load_db():
    """Load expenses from JSON file"""
    global expenses_db, next_id
    if os.path.exists(DB_FILE):
        with open(DB_FILE, "r") as f:
            data = json.load(f)
            expenses_db = data.get("expenses", {})
            next_id = data.get("next_id", 1)
    else:
        expenses_db = {}
        next_id = 1

def save_db():
    """Save expenses to JSON file"""
    with open(DB_FILE, "w") as f:
        json.dump({"expenses": expenses_db, "next_id": next_id}, f, indent=2, default=str)

# Load on startup
load_db()
```

Modify the create and delete functions to call `save_db()` after changes:

```python
@app.post("/expenses", response_model=ExpenseResponse)
def create_expense(expense: Expense):
    global next_id
    expenses_db[next_id] = {**expense.dict(), "id": next_id}
    result = expenses_db[next_id]
    next_id += 1
    save_db()  # Add this line
    return result
```

### Step 6: Add input validation (amount positive, category from fixed list)

Update the Expense model:

```python
from enum import Enum

class CategoryEnum(str, Enum):
    food = "food"
    transport = "transport"
    entertainment = "entertainment"
    utilities = "utilities"
    other = "other"

class Expense(BaseModel):
    amount: float = Field(..., gt=0, description="Amount must be positive")
    category: CategoryEnum  # Changed to enum
    description: str = Field(..., min_length=1, max_length=500)
    date: datetime
```

Now Pydantic will only accept valid categories. In Swagger UI, you'll see a dropdown instead of a text field.

### Step 7: Test using FastAPI's built-in /docs (Swagger UI)

Go to http://localhost:8000/docs

1. POST an expense (click the endpoint, "Try it out", fill in the JSON)
2. GET all expenses
3. Try filtering: GET /expenses?category=food
4. DELETE one
5. GET again to confirm deletion

All of this is in the UI. No curl commands needed.

### Step 8: Add a GET /summary endpoint

```python
@app.get("/summary")
def get_summary():
    """Get total spending by category"""
    summary = {}
    for expense in expenses_db.values():
        cat = expense["category"]
        summary[cat] = summary.get(cat, 0) + expense["amount"]
    return {"by_category": summary, "total": sum(summary.values())}
```

Call it: GET /summary

Response:
```json
{
  "by_category": {
    "food": 75.50,
    "transport": 45.00
  },
  "total": 120.50
}
```

## Complete working `main.py`

Here's the full file so you can copy-paste if needed:

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
from enum import Enum
import json
import os

# ============ Models ============
class CategoryEnum(str, Enum):
    food = "food"
    transport = "transport"
    entertainment = "entertainment"
    utilities = "utilities"
    other = "other"

class Expense(BaseModel):
    amount: float = Field(..., gt=0, description="Amount must be positive")
    category: CategoryEnum
    description: str = Field(..., min_length=1, max_length=500)
    date: datetime

class ExpenseResponse(Expense):
    id: int

# ============ App Setup ============
app = FastAPI(title="Expense Tracker API")

# ============ Storage ============
DB_FILE = "expenses.json"
expenses_db = {}
next_id = 1

def load_db():
    global expenses_db, next_id
    if os.path.exists(DB_FILE):
        with open(DB_FILE, "r") as f:
            data = json.load(f)
            expenses_db = {int(k): v for k, v in data.get("expenses", {}).items()}
            next_id = data.get("next_id", 1)

def save_db():
    with open(DB_FILE, "w") as f:
        json.dump({"expenses": expenses_db, "next_id": next_id}, f, indent=2, default=str)

load_db()

# ============ Endpoints ============
@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/expenses", response_model=ExpenseResponse)
def create_expense(expense: Expense):
    global next_id
    expenses_db[next_id] = {**expense.dict(), "id": next_id}
    result = expenses_db[next_id]
    next_id += 1
    save_db()
    return result

@app.get("/expenses", response_model=list[ExpenseResponse])
def get_expenses(
    category: Optional[str] = None,
    min_amount: Optional[float] = None,
    max_amount: Optional[float] = None,
):
    results = list(expenses_db.values())
    if category:
        results = [e for e in results if e["category"].lower() == category.lower()]
    if min_amount is not None:
        results = [e for e in results if e["amount"] >= min_amount]
    if max_amount is not None:
        results = [e for e in results if e["amount"] <= max_amount]
    return results

@app.get("/expenses/{expense_id}", response_model=ExpenseResponse)
def get_expense(expense_id: int):
    if expense_id not in expenses_db:
        raise HTTPException(status_code=404, detail="Expense not found")
    return expenses_db[expense_id]

@app.delete("/expenses/{expense_id}")
def delete_expense(expense_id: int):
    if expense_id not in expenses_db:
        raise HTTPException(status_code=404, detail="Expense not found")
    del expenses_db[expense_id]
    save_db()
    return {"detail": "Deleted"}

@app.get("/summary")
def get_summary():
    summary = {}
    for expense in expenses_db.values():
        cat = expense["category"]
        summary[cat] = summary.get(cat, 0) + expense["amount"]
    return {"by_category": summary, "total": sum(summary.values())}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

## GitHub Setup

Create a README.md in your repo:

```markdown
# Week 1: Expense Tracker API

## Quick Start
```bash
pip install fastapi uvicorn pydantic
python main.py
```

Then visit http://localhost:8000/docs

## Sample API Calls

**Create an expense:**
```bash
curl -X POST http://localhost:8000/expenses \
  -H "Content-Type: application/json" \
  -d '{
    "amount": 25.50,
    "category": "food",
    "description": "Lunch at cafe",
    "date": "2024-01-15T12:30:00"
  }'
```

**Get all expenses:**
```bash
curl http://localhost:8000/expenses
```

**Filter by category:**
```bash
curl "http://localhost:8000/expenses?category=food&min_amount=10"
```

**Get summary:**
```bash
curl http://localhost:8000/summary
```

## What You'll Understand After This Week

- How REST APIs work (GET, POST, DELETE)
- The difference between path params, query params, and request bodies
- Why validation is critical (Pydantic catches errors before your code runs)
- How to structure code: models, endpoints, storage
- The importance of documentation (Swagger UI)
- Basic error handling (404s, validation errors)

## Common Mistakes

1. **Forgetting to save data to disk** — You create expenses, restart the server, and they vanish. Call `save_db()` in every mutation endpoint.

2. **Using mutable default arguments** — Don't do `def create_expense(expense: Expense, db: dict = {})`. Use module-level variables like we did.

3. **Not converting keys to int when loading JSON** — JSON keys are always strings. When you load `expenses_db`, convert keys back to `int(k)`.

4. **Mixing up response models** — Your POST endpoint returns `ExpenseResponse` (with ID), but input expects `Expense` (without ID). Keep them separate.
