# Week 5: Tool Calling — Let the LLM Run Your Code

## Topic
Function/tool calling — the LLM decides which function to call and with what arguments, enabling real-world applications.

## Why This Week?
You've built chatbots. But they can't do anything real. This week the LLM becomes an agent: you give it tools (functions), it decides which to use. This is how ChatGPT plugins work. This is how autonomous agents work. This is the future.

## Theory (1 hour)

1. **OpenAI Function Calling**: https://platform.openai.com/docs/guides/function-calling
   - Tool definitions as JSON schema
   - The tool-calling loop (API call → pick tool → execute → respond)
   - Parallel tool calling

2. **Anthropic Tool Use**: https://docs.anthropic.com/en/docs/build-with-claude/tool-use/overview
   - Similar concept, good docs on edge cases

3. **The loop pattern**:
   - Send message + tool definitions
   - LLM decides: "I should call tool X with args Y"
   - You execute tool X
   - Send result back to LLM
   - LLM incorporates result and responds to user

## Library Setup

```bash
mkdir week-05-tool-assistant
cd week-05-tool-assistant
python -m venv venv
source venv/bin/activate

pip install openai yfinance requests python-dotenv
```

Create `.env`:
```
OPENAI_API_KEY=sk-...
```

## Project: Personal Assistant with Real Tools

You're building an assistant with tools. By the end:
- LLM calls stock price tool
- LLM calls weather tool
- LLM calls calculator tool
- LLM calls note-taking tool
- Handle multi-tool queries
- Implement the tool-calling loop
- Log every call

### Step 1: Define 3 tools as JSON schema

Create `tools.py`:

```python
import json

# Define tools as JSON schema (OpenAI format)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Get the current stock price for a ticker symbol",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol (e.g., AAPL, GOOGL)"
                    }
                },
                "required": ["ticker"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression (e.g., '(100 + 50) * 2')"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name"
                    }
                },
                "required": ["city"]
            }
        }
    }
]
```

### Step 2: Implement the actual functions

Create `functions.py`:

```python
import yfinance as yf
import requests

def get_stock_price(ticker: str) -> dict:
    """Get stock price using yfinance"""
    try:
        stock = yf.Ticker(ticker)
        price = stock.info.get("currentPrice") or stock.info.get("regularMarketPrice")
        return {
            "ticker": ticker,
            "price": price,
            "currency": "USD"
        }
    except Exception as e:
        return {"error": f"Could not fetch price for {ticker}: {e}"}

def calculate(expression: str) -> dict:
    """Safely evaluate a math expression"""
    try:
        # Use eval carefully - this is demo code only
        result = eval(expression)
        return {"expression": expression, "result": result}
    except Exception as e:
        return {"error": f"Invalid expression: {e}"}

def get_weather(city: str) -> dict:
    """Get weather using open-meteo API (no key needed)"""
    try:
        # open-meteo is free and doesn't require API key
        url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1&language=en&format=json"
        geo_response = requests.get(url).json()

        if not geo_response.get("results"):
            return {"error": f"City '{city}' not found"}

        location = geo_response["results"][0]
        lat, lon = location["latitude"], location["longitude"]

        weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,weather_code&temperature_unit=fahrenheit"
        weather = requests.get(weather_url).json()

        current = weather["current"]
        return {
            "city": city,
            "temperature": current["temperature_2m"],
            "condition": current["weather_code"]
        }
    except Exception as e:
        return {"error": f"Could not fetch weather: {e}"}

# Test them
if __name__ == "__main__":
    print(get_stock_price("AAPL"))
    print(calculate("(100 * 0.08) / 12"))
    print(get_weather("San Francisco"))
```

### Step 3: Build the tool-calling loop

Create `assistant.py`:

```python
from openai import OpenAI
from dotenv import load_dotenv
import json
from functions import get_stock_price, calculate, get_weather
from tools import TOOLS

load_dotenv()
client = OpenAI()

def run_tool(tool_name: str, tool_input: dict) -> str:
    """Execute a tool and return result as string"""
    if tool_name == "get_stock_price":
        result = get_stock_price(tool_input["ticker"])
    elif tool_name == "calculate":
        result = calculate(tool_input["expression"])
    elif tool_name == "get_weather":
        result = get_weather(tool_input["city"])
    else:
        result = {"error": f"Unknown tool: {tool_name}"}

    return json.dumps(result)

def chat_with_tools(user_message: str, conversation_history: list = None):
    """Chat with tool-calling loop"""

    if conversation_history is None:
        conversation_history = []

    # Add user message
    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    # First API call: Ask LLM what to do
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=conversation_history,
        tools=TOOLS,
        tool_choice="auto"  # Let LLM decide if tools are needed
    )

    # Handle tool calls in a loop
    while response.choices[0].finish_reason == "tool_calls":
        tool_calls = response.choices[0].message.tool_calls

        # Add assistant's response (with tool calls) to history
        conversation_history.append({
            "role": "assistant",
            "content": response.choices[0].message.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                }
                for tc in tool_calls
            ]
        })

        # Execute each tool call
        tool_results = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            tool_input = json.loads(tool_call.function.arguments)

            print(f"[Calling {tool_name} with {tool_input}]")

            result = run_tool(tool_name, tool_input)

            tool_results.append({
                "type": "tool",
                "tool_use_id": tool_call.id,
                "content": result
            })

        # Add tool results to history
        conversation_history.append({
            "role": "user",
            "content": tool_results
        })

        # Second API call: Ask LLM to incorporate results
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=conversation_history,
            tools=TOOLS,
            tool_choice="auto"
        )

    # Extract final response
    final_message = response.choices[0].message.content
    conversation_history.append({
        "role": "assistant",
        "content": final_message
    })

    return final_message, conversation_history

# Test it
if __name__ == "__main__":
    # Single query
    response, _ = chat_with_tools("What is Apple's stock price?")
    print(f"Assistant: {response}\n")

    # Multi-turn with context
    history = []
    response, history = chat_with_tools("How's the weather in San Francisco?", history)
    print(f"Assistant: {response}\n")

    response, history = chat_with_tools("What if I invest $5000 in AAPL?", history)
    print(f"Assistant: {response}\n")
```

This is the core pattern. The LLM decides when to call tools.

### Step 4: Add a note-saving tool

Update `tools.py`:

```python
{
    "type": "function",
    "function": {
        "name": "save_note",
        "description": "Save a note to JSON file",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Note title"
                },
                "content": {
                    "type": "string",
                    "description": "Note content"
                }
            },
            "required": ["title", "content"]
        }
    }
},
{
    "type": "function",
    "function": {
        "name": "read_notes",
        "description": "List all saved notes",
        "parameters": {
            "type": "object",
            "properties": {}
        }
    }
}
```

Update `functions.py`:

```python
def save_note(title: str, content: str) -> dict:
    """Save a note to notes.json"""
    import json
    import os

    notes_file = "notes.json"
    notes = {}

    if os.path.exists(notes_file):
        with open(notes_file, "r") as f:
            notes = json.load(f)

    notes[title] = {
        "content": content,
        "timestamp": str(__import__('datetime').datetime.now())
    }

    with open(notes_file, "w") as f:
        json.dump(notes, f, indent=2)

    return {"status": "saved", "title": title}

def read_notes() -> dict:
    """Read all notes"""
    import json
    import os

    notes_file = "notes.json"
    if os.path.exists(notes_file):
        with open(notes_file, "r") as f:
            return json.load(f)
    return {}
```

### Step 5: Test multi-tool queries

```python
if __name__ == "__main__":
    # Multi-tool query
    query = "Check Apple's stock price, calculate what 5000 * 0.08 is, and save a note that I should consider investing"
    response, _ = chat_with_tools(query)
    print(f"Response: {response}")
```

The LLM will call 3 tools in sequence.

### Step 6: Handle errors and edge cases

Update `run_tool`:

```python
def run_tool(tool_name: str, tool_input: dict) -> str:
    """Execute a tool with error handling"""
    try:
        if tool_name == "get_stock_price":
            if not isinstance(tool_input.get("ticker"), str):
                raise ValueError("ticker must be a string")
            result = get_stock_price(tool_input["ticker"])
        elif tool_name == "calculate":
            if not isinstance(tool_input.get("expression"), str):
                raise ValueError("expression must be a string")
            result = calculate(tool_input["expression"])
        elif tool_name == "get_weather":
            if not isinstance(tool_input.get("city"), str):
                raise ValueError("city must be a string")
            result = get_weather(tool_input["city"])
        elif tool_name == "save_note":
            result = save_note(tool_input["title"], tool_input["content"])
        elif tool_name == "read_notes":
            result = read_notes()
        else:
            result = {"error": f"Unknown tool: {tool_name}"}
    except Exception as e:
        result = {"error": str(e)}

    return json.dumps(result)
```

### Step 7: Add parallel tool calling

OpenAI supports calling multiple tools at once. The loop already handles this (multiple tool_calls in one response).

### Step 8: Log all tool calls

Create `logger.py`:

```python
import json
from datetime import datetime

def log_tool_call(tool_name: str, arguments: dict, result: str):
    """Log a tool call to file"""
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "tool": tool_name,
        "arguments": arguments,
        "result": json.loads(result) if isinstance(result, str) else result
    }

    with open("tool_calls.log", "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    print(f"[LOG] {tool_name} at {log_entry['timestamp']}")
```

Update `assistant.py` to use it:

```python
from logger import log_tool_call

# In the tool execution loop:
for tool_call in tool_calls:
    tool_name = tool_call.function.name
    tool_input = json.loads(tool_call.function.arguments)
    result = run_tool(tool_name, tool_input)

    log_tool_call(tool_name, tool_input, result)  # Add this

    tool_results.append({
        "type": "tool",
        "tool_use_id": tool_call.id,
        "content": result
    })
```

## Complete Working Code

Here's the full interaction:

```python
# assistant.py - Put it all together

from openai import OpenAI
from dotenv import load_dotenv
import json
from functions import get_stock_price, calculate, get_weather, save_note, read_notes
from tools import TOOLS
from logger import log_tool_call

load_dotenv()
client = OpenAI()

def run_tool(tool_name: str, tool_input: dict) -> str:
    """Execute a tool"""
    try:
        if tool_name == "get_stock_price":
            result = get_stock_price(tool_input["ticker"])
        elif tool_name == "calculate":
            result = calculate(tool_input["expression"])
        elif tool_name == "get_weather":
            result = get_weather(tool_input["city"])
        elif tool_name == "save_note":
            result = save_note(tool_input["title"], tool_input["content"])
        elif tool_name == "read_notes":
            result = read_notes()
        else:
            result = {"error": f"Unknown tool: {tool_name}"}
    except Exception as e:
        result = {"error": str(e)}

    return json.dumps(result)

def chat_with_tools(user_message: str, conversation_history: list = None):
    """Chat with tool-calling loop"""

    if conversation_history is None:
        conversation_history = []

    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=conversation_history,
        tools=TOOLS,
        tool_choice="auto"
    )

    while response.choices[0].finish_reason == "tool_calls":
        tool_calls = response.choices[0].message.tool_calls

        conversation_history.append({
            "role": "assistant",
            "content": response.choices[0].message.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                }
                for tc in tool_calls
            ]
        })

        tool_results = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            tool_input = json.loads(tool_call.function.arguments)

            print(f"[Tool] {tool_name}({tool_input})")

            result = run_tool(tool_name, tool_input)
            log_tool_call(tool_name, tool_input, result)

            tool_results.append({
                "type": "tool",
                "tool_use_id": tool_call.id,
                "content": result
            })

        conversation_history.append({
            "role": "user",
            "content": tool_results
        })

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=conversation_history,
            tools=TOOLS,
            tool_choice="auto"
        )

    final_message = response.choices[0].message.content
    conversation_history.append({
        "role": "assistant",
        "content": final_message
    })

    return final_message, conversation_history

if __name__ == "__main__":
    print("Assistant with tools")
    history = []

    queries = [
        "What's Apple's stock price?",
        "If I invest $5000 in AAPL at that price, how many shares?",
        "What's the weather in NYC?",
        "Save a note about my investment plan"
    ]

    for query in queries:
        print(f"\nYou: {query}")
        response, history = chat_with_tools(query, history)
        print(f"Assistant: {response}")
```

## GitHub Setup

README:

```markdown
# Week 5: Tool-Calling Assistant

## Quick Start
```bash
python assistant.py
```

You'll see:
- Stock prices
- Calculations
- Weather
- Note saving
- All logged to tool_calls.log

## Try These Queries
- "What's AAPL's stock price?"
- "Calculate 50 * 1.08"
- "Check weather in San Francisco"
- "Save a note about my TODO"
- "Check AAPL, calculate 5000 * currentPrice"

## Key Pattern
1. LLM decides: "Use tool X"
2. You execute tool X
3. Send result back to LLM
4. LLM incorporates and responds

This is how ChatGPT plugins work.
```

## What You'll Understand After This Week

- The tool-calling loop (the most important pattern in modern AI)
- How LLMs decide which functions to call
- Parallel tool execution
- Handling tool results in conversation
- Logging and monitoring tool calls
- Error handling in tools
- How ChatGPT plugins work under the hood

## Common Mistakes

1. **Not handling the loop correctly** — Many people make one tool call, return. You need a loop: keep calling the API until finish_reason is NOT "tool_calls".

2. **Mixing up tool results format** — OpenAI expects `{"type": "tool", "tool_use_id": "...", "content": "..."}`. Get this wrong and the LLM can't use the result.

3. **Tool definitions too vague** — "Get stock info" is useless. "Get current stock price for ticker symbol (e.g., AAPL)" is clear.

4. **Forgetting the LLM can refuse tools** — If you set `tool_choice="auto"`, the LLM might decide not to call a tool. If you set `tool_choice="required"`, it must call something.
