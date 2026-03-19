# Week 12: Agent Loops from Scratch — No Framework

**Objective:** Build a ReAct (Reasoning + Acting) agent using raw API calls. Understand what LangChain and LangGraph abstract away.

**Time Estimate:** 10 hours

## Theory (1 hour)

An agent is a loop:
1. **Perceive:** User asks a question
2. **Think:** LLM reasons about what tools it needs
3. **Act:** LLM calls a tool (or terminates)
4. **Observe:** Tool result comes back
5. **Repeat:** Loop until final answer

This is called **ReAct** (Reasoning + Acting). Most frameworks hide this loop behind abstractions. Understanding the raw loop is essential.

**Essential Reading:**
- Anthropic — Building Effective Agents: https://www.anthropic.com/research/building-effective-agents
- OpenAI — Practical Guide to Building Agents: https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf
- Key insight: Tool-use is just JSON in message history. No magic.

**Key Concept:** The agent loop is just:
1. Send `messages` to LLM with `tools` available
2. LLM returns `tool_use` block or `text` block
3. If `tool_use`, execute the tool and add result to messages
4. Loop until `text` block or iteration limit reached

---

## Library Setup

```bash
pip install openai anthropic tavily-python python-dotenv
```

Create `.env`:
```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
TAVILY_API_KEY=tvly-...
```

---

## Project: Build a ReAct Agent from Scratch

You'll build a research agent using raw API calls, no framework abstractions.

### Step 1: Define 3 tools (search_web, read_file, write_file)

```python
# tools.py
import json
import requests
from pathlib import Path
from tavily import TavilyClient

# Initialize Tavily for web search
tavily_client = TavilyClient()

def search_web(query: str, max_results: int = 3) -> str:
    """Search the web using Tavily"""
    try:
        results = tavily_client.search(
            query=query,
            max_results=max_results,
            include_answer=True
        )

        output = f"Search results for '{query}':\n"
        if "answer" in results:
            output += f"\nDirect answer: {results['answer']}\n\n"

        output += "Sources:\n"
        for result in results.get("results", []):
            output += f"- {result['title']}\n"
            output += f"  URL: {result['url']}\n"
            output += f"  Snippet: {result['content']}\n\n"

        return output

    except Exception as e:
        return f"Search failed: {str(e)}"


def read_file(file_path: str) -> str:
    """Read a local file"""
    try:
        path = Path(file_path)
        if not path.exists():
            return f"File not found: {file_path}"

        with open(path, 'r') as f:
            content = f.read()

        return f"File contents of {file_path}:\n{content}"

    except Exception as e:
        return f"Read failed: {str(e)}"


def write_file(file_path: str, content: str) -> str:
    """Write content to a file"""
    try:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'w') as f:
            f.write(content)

        return f"Successfully wrote {len(content)} characters to {file_path}"

    except Exception as e:
        return f"Write failed: {str(e)}"


# Tool definitions for API
TOOLS = [
    {
        "name": "search_web",
        "description": "Search the web for information. Returns top results and snippets.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query"
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results (1-10)",
                    "default": 3
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "read_file",
        "description": "Read the contents of a local file",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the file to read"
                }
            },
            "required": ["file_path"]
        }
    },
    {
        "name": "write_file",
        "description": "Write content to a file. Creates the file if it doesn't exist.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path where to save the file"
                },
                "content": {
                    "type": "string",
                    "description": "The content to write"
                }
            },
            "required": ["file_path", "content"]
        }
    }
]


def execute_tool(tool_name: str, tool_input: dict) -> str:
    """Execute a tool and return result"""
    if tool_name == "search_web":
        return search_web(**tool_input)
    elif tool_name == "read_file":
        return read_file(**tool_input)
    elif tool_name == "write_file":
        return write_file(**tool_input)
    else:
        return f"Unknown tool: {tool_name}"
```

**Why:** Tool definitions are JSON schemas. The LLM reads these and decides which to call.

### Step 2: Build the agent loop: send → check → execute → observe → repeat

```python
# agent.py
import json
from anthropic import Anthropic
from tools import TOOLS, execute_tool

class ReActAgent:
    def __init__(self, max_iterations=10, verbose=True):
        self.client = Anthropic()
        self.model = "claude-3-5-sonnet-20241022"
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.iteration = 0

    def run(self, user_message: str) -> str:
        """Run the agent loop"""
        messages = [{"role": "user", "content": user_message}]

        print(f"\n{'='*60}")
        print(f"🤖 AGENT START: {user_message}")
        print(f"{'='*60}\n")

        while self.iteration < self.max_iterations:
            self.iteration += 1

            # Step 1: Send to LLM with tools available
            print(f"\n[Iteration {self.iteration}] Thinking...")

            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                tools=TOOLS,
                messages=messages
            )

            # Check if agent wants to use tools or is done
            if response.stop_reason == "end_turn":
                # Agent is done, extract final answer
                final_answer = response.content[0].text
                print(f"\n[Iteration {self.iteration}] 🎯 Final Answer:")
                print(final_answer)
                return final_answer

            elif response.stop_reason == "tool_use":
                # Agent wants to use a tool
                # Parse tool calls from response
                tool_uses = [
                    block for block in response.content
                    if hasattr(block, 'type') and block.type == "tool_use"
                ]

                # Add assistant response to messages
                messages.append({"role": "assistant", "content": response.content})

                # Step 2: Execute tools and collect results
                tool_results = []

                for tool_use in tool_uses:
                    tool_name = tool_use.name
                    tool_input = tool_use.input

                    if self.verbose:
                        print(f"\n[Iteration {self.iteration}] 🔧 Executing: {tool_name}")
                        print(f"  Input: {json.dumps(tool_input, indent=2)}")

                    # Step 3: Execute the tool
                    result = execute_tool(tool_name, tool_input)

                    if self.verbose:
                        print(f"  Result: {result[:300]}...")

                    # Step 4: Add result to messages (observation)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use.id,
                        "content": result
                    })

                # Add tool results to messages
                messages.append({"role": "user", "content": tool_results})

            else:
                print(f"Unexpected stop reason: {response.stop_reason}")
                break

        return "Max iterations reached without completion"

    def reset(self):
        """Reset for next query"""
        self.iteration = 0


# Usage
if __name__ == "__main__":
    agent = ReActAgent(verbose=True)

    # Test query
    result = agent.run(
        "Research Python web frameworks and save a summary to frameworks.md"
    )

    print(f"\n{'='*60}")
    print("Final output saved to frameworks.md")
    print(f"{'='*60}")
```

**Why:** This is the core loop. Everything LangChain does is this loop + error handling + state management.

### Step 3: Add maximum iteration limit (prevent infinite loops)

(Covered in Step 2 with `max_iterations=10`)

Test that it respects the limit:
```python
agent = ReActAgent(max_iterations=3, verbose=True)
result = agent.run("Do unlimited research on quantum computing and save everything")
```

### Step 4: Add logging — print every thought, tool call, and observation

```python
# agent_with_logging.py
import json
import logging
from datetime import datetime

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('agent.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

class LoggedReActAgent(ReActAgent):
    def run(self, user_message: str) -> str:
        """Run with full logging"""
        logger.info(f"Agent started with message: {user_message}")
        messages = [{"role": "user", "content": user_message}]

        while self.iteration < self.max_iterations:
            self.iteration += 1
            logger.info(f"Iteration {self.iteration} starting")

            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                tools=TOOLS,
                messages=messages
            )

            logger.info(f"LLM response - stop_reason: {response.stop_reason}")

            if response.stop_reason == "end_turn":
                final_answer = response.content[0].text
                logger.info(f"Agent completed. Final answer: {final_answer[:200]}")
                return final_answer

            elif response.stop_reason == "tool_use":
                tool_uses = [
                    block for block in response.content
                    if hasattr(block, 'type') and block.type == "tool_use"
                ]

                messages.append({"role": "assistant", "content": response.content})

                tool_results = []
                for tool_use in tool_uses:
                    logger.info(f"Tool call: {tool_use.name} with input {json.dumps(tool_use.input)}")

                    result = execute_tool(tool_use.name, tool_use.input)
                    logger.info(f"Tool result: {result[:200]}")

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use.id,
                        "content": result
                    })

                messages.append({"role": "user", "content": tool_results})

        logger.error("Max iterations reached")
        return "Max iterations reached"
```

**Why:** Logging is crucial for debugging agent behavior in production.

### Step 5: Test with a research task

```python
# test_agent.py
from agent_with_logging import LoggedReActAgent

agent = LoggedReActAgent(max_iterations=10, verbose=True)

test_tasks = [
    "Research Python web frameworks (Django, FastAPI, Flask) and save a comparison to frameworks.md",
    "Find information about RAG architectures and summarize to rag_summary.txt",
]

for task in test_tasks:
    print(f"\n{'='*70}")
    print(f"Task: {task}")
    print(f"{'='*70}")

    agent.reset()
    result = agent.run(task)

    print(f"\nTask completed")
    print(f"Log file: agent.log")
```

**Why:** Real tasks show where agents struggle (bad searches, incomplete info, hallucinations).

### Step 6: Handle failures — tool errors, non-existent tools, LLM mistakes

```python
# error_handling.py
def execute_tool_safe(tool_name: str, tool_input: dict) -> str:
    """Execute tool with error handling"""
    try:
        if tool_name not in [t["name"] for t in TOOLS]:
            return f"ERROR: Tool '{tool_name}' does not exist. Available tools: {[t['name'] for t in TOOLS]}"

        # Validate input structure
        tool_schema = next((t for t in TOOLS if t["name"] == tool_name), None)
        required_fields = tool_schema.get("input_schema", {}).get("required", [])

        for field in required_fields:
            if field not in tool_input:
                return f"ERROR: Missing required field '{field}' for tool '{tool_name}'"

        # Execute with timeout
        import signal

        def timeout_handler(signum, frame):
            raise TimeoutError(f"Tool execution timed out after 30 seconds")

        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(30)  # 30 second timeout

        try:
            result = execute_tool(tool_name, tool_input)
        finally:
            signal.alarm(0)  # Cancel alarm

        return result

    except TimeoutError as e:
        return f"ERROR: {str(e)}"
    except Exception as e:
        return f"ERROR: Tool execution failed: {str(e)}"
```

**Why:** Robust error handling prevents agent crashes.

### Step 7: Add a timeout per iteration

```python
# agent_with_timeout.py
import signal
import time

class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException("Iteration timeout")

class TimeoutReActAgent(ReActAgent):
    def __init__(self, max_iterations=10, iteration_timeout=30, verbose=True):
        super().__init__(max_iterations, verbose)
        self.iteration_timeout = iteration_timeout

    def run(self, user_message: str) -> str:
        """Run with per-iteration timeout"""
        messages = [{"role": "user", "content": user_message}]

        while self.iteration < self.max_iterations:
            self.iteration += 1

            # Set timeout for this iteration
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(self.iteration_timeout)

            try:
                print(f"\n[Iteration {self.iteration}] Thinking (timeout: {self.iteration_timeout}s)...")

                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=4096,
                    tools=TOOLS,
                    messages=messages
                )

                signal.alarm(0)  # Cancel timeout

                # ... rest of agent logic ...

            except TimeoutException:
                print(f"Iteration {self.iteration} timed out")
                return "Agent iteration timed out"
            finally:
                signal.alarm(0)  # Ensure alarm is cancelled

        return "Max iterations reached"
```

**Why:** Timeouts prevent hanging on slow API calls.

### Step 8: Compare with Week 13 LangGraph agent — understand the differences

You'll do this next week. For now, understand that LangGraph:
- Handles the message loop for you
- Adds checkpointing (pause/resume)
- Adds memory management
- Handles concurrency

But the core loop is identical to what you built here.

---

## What You'll Understand After This Week

- How LLM tool-calling works (JSON schemas, stop reasons, tool_use blocks)
- The perceive → think → act → observe → loop structure
- Why you need iteration limits, timeouts, and error handling
- How to interpret `stop_reason` (end_turn vs tool_use)
- Why state is just a list of messages
- What every framework (LangChain, LangGraph, CrewAI) abstracts from this core loop
- How to debug agent behavior with logging

**This is the single most important week.** Everything after this is convenience on top of this loop.

---

## Common Mistakes

1. **Not checking `stop_reason`** — You'll miss when the agent calls a tool vs finishes. Always check.
2. **Not resetting state between queries** — Messages accumulate. Start with fresh `messages = []` per query.
3. **Losing tool results in message history** — If you don't add tool results back to `messages`, the LLM doesn't learn from them.
4. **Not handling tool errors gracefully** — If a tool fails, send the error back to the LLM as a tool_result. The agent can adapt.

---

## GitHub Setup

```bash
cd ~/projects
mkdir week-12-agent-from-scratch && cd week-12-agent-from-scratch
git init
git add .
git commit -m "Week 12: Agent Loop from Scratch - raw ReAct implementation"
git remote add origin https://github.com/YOUR_USERNAME/week-12-agent-from-scratch.git
git push -u origin main
```

**Push your:**
- `tools.py` (tool definitions and executors)
- `agent.py` (core ReAct loop)
- `agent_with_logging.py` (logging version)
- `error_handling.py` (robust error handling)
- `agent_with_timeout.py` (timeout per iteration)
- `test_agent.py` (test harness)
- `.env.example`
- `README.md` (explains the loop)
