# Week 13: LangGraph Agents — The Production Framework

**Objective:** Build stateful agents using LangGraph. Add memory, checkpoints, and conditional routing.

**Time Estimate:** 10 hours

## Theory (1 hour)

LangGraph is LangChain's agent framework. It takes the raw loop from Week 12 and adds:
- **State Management:** Typed state (not just messages)
- **Conditional Edges:** "If search returned nothing, ask user to clarify"
- **Checkpoints:** Pause and resume agent execution
- **Human-in-the-Loop:** "Ask user before writing files"
- **Persistence:** Save state to disk/database

vs. Week 12 (raw loop): More flexible but verbose. LangGraph: Less flexible but production-ready.

**Essential Reading:**
- LangChain Academy — Intro to LangGraph: https://academy.langchain.com/courses/intro-to-langgraph
- LangGraph Concepts: https://langchain-ai.github.io/langgraph/concepts/low_level/

**Key Insight:** LangGraph is a state machine. Define nodes (functions), edges (transitions), and let it handle scheduling.

---

## Library Setup

```bash
pip install langgraph langchain langchain-openai
pip install tavily-python python-dotenv
pip install typing-extensions
```

---

## Project: Web Research Agent with Memory and Checkpoints

You'll build a research agent that remembers previous conversations and pauses for human approval.

### Step 1: Define AgentState with TypedDict

```python
# agent_state.py
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
import operator


class AgentState(TypedDict):
    """Define the state that flows through the agent graph"""
    messages: Annotated[Sequence[BaseMessage], operator.add]
    # operator.add means: new messages are APPENDED, not replaced
    search_results: dict
    final_answer: str
    user_approved_action: bool


# Example state creation
initial_state = AgentState(
    messages=[
        HumanMessage(content="Research Python web frameworks and compare them")
    ],
    search_results={},
    final_answer="",
    user_approved_action=False
)

print(f"Initial state: {initial_state}")
```

**Why:** TypedDict makes state type-safe. `Annotated[..., operator.add]` ensures messages accumulate, not overwrite.

### Step 2: Create tool nodes (search_web, read_page)

```python
# tools.py
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool
import json

# Initialize Tavily search
tavily_search = TavilySearchResults(
    max_results=3,
    include_answer=True
)


@tool
def search_web(query: str) -> str:
    """Search the web for information"""
    results = tavily_search.invoke({"query": query})
    return json.dumps(results, indent=2)


@tool
def read_page(url: str) -> str:
    """Read full content from a webpage (simplified)"""
    # In production, use requests + BeautifulSoup or Playwright
    try:
        import requests
        from bs4 import BeautifulSoup

        response = requests.get(url, timeout=10)
        soup = BeautifulSoup(response.content, 'html.parser')

        # Extract main content
        text = soup.get_text(separator='\n', strip=True)
        return text[:2000]  # First 2000 chars

    except Exception as e:
        return f"Failed to read page: {str(e)}"


tools = [search_web, read_page]

# Get tool schema for LLM
tool_schemas = [tool.to_dict() for tool in tools]
print("Tool schemas defined")
```

**Why:** LangChain tools automatically format as JSON schemas for the LLM.

### Step 3: Build a state graph with conditional edges

```python
# graph.py
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from agent_state import AgentState
from tools import tools, tool_schemas
import json

# Initialize LLM with tools
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

llm_with_tools = llm.bind_tools(tools)

# Define nodes

def agent_node(state: AgentState) -> dict:
    """LLM reasoning step"""
    # Add system context
    system_prompt = """You are a research assistant.
    Use the search_web tool to find information.
    If you need to read a full page, use read_page.
    After gathering enough information, provide a final answer.
    Be concise and cite sources."""

    messages = state["messages"]

    # Call LLM
    response = llm_with_tools.invoke(messages)

    # Return state update
    return {"messages": [response]}


def search_node(state: AgentState) -> dict:
    """Execute search tools"""
    # Get last message (from agent)
    last_message = state["messages"][-1]

    # Extract tool calls
    tool_calls = getattr(last_message, "tool_calls", [])

    if not tool_calls:
        return {}

    # Execute each tool call
    tool_results = []

    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        tool_input = tool_call["args"]

        # Find and execute tool
        for tool in tools:
            if tool.name == tool_name:
                result = tool.invoke(tool_input)
                tool_results.append(
                    ToolMessage(
                        content=result,
                        tool_call_id=tool_call["id"],
                        name=tool_name
                    )
                )
                break

    return {"messages": tool_results}


def should_continue(state: AgentState) -> str:
    """Routing logic: continue searching or finish?"""
    messages = state["messages"]
    last_message = messages[-1]

    # If LLM has tool calls, continue
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    # Otherwise, finish
    return "end"


# Build graph
graph_builder = StateGraph(AgentState)

# Add nodes
graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", search_node)

# Add edges
graph_builder.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        "end": END
    }
)

# Tools always go back to agent for reflection
graph_builder.add_edge("tools", "agent")

# Set entry point
graph_builder.set_entry_point("agent")

# Compile graph
graph = graph_builder.compile()

print("Graph compiled successfully")
print(graph.get_graph().draw_ascii())  # Visualize graph structure
```

**Why:** Conditional edges let the agent decide when to finish. This is cleaner than the raw loop.

### Step 4: Add human-in-the-loop checkpoint (pause before writing files)

```python
# graph_with_checkpoint.py
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, END

# Define a write_file node that pauses
def human_approval_node(state: AgentState) -> dict:
    """Pause and wait for human approval"""
    last_message = state["messages"][-1]

    # Check if last message contains write intent
    if hasattr(last_message, "content") and "write" in last_message.content.lower():
        # Return state but don't proceed
        return {
            "user_approved_action": False  # Waiting for approval
        }

    return {"user_approved_action": True}


def should_write_file(state: AgentState) -> str:
    """Check if human approved the action"""
    if state.get("user_approved_action"):
        return "approved"
    return "waiting"


# Build graph with checkpoint
graph_builder = StateGraph(AgentState)

graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", search_node)
graph_builder.add_node("human", human_approval_node)

# Add conditional for human approval
graph_builder.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        "write": "human",
        "end": END
    }
)

graph_builder.add_edge("tools", "agent")
graph_builder.add_edge("human", END)

graph_builder.set_entry_point("agent")

# Compile with checkpoint (persists to SQLite)
checkpointer = SqliteSaver(db_path="agent_checkpoints.db")

graph_with_checkpoint = graph_builder.compile(checkpointer=checkpointer)

# Usage: run with checkpoint
from uuid import uuid4

thread_id = str(uuid4())

initial_input = {
    "messages": [HumanMessage(content="Research and summarize Python frameworks")],
    "search_results": {},
    "final_answer": "",
    "user_approved_action": False
}

# Run
config = {"configurable": {"thread_id": thread_id}}

for event in graph_with_checkpoint.stream(initial_input, config):
    print(f"Event: {event}")
    # If we hit human approval, pause here
    # User would approve in UI, then call graph.stream() again with same thread_id

print(f"Thread ID: {thread_id} (save this to resume later)")
```

**Why:** Checkpoints enable pause/resume. Users can review before the agent writes files.

### Step 5: Add memory — agent remembers previous conversations

```python
# agent_with_memory.py
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from agent_state import AgentState
from langgraph.checkpoint.sqlite import SqliteSaver

# Enhanced agent with memory
def memory_aware_agent_node(state: AgentState) -> dict:
    """Agent that uses conversation history"""
    messages = state["messages"]

    # Build context from previous messages
    previous_queries = []
    for msg in messages[:-1]:  # All except current
        if isinstance(msg, HumanMessage):
            previous_queries.append(msg.content)

    # Add system message with context
    system_msg = SystemMessage(content=f"""You are a research assistant with memory.
    Previous questions in this conversation:
    {json.dumps(previous_queries[-5:], indent=2)}  # Last 5 questions

    Use this context to avoid repeating work and to build on previous research.""")

    messages_with_context = [system_msg] + list(messages)

    # Call LLM
    response = llm_with_tools.invoke(messages_with_context)

    return {"messages": [response]}


# In practice, use LangChain's built-in message history
from langchain.memory import ChatMessageHistory

class ConversationMemory:
    def __init__(self):
        self.history = ChatMessageHistory()

    def add_message(self, message):
        self.history.add_message(message)

    def get_context(self, last_k=5):
        """Get last k messages as context"""
        messages = self.history.messages
        return messages[-last_k:] if len(messages) > last_k else messages


# Usage
memory = ConversationMemory()

# First conversation
messages1 = [HumanMessage(content="What are Python web frameworks?")]
for msg in messages1:
    memory.add_message(msg)

# Second conversation (agent remembers the first)
messages2 = [HumanMessage(content="How does Django compare to FastAPI?")]
for msg in messages2:
    memory.add_message(msg)

print(f"Memory has {len(memory.history.messages)} messages")
```

**Why:** Memory prevents the agent from repeating research. Saves API calls.

### Step 6: Test with 5 research topics, track token usage

```python
# test_agent.py
from langchain_core.messages import HumanMessage
from agent_state import AgentState

test_topics = [
    "Compare Python web frameworks: Django, FastAPI, Flask",
    "What is retrieval-augmented generation (RAG)?",
    "Explain LangChain vs LangGraph",
    "How does semantic search work?",
    "What are embeddings in machine learning?",
]

total_tokens = 0

for i, topic in enumerate(test_topics, 1):
    print(f"\n{'='*70}")
    print(f"Query {i}: {topic}")
    print(f"{'='*70}\n")

    initial_state = AgentState(
        messages=[HumanMessage(content=topic)],
        search_results={},
        final_answer="",
        user_approved_action=False
    )

    # Run agent
    for output in graph.stream(initial_state):
        # Track tokens from response
        if "agent" in output:
            last_msg = output["agent"]["messages"][-1]
            if hasattr(last_msg, "response_metadata"):
                usage = last_msg.response_metadata.get("usage", {})
                tokens = usage.get("total_tokens", 0)
                total_tokens += tokens
                print(f"Tokens used: {tokens}")

print(f"\nTotal tokens across {len(test_topics)} queries: {total_tokens}")
print(f"Average per query: {total_tokens / len(test_topics):.0f}")
```

**Why:** Token tracking reveals where cost is going.

### Step 7: Add error handling at each node (retry logic, fallback)

```python
# error_handling.py
from langchain.callbacks.manager import CallbackManagerForToolRun
from typing import Optional
import time

def search_node_with_retry(state: AgentState) -> dict:
    """Execute search with retry logic"""
    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", [])

    tool_results = []

    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        tool_input = tool_call["args"]

        # Retry up to 3 times
        for attempt in range(3):
            try:
                for tool in tools:
                    if tool.name == tool_name:
                        result = tool.invoke(tool_input)
                        tool_results.append(
                            ToolMessage(
                                content=result,
                                tool_call_id=tool_call["id"],
                                name=tool_name
                            )
                        )
                        break
                break  # Success, exit retry loop

            except Exception as e:
                if attempt < 2:
                    print(f"Attempt {attempt+1} failed, retrying in 2s...")
                    time.sleep(2)
                else:
                    # All retries exhausted
                    tool_results.append(
                        ToolMessage(
                            content=f"Tool failed after 3 attempts: {str(e)}",
                            tool_call_id=tool_call["id"],
                            name=tool_name
                        )
                    )

    return {"messages": tool_results}


# Conditional that checks for failure
def should_retry(state: AgentState) -> str:
    """Check if last message indicates failure"""
    last_message = state["messages"][-1]

    if hasattr(last_message, "content"):
        if "failed" in last_message.content.lower():
            return "fallback"

    return "continue"


def fallback_node(state: AgentState) -> dict:
    """Fallback: ask user for help"""
    return {
        "messages": [
            AIMessage(content="I encountered an error. Could you provide more specific information?")
        ]
    }
```

**Why:** Real agents fail. Retry + fallback = resilience.

### Step 8: Compare with Week 12 scratch agent

```python
# comparison.py
"""
Week 12 (Scratch):
- Explicit loop: while iteration < max
- Manual message management
- Direct tool execution
- Manual error handling

Week 13 (LangGraph):
- Graph-based execution
- State machine routing
- Automatic checkpointing
- Built-in node scheduling
- Easier to test/debug
- Easier to add human-in-the-loop

Same power, but Week 13 is:
- Production-ready
- Easier to scale
- Easier to add middleware (logging, monitoring)
- Easier to test individual nodes
"""

# Run same task with both agents
from agent_scratch_week12 import ReActAgent as ScratchAgent
from graph import graph as LangGraphAgent

task = "Research Python web frameworks and save a comparison"

print("Week 12 Scratch Agent:")
scratch = ScratchAgent(verbose=False)
scratch_result = scratch.run(task)
print(f"Result: {scratch_result[:100]}...\n")

print("Week 13 LangGraph Agent:")
langgraph_result = None
for output in LangGraphAgent.stream(initial_state):
    final_msg = output.get("agent", {}).get("messages", [])
    if final_msg:
        langgraph_result = final_msg[-1].content

print(f"Result: {langgraph_result[:100] if langgraph_result else 'N/A'}...\n")

print("Comparison:")
print("- Both solve the same task")
print("- LangGraph is easier to extend (add checkpoints, logging, etc.)")
print("- Week 12 taught you the core loop; Week 13 teaches you production structure")
```

**Why:** Understanding both perspectives makes you a better engineer.

---

## What You'll Understand After This Week

- TypedDict state management (vs. raw messages)
- State graph construction (nodes, edges, conditionals)
- Operator annotations for state accumulation
- Checkpointing for pause/resume
- Memory management in agents
- Node-level error handling and retry
- When to use conditional vs. standard edges
- How LangGraph compiles to a state machine

---

## Common Mistakes

1. **Forgetting `operator.add` in state annotation** — Messages get overwritten instead of accumulated. Use `Annotated[..., operator.add]`.
2. **Not returning state updates from nodes** — Each node must return a dict that matches AgentState keys.
3. **Circular edges** — Creating a loop where nodes call each other infinitely. Always define clear exit conditions.
4. **Losing tool results in message flow** — If a tool node doesn't return messages, the agent can't learn from results.

---

## GitHub Setup

```bash
cd ~/projects
mkdir week-13-langgraph-agent && cd week-13-langgraph-agent
git init
git add .
git commit -m "Week 13: LangGraph Agent - stateful, checkpointed, production-ready"
git remote add origin https://github.com/YOUR_USERNAME/week-13-langgraph-agent.git
git push -u origin main
```

**Push your:**
- `agent_state.py` (TypedDict state definition)
- `tools.py` (tool definitions)
- `graph.py` (state machine definition)
- `graph_with_checkpoint.py` (checkpoint version)
- `agent_with_memory.py` (memory integration)
- `error_handling.py` (retry + fallback logic)
- `test_agent.py` (test harness with token tracking)
- `comparison.py` (Week 12 vs Week 13 analysis)
- `README.md` (graph structure explanation)
