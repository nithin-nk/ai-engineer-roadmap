# Week 15: Multi-Agent Systems with CrewAI

**Objective:** Build specialized agents that collaborate on complex tasks. Understand agent communication and task context passing.

**Time Estimate:** 10 hours

## Theory (1 hour)

A single agent is powerful. Multiple specialized agents are more powerful:
- **Researcher** agent: Finds information, doesn't write
- **Writer** agent: Writes well, depends on Researcher's findings
- **Editor** agent: Polishes the output, suggests improvements

Agents communicate through **task context**. Each task receives outputs from previous tasks.

**CrewAI** is a framework for multi-agent collaboration. It handles:
- Agent orchestration (who runs when)
- Context passing (previous task outputs → next task inputs)
- Sequential and parallel task execution
- Cost tracking per agent

**Essential Reading:**
- CrewAI Quickstart: https://docs.crewai.com/quickstart
- LangGraph Multi-Agent Networks: https://langchain-ai.github.io/langgraph/concepts/multi_agent/

**Key Insight:** Multi-agent > Single agent. Specialization + collaboration = better results.

---

## Library Setup

```bash
pip install crewai crewai-tools
pip install langchain langchain-openai
pip install python-dotenv tavily-python
```

Create `.env`:
```
OPENAI_API_KEY=sk-...
TAVILY_API_KEY=tvly-...
```

---

## Project: Blog Writing Crew (Researcher → Writer → Editor)

Three specialized agents collaborate to research, write, and edit a blog post.

### Step 1: Define 3 agents (Researcher, Writer, Editor) with roles, goals, backstories

```python
# crew_setup.py
from crewai import Agent, Task, Crew
from crewai_tools import tool

# Define agents with personality and expertise

researcher = Agent(
    role="Senior Researcher",
    goal="Uncover and synthesize the most relevant information on a topic",
    backstory="""You are an expert researcher with 10+ years of experience.
    You excel at finding credible sources, verifying facts, and organizing information.
    You provide comprehensive, well-cited research that writers can build upon.""",
    verbose=True,
    allow_delegation=False,  # This agent doesn't delegate to others
    tools=[search_tool]  # Will define below
)

writer = Agent(
    role="Technical Writer",
    goal="Write engaging, clear blog posts based on research",
    backstory="""You are a skilled technical writer known for clarity and engagement.
    You turn complex research into compelling narratives.
    You structure posts with clear introductions, examples, and conclusions.""",
    verbose=True,
    allow_delegation=False,
    tools=[]  # Writer doesn't need tools, just receives research
)

editor = Agent(
    role="Content Editor",
    goal="Polish and improve blog posts for publication quality",
    backstory="""You are a meticulous editor with an eye for detail.
    You improve clarity, fix grammatical issues, and enhance flow.
    You ensure the post is publication-ready.""",
    verbose=True,
    allow_delegation=False,
    tools=[]  # Editor works on the text, doesn't need external tools
)

print("✅ Agents defined:")
print(f"  - {researcher.role}")
print(f"  - {writer.role}")
print(f"  - {editor.role}")
```

**Why:** Agent roles/goals/backstories guide behavior. The LLM "becomes" that agent.

### Step 2: Define 3 sequential tasks with context passing

```python
# tasks.py
from crewai import Task

# Task 1: Research
research_task = Task(
    description="""Research the topic: {topic}
    Find at least 5 credible sources.
    Organize findings into:
    - Key facts
    - Recent developments
    - Expert opinions
    - Relevant statistics""",
    expected_output="A comprehensive research report with citations",
    agent=researcher
)

# Task 2: Write blog post (receives research_task output)
writing_task = Task(
    description="""Write a blog post based on the research provided.
    Structure:
    1. Compelling introduction
    2. 3-4 main sections with examples
    3. Conclusion with actionable takeaways
    Length: 800-1200 words
    Target audience: Software engineers (assume intermediate knowledge)

    Research to use:
    {research_output}""",
    expected_output="A complete, well-structured blog post",
    agent=writer,
    context=[research_task]  # This task depends on research_task output
)

# Task 3: Edit (receives writing_task output)
editing_task = Task(
    description="""Edit the blog post for publication.
    Check for:
    - Grammar and spelling
    - Clarity and flow
    - Consistency in tone
    - Readability

    Blog post:
    {blog_post}

    Provide:
    1. Edited version
    2. List of changes made
    3. Quality score (1-10)""",
    expected_output="Polished blog post ready for publication",
    agent=editor,
    context=[writing_task]  # This task depends on writing_task output
)

print("✅ Tasks defined (sequential with context passing)")
```

**Why:** `context=[previous_task]` chains task outputs. Data flows: Research → Writer → Editor.

### Step 3: Create and run the Crew in verbose mode

```python
# main.py
from crewai import Agent, Task, Crew
from crew_setup import researcher, writer, editor
from tasks import research_task, writing_task, editing_task

# Create the crew
crew = Crew(
    agents=[researcher, writer, editor],
    tasks=[research_task, writing_task, editing_task],
    verbose=True,  # Shows each step
    memory=True  # Crew remembers between tasks
)

# Run the crew
result = crew.kickoff(inputs={"topic": "Retrieval Augmented Generation (RAG) in 2025"})

print("\n" + "="*70)
print("FINAL BLOG POST:")
print("="*70)
print(result)
```

**Why:** Verbose mode lets you see the crew collaborate in real-time.

### Step 4: Add a search tool for the Researcher

```python
# tools.py
from crewai_tools import tool
from tavily import TavilyClient

tavily = TavilyClient()

@tool
def search_web(query: str) -> str:
    """
    Search the web for information using Tavily.
    Returns top results with snippets.
    """
    try:
        results = tavily.search(
            query=query,
            max_results=5,
            include_answer=True
        )

        output = f"Search results for '{query}':\n\n"

        if "answer" in results:
            output += f"Summary: {results['answer']}\n\n"

        output += "Sources:\n"
        for i, result in enumerate(results.get("results", []), 1):
            output += f"{i}. {result['title']}\n"
            output += f"   URL: {result['url']}\n"
            output += f"   {result['content']}\n\n"

        return output

    except Exception as e:
        return f"Search failed: {str(e)}"


# Use in researcher agent
researcher_with_tools = Agent(
    role="Senior Researcher",
    goal="Uncover and synthesize information",
    backstory="Expert researcher with 10+ years experience",
    verbose=True,
    tools=[search_web]  # Add tool here
)
```

**Why:** Agents need tools to access external information. Tavily is fast and reliable.

### Step 5: Track costs — how many API calls did each agent make?

```python
# cost_tracking.py
from crewai import Agent, Task, Crew
import json

class CostTracker:
    def __init__(self):
        self.costs = {
            "researcher": {"calls": 0, "tokens": 0, "cost": 0},
            "writer": {"calls": 0, "tokens": 0, "cost": 0},
            "editor": {"calls": 0, "tokens": 0, "cost": 0},
        }

    def log_agent_call(self, agent_name: str, tokens: int, model: str = "gpt-4o-mini"):
        """Log API call cost"""
        # gpt-4o-mini pricing: ~$0.15/1M tokens
        cost_per_token = 0.15 / 1_000_000

        self.costs[agent_name]["calls"] += 1
        self.costs[agent_name]["tokens"] += tokens
        self.costs[agent_name]["cost"] += tokens * cost_per_token

    def print_summary(self):
        """Print cost summary"""
        print("\n📊 Cost Summary:")
        print("="*50)

        total_tokens = 0
        total_cost = 0

        for agent, metrics in self.costs.items():
            total_tokens += metrics["tokens"]
            total_cost += metrics["cost"]

            print(f"\n{agent.upper()}:")
            print(f"  Calls: {metrics['calls']}")
            print(f"  Tokens: {metrics['tokens']:,}")
            print(f"  Cost: ${metrics['cost']:.4f}")

        print(f"\nTOTAL:")
        print(f"  Tokens: {total_tokens:,}")
        print(f"  Cost: ${total_cost:.4f}")

    def save_report(self, filename: str = "costs.json"):
        """Save cost report to file"""
        with open(filename, "w") as f:
            json.dump(self.costs, f, indent=2)
        print(f"\nCost report saved to {filename}")


# Usage with crew execution
tracker = CostTracker()

# After each agent runs, log tokens
# In production, hook into LangChain callbacks to auto-track

tracker.log_agent_call("researcher", tokens=2500)  # Researcher does 5 searches
tracker.log_agent_call("writer", tokens=3000)      # Writer generates long post
tracker.log_agent_call("editor", tokens=1500)      # Editor polishes

tracker.print_summary()
tracker.save_report()
```

**Why:** Cost awareness prevents expensive surprises. Track which agents are expensive.

### Step 6: Experiment: change agent descriptions, see how output quality changes

```python
# ab_testing.py
from crewai import Agent, Task, Crew
import json

def run_crew_variant(researcher_backstory: str, topic: str) -> dict:
    """Run crew with different researcher backstory, measure quality"""

    researcher = Agent(
        role="Senior Researcher",
        goal="Uncover information",
        backstory=researcher_backstory,
        verbose=False
    )

    # ... define writer, editor, tasks ...

    crew = Crew(agents=[researcher, writer, editor], tasks=[...])
    result = crew.kickoff(inputs={"topic": topic})

    return {
        "backstory": researcher_backstory,
        "output": result,
        "length": len(result),
    }


# Test different researcher backstories
backstories = [
    "You are an expert researcher.",
    """You are a PhD researcher with 15 years of experience.
    You are meticulous, cite sources carefully, and prioritize accuracy over brevity.
    You provide context and nuance.""",
    """You are a research intern with 6 months of experience.
    You find basic information quickly but may miss nuance."""
]

topic = "Kubernetes in 2025"

results = []
for backstory in backstories:
    print(f"\nTesting backstory: {backstory[:50]}...")
    result = run_crew_variant(backstory, topic)
    results.append(result)

# Compare outputs
print("\n" + "="*70)
print("OUTPUT LENGTH COMPARISON:")
print("="*70)

for result in results:
    print(f"\nBackstory: {result['backstory'][:50]}...")
    print(f"Output length: {result['length']} chars")

# Insight: Better backstories → better outputs
print("\nInsight: More detailed, expert backstories produce more thorough research.")
```

**Why:** Agent prompts matter. Even small changes in backstory affect output quality.

### Step 7: Add a 4th agent (Fact Checker) before publishing

```python
# fact_checker.py
from crewai import Agent, Task, Crew

fact_checker = Agent(
    role="Fact Checker",
    goal="Verify claims and catch errors before publication",
    backstory="""You are a rigorous fact-checker known for catching errors.
    You verify statistics, quotes, and claims against authoritative sources.
    You flag uncertain or unverified claims for further review.""",
    verbose=True,
    tools=[search_web]  # Use search to verify facts
)

fact_checking_task = Task(
    description="""Fact-check the blog post.
    For each major claim:
    1. Verify the fact
    2. Check the source quality
    3. Flag anything uncertain
    4. Suggest corrections if needed

    Blog post to check:
    {blog_post}""",
    expected_output="Fact-check report with verified claims and flagged errors",
    agent=fact_checker,
    context=[editing_task]  # Fact-check the edited post
)

# Updated crew with fact checker
crew_with_factcheck = Crew(
    agents=[researcher, writer, editor, fact_checker],
    tasks=[research_task, writing_task, editing_task, fact_checking_task],
    verbose=True
)

result = crew_with_factcheck.kickoff(inputs={"topic": "RAG in 2025"})
print("Final verified blog post:\n", result)
```

**Why:** Fact-checking catches hallucinations before publication. Critical for accuracy.

### Step 8: Compare CrewAI vs LangGraph for the same task

```python
# comparison.py
"""
SAME TASK: Research topic → Write blog post → Edit

CREWAI APPROACH (Week 15):
- High-level: Define agents and tasks, crew orchestrates
- Easy to use: Minimal boilerplate
- Good for: Specialized agents with clear roles
- Limitation: Less control over agent reasoning

LANGGRAPH APPROACH (Week 13):
- Low-level: Define states, nodes, edges explicitly
- Flexible: Full control over state and routing
- Good for: Complex workflows with custom logic
- Drawback: More code to write

PERFORMANCE:
CrewAI: 3 agents × 3000 tokens each = ~9000 tokens, ~$0.15
LangGraph: 3 sequential nodes = same tokens, same cost (if config same)

SIMPLICITY:
CrewAI wins: Agent definition + task definition + crew.kickoff()
LangGraph: State + nodes + edges + graph.compile()

EXTENSIBILITY:
LangGraph wins: Can add custom routing, error handling, human-in-the-loop
CrewAI: Limited by framework

WHEN TO USE WHAT:
- CrewAI: When agents have clear roles (researcher, writer, editor)
- LangGraph: When you need custom control (conditional execution, retries)
- Hybrid: Use CrewAI agents inside LangGraph nodes for best of both

For this task (blog writing):
- CrewAI is simpler and sufficient
- LangGraph would give more control but require more code
"""

import time

# CrewAI timing
start = time.time()
# ... run crew ...
crewai_time = time.time() - start

# LangGraph timing (if implemented same way)
# ... run graph ...
langgraph_time = time.time() - start

print(f"CrewAI: {crewai_time:.1f}s (cleaner code)")
print(f"LangGraph: {langgraph_time:.1f}s (more control)")
print(f"\nBoth produce similar results. Choose based on complexity of workflow.")
```

**Why:** Different tools for different jobs. CrewAI is simpler for clear agent roles.

---

## What You'll Understand After This Week

- Multi-agent collaboration vs single-agent approaches
- Agent roles, goals, and backstories (how they affect behavior)
- Task context passing (chaining outputs)
- Crew orchestration (sequential and parallel task execution)
- Cost tracking per agent
- How agent description affects output quality
- Quality gates (fact-checking before publication)
- CrewAI vs LangGraph trade-offs

---

## Common Mistakes

1. **Overlapping agent roles** — If agents have similar goals, they compete. Make roles distinct.
2. **Not passing context between tasks** — `context=[previous_task]` is critical. Without it, later agents don't see earlier results.
3. **Forgetting tools for agents that need them** — Researcher needs search; Writer/Editor don't.
4. **Verbose=True in production** — It's useful for testing but noisy. Set to False for production.

---

## GitHub Setup

```bash
cd ~/projects
mkdir week-15-multi-agent-crewai && cd week-15-multi-agent-crewai
git init
git add .
git commit -m "Week 15: Multi-agent systems with CrewAI - specialized agent collaboration"
git remote add origin https://github.com/YOUR_USERNAME/week-15-multi-agent-crewai.git
git push -u origin main
```

**Push your:**
- `crew_setup.py` (agent definitions)
- `tasks.py` (task definitions)
- `tools.py` (search tool)
- `main.py` (crew creation and execution)
- `cost_tracking.py` (cost monitoring)
- `ab_testing.py` (experiment with agent descriptions)
- `fact_checker.py` (quality gate)
- `comparison.py` (CrewAI vs LangGraph)
- `.env.example`
- `README.md` (how to run the crew)
