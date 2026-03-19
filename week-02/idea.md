# Week 2: Your First LLM API Call

## Topic
Talking to LLMs through their APIs — understanding how to send prompts and handle responses.

## Why This Week?
You don't run LLMs locally (yet). You call them via API. This week you learn the fundamental pattern: send a message, get a response, handle tokens and costs. You'll also see why conversation history matters.

## Theory (1 hour)

1. **OpenAI Chat Completions guide**: https://platform.openai.com/docs/guides/text-generation
   - Focus: How do I send a message? What does the response look like?
   - Key: `messages`, `model`, `temperature` parameters

2. **Anthropic Messages API**: https://docs.anthropic.com/en/api/messages
   - Same concept, slightly different API design
   - Anthropic is known for detailed docs; use them

3. **Key Concepts**:
   - **Tokens**: Words are split into "tokens" (roughly 1 token = 4 chars). Pricing is per token.
   - **System vs User messages**: System = instructions/context (doesn't count in some APIs), User = actual prompt
   - **Temperature**: 0 = deterministic (same input = same output), 1.5 = creative/random
   - **Message history**: Each call includes all previous messages to maintain context

## Library Setup

```bash
mkdir week-02-movie-chatbot
cd week-02-movie-chatbot
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install openai anthropic python-dotenv
```

## Create .env file

Create a `.env` file (use ONE of these APIs):

```
# Option A: OpenAI
OPENAI_API_KEY=sk-...your-key-here...

# Option B: Anthropic
ANTHROPIC_API_KEY=sk-ant-...your-key-here...
```

Get your key:
- OpenAI: https://platform.openai.com/account/api-keys
- Anthropic: https://console.anthropic.com/account/keys

**Don't commit .env to git.** Add to `.gitignore`:
```
.env
__pycache__/
*.pyc
```

## Project: Movie Recommendation Chatbot (CLI)

You're building a chatbot that recommends movies. By the end:
- Send messages and get responses
- Keep conversation history
- Track tokens and costs
- Save/load conversations
- Experiment with temperature and system prompts

### Step 1: Make your first API call (OpenAI version)

Create `chatbot_openai.py`:

```python
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI()

# Make a single API call
response = client.chat.completions.create(
    model="gpt-4o-mini",  # Use the cheaper model
    messages=[
        {"role": "user", "content": "What is Python?"}
    ]
)

print(response.choices[0].message.content)
```

Run it:
```bash
python chatbot_openai.py
```

You should see a response. You just called an LLM API. Celebrate.

### Step 1b: Anthropic version

Create `chatbot_anthropic.py`:

```python
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic()

# Make a single API call
message = client.messages.create(
    model="claude-3-5-sonnet-20241022",
    max_tokens=1024,
    messages=[
        {"role": "user", "content": "What is Python?"}
    ]
)

print(message.content[0].text)
```

### Step 2: Build a chat loop with message history

Update `chatbot_openai.py`:

```python
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI()
conversation_history = []

def chat(user_message):
    """Send a message and get a response"""
    # Add user message to history
    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    # Call API with full history
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=conversation_history
    )

    # Get response
    assistant_message = response.choices[0].message.content

    # Add to history
    conversation_history.append({
        "role": "assistant",
        "content": assistant_message
    })

    return assistant_message

# Run the chat loop
if __name__ == "__main__":
    print("Chat with the bot (type 'quit' to exit)")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "quit":
            break
        response = chat(user_input)
        print(f"Bot: {response}\n")
```

Run it and have a conversation. Notice how the bot remembers context across turns.

### Step 3: Add a system prompt to make it a movie expert

Add a system message at the start:

```python
def chat(user_message):
    """Send a message and get a response"""
    # On first turn, add system prompt
    if not conversation_history:
        conversation_history.append({
            "role": "system",
            "content": "You are an expert movie critic and recommendation specialist. You know film history, genres, and can recommend movies based on user preferences. Keep recommendations concise (2-3 sentences per movie)."
        })

    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=conversation_history
    )

    assistant_message = response.choices[0].message.content
    conversation_history.append({
        "role": "assistant",
        "content": assistant_message
    })

    return assistant_message
```

Now test: "I like sci-fi movies. Recommend something."

### Step 4: Add token counting and cost tracking

Add this helper:

```python
def count_tokens_in_messages(messages):
    """Rough estimate: 1 token ≈ 4 characters"""
    total_chars = sum(len(msg["content"]) for msg in messages)
    return total_chars // 4

def estimate_cost(input_tokens, output_tokens, model="gpt-4o-mini"):
    """Estimate cost for OpenAI models"""
    # These are approximate; check current pricing
    if model == "gpt-4o-mini":
        input_cost = input_tokens * 0.00015 / 1000
        output_cost = output_tokens * 0.0006 / 1000
    else:
        input_cost = output_cost = 0
    return input_cost + output_cost

def chat(user_message):
    if not conversation_history:
        conversation_history.append({
            "role": "system",
            "content": "You are an expert movie critic and recommendation specialist..."
        })

    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    input_tokens = count_tokens_in_messages(conversation_history)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=conversation_history
    )

    assistant_message = response.choices[0].message.content
    output_tokens = len(assistant_message) // 4

    conversation_history.append({
        "role": "assistant",
        "content": assistant_message
    })

    # Print cost info
    total_tokens = input_tokens + output_tokens
    cost = estimate_cost(input_tokens, output_tokens)
    print(f"[Tokens: {total_tokens} | Cost: ${cost:.6f}]")

    return assistant_message
```

### Step 5: Add conversation saving/loading

```python
import json
from datetime import datetime

def save_conversation(filename=None):
    """Save conversation to JSON file"""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"conversation_{timestamp}.json"

    with open(filename, "w") as f:
        json.dump(conversation_history, f, indent=2)
    print(f"Conversation saved to {filename}")
    return filename

def load_conversation(filename):
    """Load conversation from JSON file"""
    global conversation_history
    with open(filename, "r") as f:
        conversation_history = json.load(f)
    print(f"Loaded {len(conversation_history)} messages from {filename}")
```

In the main loop, handle `save` and `load` commands:

```python
if __name__ == "__main__":
    print("Chat with the bot (type 'quit' to exit, 'save' to save, 'load <file>' to load)")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "quit":
            save_conversation()
            break
        elif user_input.lower() == "save":
            save_conversation()
            continue
        elif user_input.lower().startswith("load "):
            filename = user_input[5:].strip()
            load_conversation(filename)
            continue

        response = chat(user_input)
        print(f"Bot: {response}\n")
```

### Step 6: Add a /reset command

```python
def reset():
    """Clear conversation history"""
    global conversation_history
    conversation_history = []
    print("Conversation reset.")

# In main loop:
elif user_input.lower() == "reset":
    reset()
    continue
```

### Step 7: Experiment with temperature

Update the API call:

```python
def chat(user_message, temperature=0.7):
    # ... existing code ...
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=conversation_history,
        temperature=temperature  # Add this
    )
    # ...
```

In main loop, add command:

```python
elif user_input.lower().startswith("temp "):
    temp_value = float(user_input[5:].strip())
    current_temp = temp_value
    print(f"Temperature set to {temp_value}")
    continue
```

Try:
- `temp 0` — asks the same question 3 times, notice answers are identical
- `temp 1.5` — same question, notice wild variation

### Step 8: Complete working script

Here's the full `chatbot_openai.py`:

```python
from openai import OpenAI
from dotenv import load_dotenv
import json
from datetime import datetime

load_dotenv()
client = OpenAI()

conversation_history = []
current_temp = 0.7

def count_tokens_in_messages(messages):
    total_chars = sum(len(msg["content"]) for msg in messages)
    return total_chars // 4

def estimate_cost(input_tokens, output_tokens):
    input_cost = input_tokens * 0.00015 / 1000
    output_cost = output_tokens * 0.0006 / 1000
    return input_cost + output_cost

def chat(user_message):
    global conversation_history, current_temp

    if not conversation_history:
        conversation_history.append({
            "role": "system",
            "content": "You are an expert movie critic and recommendation specialist. You know film history, genres, and can recommend movies based on user preferences."
        })

    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    input_tokens = count_tokens_in_messages(conversation_history)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=conversation_history,
        temperature=current_temp
    )

    assistant_message = response.choices[0].message.content
    output_tokens = len(assistant_message) // 4

    conversation_history.append({
        "role": "assistant",
        "content": assistant_message
    })

    total_tokens = input_tokens + output_tokens
    cost = estimate_cost(input_tokens, output_tokens)
    print(f"[Tokens: {total_tokens} | Cost: ${cost:.6f}]")

    return assistant_message

def save_conversation(filename=None):
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"conversation_{timestamp}.json"
    with open(filename, "w") as f:
        json.dump(conversation_history, f, indent=2)
    print(f"Saved to {filename}")

def load_conversation(filename):
    global conversation_history
    with open(filename, "r") as f:
        conversation_history = json.load(f)
    print(f"Loaded {len(conversation_history)} messages")

def reset():
    global conversation_history
    conversation_history = []
    print("Conversation reset.")

if __name__ == "__main__":
    print("Movie Chatbot (type 'quit', 'save', 'reset', 'temp <0-2>', 'load <file>')")
    while True:
        user_input = input("You: ").strip()

        if user_input.lower() == "quit":
            save_conversation()
            break
        elif user_input.lower() == "save":
            save_conversation()
        elif user_input.lower().startswith("load "):
            load_conversation(user_input[5:].strip())
        elif user_input.lower() == "reset":
            reset()
        elif user_input.lower().startswith("temp "):
            current_temp = float(user_input[5:].strip())
            print(f"Temperature: {current_temp}")
        else:
            response = chat(user_input)
            print(f"Bot: {response}\n")
```

## GitHub Setup

Create a README:

```markdown
# Week 2: Movie Recommendation Chatbot

## Setup
```bash
pip install openai anthropic python-dotenv
# Create .env with your API key
python chatbot_openai.py
```

## Commands
- `temp 0.5` — Set creativity level
- `save` — Save conversation to JSON
- `load conversation_20240115_120000.json` — Load previous conversation
- `reset` — Clear history
- `quit` — Exit and save

## Key Learnings
- How conversation history enables context awareness
- Token counting and cost tracking
- The effect of temperature on outputs
- Saving/loading state for persistent conversations
```

## What You'll Understand After This Week

- How to authenticate with an LLM API (API keys, .env files)
- The message-response pattern and conversation history
- System prompts vs user messages (and why they matter)
- Tokens, pricing, and how to estimate costs
- The difference between deterministic (temp=0) and creative (temp=1.5) outputs
- How to persist conversations

## Common Mistakes

1. **Committing .env to git** — Your API keys are credentials. Use .gitignore. Rotate keys if you do this.

2. **Not resetting conversation_history** — If you build a chatbot with multiple conversations, you'll leak context from one conversation to another. Reset properly.

3. **Forgetting that tokens have cost** — Every API call costs money. Even "free tier" has limits. Track tokens. The cost was trivial here, but at scale, it adds up.

4. **Temperature confusion** — temperature=0 means "always pick the highest probability token" (deterministic). temperature=2 means "very random." For most use cases, 0.7 is good.
