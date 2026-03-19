# Week 6: Streaming + Web UI — Ship Your First AI App

## Topic
Streaming responses + building a chat UI with Streamlit — turning your code into a deployed web application.

## Why This Week?
Your assistant works. But it runs in the terminal. This week you build a real web UI where users interact with your AI. You'll see tokens arrive in real-time. You'll deploy it to the cloud for free. This is your first shipped AI product.

## Theory (1 hour)

1. **OpenAI Streaming docs**: https://platform.openai.com/docs/api-reference/streaming
   - How to request streaming responses
   - Reading tokens as they arrive
   - No waiting for full response

2. **Streamlit Chat elements**: https://docs.streamlit.io/develop/api-reference/chat
   - `st.chat_input()` — User input
   - `st.chat_message()` — Display messages
   - `st.write_stream()` — Render streaming text
   - `st.session_state` — Persist data across runs

3. **How Streaming Works**:
   - You set `stream=True` in the API call
   - Response comes back as an iterator of chunks
   - Each chunk is a partial response (1-10 tokens usually)
   - You display them immediately instead of waiting

## Library Setup

```bash
mkdir week-06-chat-app
cd week-06-chat-app
python -m venv venv
source venv/bin/activate

pip install streamlit openai python-dotenv
```

Create `.env`:
```
OPENAI_API_KEY=sk-...
```

## Project: Full Chat App with Streaming + Streamlit

You're building a chat web app. By the end:
- Chat interface with message history
- Streaming responses (live token arrival)
- Model selector dropdown
- Temperature slider
- System prompt editor
- Token counting and cost display
- Optional: integrate your Week 5 tools
- Deploy to Streamlit Cloud (free)

### Step 1: Create a basic Streamlit chat interface

Create `app.py`:

```python
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Chat with Claude", layout="wide")
st.title("Chat Assistant")

client = OpenAI()

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("What would you like to ask?"):
    # Add user message to history and display
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get assistant response
    with st.chat_message("assistant"):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=st.session_state.messages
        )
        assistant_message = response.choices[0].message.content
        st.markdown(assistant_message)

    # Add to history
    st.session_state.messages.append({"role": "assistant", "content": assistant_message})
```

Run it:
```bash
streamlit run app.py
```

You'll see a web interface. Type a message. It works. But it's not streaming yet.

### Step 2: Connect to OpenAI with stream=True

Update the response part:

```python
if prompt := st.chat_input("What would you like to ask?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=st.session_state.messages,
            stream=True  # Add this
        )

        # Collect full response for history
        full_response = ""
        for chunk in stream:
            if chunk.choices[0].delta.content:
                full_response += chunk.choices[0].delta.content

        st.markdown(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})
```

This still collects the full response before displaying. Let's stream it live.

### Step 3: Use st.write_stream to show tokens as they arrive

```python
if prompt := st.chat_input("What would you like to ask?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=st.session_state.messages,
            stream=True
        )

        # Use write_stream to render tokens as they arrive
        def stream_generator():
            full_response = ""
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    full_response += content
                    yield content
            # Store in session state after streaming
            st.session_state.last_response = full_response

        st.write_stream(stream_generator())

    # Add to history (get from session state)
    if "last_response" in st.session_state:
        st.session_state.messages.append({
            "role": "assistant",
            "content": st.session_state.last_response
        })
```

Now you'll see tokens appearing in real-time. This is the wow moment.

### Step 4: Add conversation history with st.session_state

Already done above. `st.session_state.messages` persists across runs.

### Step 5: Add a sidebar with model selector, temperature slider, system prompt editor

```python
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Chat Assistant", layout="wide")
st.title("Chat Assistant")

client = OpenAI()

# ============ SIDEBAR ============
with st.sidebar:
    st.header("Settings")

    # Model selector
    model = st.selectbox(
        "Model",
        ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
        index=0
    )

    # Temperature slider
    temperature = st.slider(
        "Temperature (0=deterministic, 1.5=creative)",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.1
    )

    # System prompt editor
    system_prompt = st.text_area(
        "System Prompt",
        value="You are a helpful AI assistant.",
        height=150
    )

    # Clear history button
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# ============ CHAT ============
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("What would you like to ask?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Build messages with system prompt
    messages_to_send = [
        {"role": "system", "content": system_prompt}
    ] + st.session_state.messages[:-1]  # Exclude last user message (it's being processed)
    messages_to_send.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model=model,
            messages=messages_to_send,
            temperature=temperature,
            stream=True
        )

        def stream_generator():
            full_response = ""
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    full_response += content
                    yield content
            st.session_state.last_response = full_response

        st.write_stream(stream_generator())

    if "last_response" in st.session_state:
        st.session_state.messages.append({
            "role": "assistant",
            "content": st.session_state.last_response
        })
```

Now users can control temperature, system prompt, and model selection.

### Step 6: Add token count and cost display in sidebar

```python
def count_tokens(text: str) -> int:
    """Rough token estimate"""
    return len(text) // 4

def estimate_cost(input_tokens: int, output_tokens: int, model: str) -> float:
    """Estimate API cost"""
    prices = {
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-3.5-turbo": {"input": 0.50, "output": 1.50}
    }
    price = prices.get(model, {"input": 0, "output": 0})
    return (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000

# In sidebar, after temperature slider:
with st.sidebar:
    st.divider()
    st.subheader("Token Usage")

    total_input = sum(count_tokens(m["content"]) for m in st.session_state.messages if m["role"] == "user")
    total_output = sum(count_tokens(m["content"]) for m in st.session_state.messages if m["role"] == "assistant")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Input tokens", total_input)
    with col2:
        st.metric("Output tokens", total_output)

    cost = estimate_cost(total_input, total_output, model)
    st.metric("Estimated cost", f"${cost:.6f}")
```

### Step 7: Integrate tools from Week 5 (optional)

If you completed Week 5, you can add tool-calling:

```python
# At top
from functions import get_stock_price, calculate, get_weather
from tools import TOOLS

# In chat section, replace the API call with:
with st.chat_message("assistant"):
    response = client.chat.completions.create(
        model=model,
        messages=messages_to_send,
        temperature=temperature,
        stream=True,
        tools=TOOLS,  # Add this
        tool_choice="auto"
    )

    # Handle tool calls and streaming
    # (More complex; see Week 5 for details)
```

### Step 8: Deploy to Streamlit Cloud (free)

1. Push your code to GitHub:
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin https://github.com/yourname/week-06-chat-app
   git push -u origin main
   ```

2. Go to https://share.streamlit.io

3. Click "New app"

4. Select your GitHub repo, branch, and main file (app.py)

5. Click "Deploy"

6. Streamlit will ask for your OPENAI_API_KEY. Add it as a secret.

7. Your app is live at a public URL.

Share the URL. Anyone can use it.

## Complete Working App

Here's the full `app.py`:

```python
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Chat Assistant", layout="wide")
st.title("Chat Assistant")

client = OpenAI()

def count_tokens(text: str) -> int:
    return len(text) // 4

def estimate_cost(input_tokens: int, output_tokens: int, model: str) -> float:
    prices = {
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-3.5-turbo": {"input": 0.50, "output": 1.50}
    }
    price = prices.get(model, {"input": 0, "output": 0})
    return (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000

# Sidebar
with st.sidebar:
    st.header("Settings")

    model = st.selectbox(
        "Model",
        ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
        index=0
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.1
    )

    system_prompt = st.text_area(
        "System Prompt",
        value="You are a helpful AI assistant.",
        height=150
    )

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Usage")

    if "messages" in st.session_state:
        total_input = sum(count_tokens(m["content"]) for m in st.session_state.messages if m["role"] == "user")
        total_output = sum(count_tokens(m["content"]) for m in st.session_state.messages if m["role"] == "assistant")

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Input", total_input)
        with col2:
            st.metric("Output", total_output)

        cost = estimate_cost(total_input, total_output, model)
        st.metric("Cost", f"${cost:.6f}")

# Main chat
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("What would you like to ask?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    messages_to_send = [
        {"role": "system", "content": system_prompt}
    ] + [m for m in st.session_state.messages if m["role"] != "system"]

    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model=model,
            messages=messages_to_send,
            temperature=temperature,
            stream=True
        )

        def stream_generator():
            full_response = ""
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    full_response += content
                    yield content
            st.session_state.last_response = full_response

        st.write_stream(stream_generator())

    if "last_response" in st.session_state:
        st.session_state.messages.append({
            "role": "assistant",
            "content": st.session_state.last_response
        })
```

Add `.gitignore`:
```
.env
__pycache__/
*.pyc
.streamlit/secrets.toml
```

## GitHub Setup

README:

```markdown
# Week 6: Chat App with Streamlit

## Local Development
```bash
pip install -r requirements.txt
streamlit run app.py
```

Then visit http://localhost:8501

## Features
- Streaming responses (see tokens arrive in real-time)
- Model selector (gpt-4o-mini, gpt-4o, gpt-3.5-turbo)
- Temperature control
- Custom system prompts
- Token counting and cost estimation
- Conversation history

## Deploy to Streamlit Cloud
1. Push to GitHub
2. Go to https://share.streamlit.io
3. Create "New app" from repo
4. Add OPENAI_API_KEY as secret
5. App is live in <2 minutes

## Next Steps
- Integrate Week 5 tools
- Add file upload for context
- Build multi-tab app
```

## What You'll Understand After This Week

- How streaming works (tokens arriving in real-time)
- Streamlit fundamentals (chat elements, session state, sidebar)
- Building and deploying a web app in an afternoon
- Cost tracking for LLM APIs
- How to make UIs that feel responsive
- Session state and state management in Streamlit

## Common Mistakes

1. **Blocking on the full response** — If you wait for the full response before displaying, users see nothing. Use streaming and `st.write_stream()` for instant feedback.

2. **Not saving to session_state** — Your chat history disappears on rerun if you don't use `st.session_state`. Always persist important data there.

3. **Forgetting system_prompt in messages** — Many people build UI to edit system prompt but forget to include it in the messages sent to the API.

4. **Token counting is wrong** — "1 token = 4 characters" is a rough approximation. Real token counts are slightly different (use OpenAI's tokenizer if precision matters). But for a cost estimate, it's good enough.
