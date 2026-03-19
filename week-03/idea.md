# Week 3: Prompt Engineering That Actually Works

## Topic
Writing prompts that produce reliable, consistent outputs — moving from "hope and pray" to systematic design.

## Why This Week?
Your API calls work. But the outputs are inconsistent. One prompt gives great results, another is garbage. This week you learn the patterns that work: specificity, examples, structure. You'll see outputs change dramatically with the same model just by rewriting the prompt.

## Theory (1 hour)

1. **Anthropic's Interactive Prompt Engineering Tutorial**: https://github.com/anthropics/prompt-eng-interactive-tutorial
   - Chapters 1-4 are hands-on. Do them.
   - You'll see live A/B comparisons of prompts

2. **OpenAI Prompt Engineering Guide**: https://platform.openai.com/docs/guides/prompt-engineering
   - Tactics: be specific, use delimiters, ask for structured output, use examples

3. **Prompting Guide (techniques)**: https://www.promptingguide.ai/
   - Zero-shot vs few-shot
   - Chain-of-thought (ask the model to explain reasoning)
   - Role-playing (pretend to be an expert)

## Library Setup

```bash
mkdir week-03-email-writer
cd week-03-email-writer
python -m venv venv
source venv/bin/activate

pip install openai python-dotenv
```

Create `.env`:
```
OPENAI_API_KEY=sk-...
```

## Project: Email Writer — Tone and Audience Adaptation

You're building a tool that writes emails. By the end:
- Generate basic emails
- Change tone (formal, casual, persuasive, apologetic)
- Target different audiences (boss, client, colleague, friend)
- Use few-shot examples to improve quality
- Compare prompts side-by-side
- Show the power of prompt engineering

### Step 1: Build a basic email writer

Create `email_writer.py`:

```python
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()

def write_email(topic):
    """Generate a basic email about a topic"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": f"Write a professional email about {topic}"
        }],
        temperature=0.7
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    topic = "requesting a project deadline extension"
    email = write_email(topic)
    print(email)
```

Run it. The output is OK but generic.

### Step 2: Add tone control via system prompt

```python
def write_email(topic, tone="professional"):
    """Generate an email with specified tone"""

    tone_guidance = {
        "formal": "Use formal business language, proper titles, and respectful tone.",
        "casual": "Use conversational, friendly language. Be concise and warm.",
        "persuasive": "Use persuasive techniques, address potential objections, call to action.",
        "apologetic": "Be sincere, acknowledge the issue, take responsibility, offer solution."
    }

    system_prompt = f"""You are an expert email writer.
Write a clear, concise email with {tone} tone.
Guidance: {tone_guidance.get(tone, '')}
Keep it under 200 words.
Include a subject line at the top."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Write an email about: {topic}"}
        ],
        temperature=0.7
    )
    return response.choices[0].message.content

# Test different tones
if __name__ == "__main__":
    topic = "missed a deadline"
    for tone in ["formal", "casual", "apologetic"]:
        print(f"\n=== {tone.upper()} ===")
        email = write_email(topic, tone)
        print(email)
```

Compare the outputs. You'll see massive differences just from the system prompt.

### Step 3: Add audience targeting

```python
def write_email(topic, tone="professional", audience="colleague"):
    """Generate an email tailored to audience"""

    audience_guidance = {
        "boss": "Use formal tone, focus on impact and business value. Include metrics if relevant.",
        "client": "Professional yet warm. Focus on their benefit. Offer support.",
        "colleague": "Friendly and collaborative. Assume shared context.",
        "friend": "Warm and personal. Casual language is fine."
    }

    system_prompt = f"""You are an expert email writer.
Audience: {audience.capitalize()}
{audience_guidance.get(audience, '')}
Tone: {tone}
Keep it under 200 words.
Include a subject line at the top."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Write an email about: {topic}"}
        ],
        temperature=0.7
    )
    return response.choices[0].message.content

# Test
if __name__ == "__main__":
    topic = "asking for feedback on a project"
    for audience in ["boss", "client", "colleague"]:
        print(f"\n=== To: {audience.upper()} ===")
        email = write_email(topic, tone="professional", audience=audience)
        print(email)
```

Now the emails are tailored. But they still lack finesse.

### Step 4: Add few-shot examples

```python
def write_email_with_examples(topic, tone="professional", audience="colleague"):
    """Use few-shot examples to improve quality"""

    # Define example emails
    examples = [
        {
            "audience": "boss",
            "topic": "project delay",
            "example": """Subject: Project Status Update - Timeline Adjustment

Hi [Boss],

I'm writing to inform you of a timeline adjustment for the Q1 project. Due to unexpected dependencies with the API team, we need an additional 2 weeks to deliver quality results.

Current status: 60% complete. Risks: API integration delays. Mitigation: Daily sync with API team.

Revised deadline: March 15 (was March 1). This maintains our quality standards.

Best regards,
[Name]"""
        },
        {
            "audience": "client",
            "topic": "project delay",
            "example": """Subject: Project Update - Timeline Adjustment

Dear [Client Name],

Thank you for your patience. I wanted to give you an update on your project.

We've made great progress and are now 60% complete. To ensure we deliver the high-quality result you deserve, we're adjusting our timeline to March 15.

Here's what's next: [specific milestones]. We'll check in weekly to keep you informed.

Thank you for your understanding.

Best regards,
[Your Name]"""
        }
    ]

    system_prompt = f"""You are an expert email writer.
Audience: {audience.capitalize()}
Tone: {tone}
Keep it under 200 words.
Include a subject line.

Here are examples of excellent emails to a {audience}:
"""

    # Add relevant examples
    for ex in examples:
        if ex["audience"] == audience:
            system_prompt += f"\nTopic: {ex['topic']}\nEmail:\n{ex['example']}\n"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Write an email about: {topic}"}
        ],
        temperature=0.7
    )
    return response.choices[0].message.content
```

The outputs will be noticeably better. This is few-shot learning.

### Step 5: Add chain-of-thought

```python
def write_email_with_cot(topic, tone="professional", audience="colleague"):
    """Use chain-of-thought: ask model to plan first"""

    system_prompt = f"""You are an expert email writer.
Audience: {audience.capitalize()}
Tone: {tone}

Process:
1. First, briefly outline the email structure (greeting, main point, details, call to action, closing)
2. Then write the full email

Keep the full email under 200 words."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Write an email about: {topic}"}
        ],
        temperature=0.7
    )
    return response.choices[0].message.content
```

Chain-of-thought makes outputs more structured. You'll notice emails follow a clearer flow.

### Step 6: Build a comparison tool

```python
import json

def compare_prompts(topic, prompts_dict):
    """Compare outputs from different prompts"""
    results = {}

    for name, system_prompt in prompts_dict.items():
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Write an email about: {topic}"}
            ],
            temperature=0.7
        )
        results[name] = response.choices[0].message.content

    return results

# Define 5 different prompt strategies
if __name__ == "__main__":
    topic = "requesting a budget increase"

    prompts = {
        "basic": "Write a professional email.",
        "specific": "Write a professional email to a manager requesting a budget increase. Include: why you need it, expected ROI, timeline.",
        "with_examples": """Write a professional email to a manager requesting a budget increase. Include: why you need it, expected ROI, timeline.

Example of great email:
Subject: Q2 Budget Request - Data Infrastructure Investment

Dear [Manager],
We're requesting a $50K increase for cloud infrastructure. Expected ROI: 30% faster query processing, enabling 2 new features. Implementation: April. Timeline: 3-month payback period.

Best regards, [Name]""",
        "cot": "Plan your email structure first, then write it.",
        "formal_persuasive": "Write a formal, persuasive email. Use data-driven arguments. Address potential objections."
    }

    results = compare_prompts(topic, prompts)

    # Print side-by-side
    for strategy, email in results.items():
        print(f"\n{'='*60}")
        print(f"Strategy: {strategy}")
        print(f"{'='*60}")
        print(email)
        print()
```

Save results to `comparison.json`:

```python
with open("comparison.json", "w") as f:
    json.dump(results, f, indent=2)
```

### Step 7: Add a rewrite feature

```python
def rewrite_email(original_email, new_tone, audience="colleague"):
    """Take an existing email and rewrite it with new tone/audience"""

    system_prompt = f"""You are an expert email editor.
Rewrite the provided email with:
- Tone: {new_tone}
- Audience: {audience.capitalize()}
Keep the same core message, but adjust language and structure."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Rewrite this email:\n\n{original_email}"}
        ],
        temperature=0.7
    )
    return response.choices[0].message.content

# Usage
if __name__ == "__main__":
    original = "Hey boss, the project is delayed. Stuff happened. New date is March 15."
    rewritten = rewrite_email(original, "formal", "boss")
    print("Original:", original)
    print("\nRewritten:", rewritten)
```

### Step 8: Wrap in a CLI with argparse

```python
import argparse

def main():
    parser = argparse.ArgumentParser(description="Email writer")
    parser.add_argument("topic", help="Email topic")
    parser.add_argument("--tone", default="professional",
                       choices=["formal", "casual", "persuasive", "apologetic"])
    parser.add_argument("--audience", default="colleague",
                       choices=["boss", "client", "colleague", "friend"])
    parser.add_argument("--compare", action="store_true",
                       help="Compare different prompt strategies")
    parser.add_argument("--file", help="Rewrite email from file")
    parser.add_argument("--new-tone", help="New tone for rewriting")

    args = parser.parse_args()

    if args.file and args.new_tone:
        with open(args.file, "r") as f:
            original = f.read()
        rewritten = rewrite_email(original, args.new_tone, args.audience)
        print(rewritten)
    elif args.compare:
        prompts = {
            "basic": "Write a professional email.",
            "specific": f"Write a {args.tone} email to a {args.audience}. Be clear and concise.",
            "cot": "Plan the structure first, then write."
        }
        results = compare_prompts(args.topic, prompts)
        for strategy, email in results.items():
            print(f"\n{strategy.upper()}\n{email}\n")
    else:
        email = write_email_with_examples(args.topic, args.tone, args.audience)
        print(email)

if __name__ == "__main__":
    main()
```

Usage:
```bash
python email_writer.py "project deadline" --tone formal --audience boss
python email_writer.py "project delay" --compare
python email_writer.py "request" --file original.txt --new-tone casual
```

## GitHub Setup

README:

```markdown
# Week 3: Email Writer

## Quick Start
```bash
python email_writer.py "your topic" --tone formal --audience boss
python email_writer.py "topic" --compare  # See 5 strategies
```

## Key Learnings
- Specific prompts > vague prompts
- Examples (few-shot) dramatically improve quality
- Chain-of-thought improves structure
- Same task, different prompts = wildly different outputs

## Experiment Ideas
- Replace email examples with your own
- Try different numbers of examples (1 vs 5)
- Add temperature control and compare outputs
```

## What You'll Understand After This Week

- How to write specific, actionable prompts
- The power of examples (few-shot learning)
- Chain-of-thought reasoning and why it works
- How to compare prompt strategies systematically
- The difference between vague and detailed instructions
- System prompts vs user prompts (and why they're both important)

## Common Mistakes

1. **Generic prompts** — "Write an email" gives generic output. "Write a formal email to your manager requesting a budget increase, include ROI calculation, 150 words" gives great output. Be specific about who, what, constraints.

2. **Not using examples** — Few-shot learning is powerful. If you have good examples, include them. Compare before/after and be amazed.

3. **Expecting determinism without locking temperature** — If you want reproducible outputs, set `temperature=0`. If you want variety, use `temperature=0.7`. Don't be confused why the same prompt sometimes gives different outputs.

4. **Too many examples** — More isn't always better. 2-3 good examples beats 10 mediocre ones. Quality > quantity.
