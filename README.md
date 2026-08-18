# Create AI Agent in Pure Python

A beginner-friendly command-line AI research agent written in pure Python — no agent frameworks, no LangChain, no magic. Just a script that sends your question to an AI model and prints the answer.

## What it does

1. Reads your API credentials from a `.env` file
2. Asks you for a research question
3. Sends the question to an AI model via HTTP
4. Prints the response

## Requirements

- Python 3.8+
- An API key for an OpenAI-compatible AI service (e.g. OpenCode, OpenRouter, etc.)

## Setup

**1. Clone or download this repo**

**2. Install dependencies**

```bash
pip3 install requests python-dotenv
```

**3. Create your `.env` file**

```bash
cp .env.example .env
```

Then open `.env` and fill in your values:

```
API_BASE_URL=https://your-api-base-url
API_KEY=your-api-key-here
MODEL=your-model-name-here
```

- `API_BASE_URL` — the base URL of your AI provider (without `/chat/completions`)
- `API_KEY` — your secret API key
- `MODEL` — the model name to use (check your provider's docs)

## Usage

```bash
python3 research_agent.py
```

Example session:

```
Research Agent
----------------------------------------
Enter your research question: What is the difference between RAM and ROM?

Research question: What is the difference between RAM and ROM?

Contacting model, please wait...

Answer:
----------------------------------------
RAM (Random Access Memory) is temporary storage your computer uses while
running programs. When you turn off your computer, RAM is wiped clean.
ROM (Read-Only Memory) is permanent storage that holds firmware and cannot
be easily changed...
```

## Project structure

```
.
├── research_agent.py   # The agent script
├── .env.example        # Template – copy to .env and fill in your values
├── .env                # Your credentials (never committed to git)
└── .gitignore
```

## How it works

The script makes a single HTTP POST request to your provider's chat completions endpoint:

```
POST {API_BASE_URL}/chat/completions
Authorization: Bearer {API_KEY}

{
  "model": "...",
  "messages": [{ "role": "user", "content": "your question" }]
}
```

It handles rate limiting (429), server errors (5xx), and connection issues automatically, retrying up to three times before giving up.
