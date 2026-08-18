# Create AI Agent in Pure Python

A beginner-friendly command-line research agent written in pure Python — no LangChain, no CrewAI, no agent frameworks. Just one script that searches the web, reads pages, and writes a sourced research brief.

## What it does

You give it a research question. It figures out what to search for, reads the most relevant pages it finds, and produces a structured brief covering findings, a comparison, and a recommendation — all grounded in pages it actually read.

The agent runs a step-by-step loop (up to 8 steps). On each step it chooses one of three actions:

| Action | What happens |
|--------|-------------|
| `SEARCH` | Queries DuckDuckGo and gets back titles, URLs, and snippets |
| `READ` | Fetches a webpage and extracts the visible text (up to 5000 characters) |
| `FINISH` | Writes the final report — only allowed after reading at least 3 pages |

Rules enforced by the program (not just asked of the model):
- FINISH is refused until 3 pages have been successfully read
- The model cannot read the same URL twice
- Every finding in the report must be cited with the URL it came from
- The final brief shows two source lists: pages actually opened vs. URLs only seen in search results

## Requirements

- Python 3.8+
- An API key for any OpenAI-compatible AI provider (OpenCode, OpenRouter, etc.)

## Installation

**1. Clone the repo**

```bash
git clone https://github.com/Maycoooz/research-agent.git
cd research-agent
```

**2. Install dependencies**

```bash
pip3 install -r requirements.txt
```

**3. Configure your credentials**

```bash
cp .env.example .env
```

Open `.env` and fill in your values:

```
API_BASE_URL=https://your-provider-base-url
API_KEY=your-api-key-here
MODEL=your-model-name-here
```

- `API_BASE_URL` — base URL of your provider, without `/chat/completions`
- `API_KEY` — your secret key (never committed to git)
- `MODEL` — model name as your provider spells it (check their docs)

## Usage

**Run the research agent:**

```bash
python3 research_agent.py
```

**Run with evaluation** (scores the run against 5 quality checks after it finishes):

```bash
python3 research_agent.py --eval
```

**Test the web search tool on its own:**

```bash
python3 research_agent.py search best Python libraries for beginners
```

**Test the page fetcher on its own:**

```bash
python3 research_agent.py fetch "https://en.wikipedia.org/wiki/Python_(programming_language)"
```

## Example output

```
Research Agent
----------------------------------------
Enter your research question: What are the best Python web frameworks in 2024?

Research question: What are the best Python web frameworks in 2024?

--- Step 1 of 8 ---
Reason : I need to search for current Python web framework comparisons
Action : SEARCH
Result : searched 'best Python web frameworks 2024' → 5 result(s)

--- Step 2 of 8 ---
Reason : Reading a detailed comparison article
Action : READ
Result : fetched page → 4821 characters

...

--- Step 5 of 8 ---
Reason : I have read three sources and have enough to write the report
Action : FINISH

============================================================
RESEARCH BRIEF
============================================================
Question: What are the best Python web frameworks in 2024?

Findings:
Django is a full-featured framework suited to large applications with built-in
admin, ORM, and auth. [https://...]
FastAPI has become the top choice for APIs due to its speed and automatic
OpenAPI docs. [https://...]
...

Recommendation:
...

Pages read:
  https://...
  https://...
  https://...

Also found (in search results, not opened):
  https://...
  https://...
============================================================
```

## Evaluation mode

`--eval` runs the agent normally, then scores the result against five checks:

1. The search tool was used at least once
2. More than one distinct source was consulted
3. The run finished within the 8-step limit
4. The brief contains a recommendation
5. The brief lists at least three sources

Each check reads the actual run state — not the model's self-assessment.

## How it works

The agent sends the model a system prompt describing the three tools, then on each step builds a user message containing the research question, the step count, and the full history of everything that has happened so far. The model replies with a JSON object:

```json
{"reason": "one short sentence", "action": "SEARCH", "query": "..."}
{"reason": "one short sentence", "action": "READ",   "url": "..."}
{"reason": "one short sentence", "action": "FINISH", "report": "..."}
```

The program parses the JSON, executes the action, records the result, and loops. All retry logic, rate-limit handling, and guard rails are implemented in plain Python with no external agent libraries.

HTTP requests include a browser-style `User-Agent` header (required by many sites and some APIs). Rate-limited (429) and server-error (5xx) responses are retried automatically up to three times.

## Project structure

```
.
├── research_agent.py   # Everything — agent loop, tools, evaluation
├── requirements.txt    # Direct dependencies only
├── .env.example        # Credential template
├── .env                # Your credentials (git-ignored)
└── .gitignore
```
