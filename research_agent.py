#!/usr/bin/env python3
"""
research_agent.py – A tool-using research agent in pure Python.

Reads API_BASE_URL, API_KEY and MODEL from a .env file in the same directory.
Uses the OpenAI-compatible chat completions API over plain HTTP.

Usage:
  python3 research_agent.py                  # run the research agent
  python3 research_agent.py --eval           # run the agent then evaluate the result
  python3 research_agent.py search <query>   # test web search
  python3 research_agent.py fetch <url>      # test webpage fetching
"""

import json
import os
import re
import sys
import time

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from dotenv import load_dotenv

# A browser-style User-Agent is required – many sites and some APIs return 403 without it.
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

REQUEST_TIMEOUT = 60   # seconds per HTTP request
MAX_RETRIES     = 3    # retries on 429 or 5xx
DEFAULT_WAIT    = 2    # seconds to wait when no Retry-After header
MAX_STEPS       = 8    # maximum agent steps before giving up

# The instructions sent to the model on every step.
# MAX_STEPS appears here so the number the model is told always matches the one enforced.
SYSTEM_PROMPT = f"""You are a research agent. On each step you choose exactly one action.
Reply with ONLY a JSON object — no prose, no markdown, no explanation outside the JSON.

Choose from these three shapes:

  {{"reason": "one short sentence", "action": "SEARCH", "query": "..."}}
  {{"reason": "one short sentence", "action": "READ",   "url": "..."}}
  {{"reason": "one short sentence", "action": "FINISH", "report": "..."}}

SEARCH  – searches the web and returns up to 5 results with title, URL, and snippet.
READ    – fetches a webpage and returns its visible text (up to 5000 characters).
          Pages often contain menus, ads, and navigation clutter – look past it.
FINISH  – Write the report. Only choose this after you have read at least three
          different web pages. Base the report on the text of those pages. Search
          result titles and snippets are not enough on their own. Price tickers,
          shop pages and product listings give you a number but no explanation, so
          prefer news articles, analysis and official sources when you choose what
          to read.

Report sections: Question, Findings, Comparison, Recommendation.
End every finding with the URL it came from in square brackets:
  Python was created in 1991. [https://example.com/history]
If a finding comes from prior knowledge rather than a page you read, end it with [no source].
Do not include a Sources section — the program prints sources automatically.

You have at most {MAX_STEPS} steps total. Choose FINISH before you run out."""


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def load_settings():
    """Read the three required variables from .env; stop if any are missing."""
    load_dotenv()

    required = ("API_BASE_URL", "API_KEY", "MODEL")
    settings = {}
    missing  = []

    for name in required:
        value = os.environ.get(name, "").strip()
        if value:
            settings[name] = value
        else:
            missing.append(name)

    if missing:
        for name in missing:
            print(f"Missing required setting: {name}")
        print("Add the missing variables to your .env file and try again.")
        sys.exit(1)

    return settings


# ---------------------------------------------------------------------------
# Web tools
# ---------------------------------------------------------------------------

def search_web(query):
    """Search the web for a query and return up to 5 results, each with a title, URL, and snippet."""
    try:
        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=5))
    except Exception as exc:
        print(f"Search failed: {type(exc).__name__}: {exc}")
        return []

    return [
        {
            "title":   r.get("title", ""),
            "url":     r.get("href", ""),
            "snippet": r.get("body", ""),
        }
        for r in raw
    ]


def read_webpage(url):
    """Fetch a webpage and return its visible text, stripped of HTML, capped at 5000 characters."""
    try:
        response = requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.exceptions.RequestException as exc:
        print(f"{type(exc).__name__} fetching {url}: {exc}")
        return ""

    if not response.ok:
        print(f"HTTP {response.status_code} fetching {url}")
        return ""

    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(["script", "style"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)
    return text[:5000]


# ---------------------------------------------------------------------------
# API call
# ---------------------------------------------------------------------------

def call_model(base_url, api_key, model, messages):
    """
    POST a chat completion request and return the reply text.

    Accepts a full messages list (OpenAI format).
    Retries up to MAX_RETRIES times on 429 and 5xx responses.
    Stops immediately on any other error.
    """
    endpoint = base_url.rstrip("/") + "/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    body = {
        "model":    model,
        "messages": messages,
    }

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            response = requests.post(
                endpoint,
                headers=headers,
                json=body,
                timeout=REQUEST_TIMEOUT,
            )
        except requests.exceptions.ConnectionError as exc:
            print(f"ConnectionError: {exc}")
            sys.exit(1)
        except requests.exceptions.Timeout:
            print(f"Timeout: the request did not complete within {REQUEST_TIMEOUT} seconds.")
            sys.exit(1)
        except requests.exceptions.RequestException as exc:
            print(f"{type(exc).__name__}: {exc}")
            sys.exit(1)

        if response.status_code == 429:
            if attempt == MAX_RETRIES:
                print(f"Rate limited. Giving up after {MAX_RETRIES} attempts.")
                print("Response body:", response.text)
                sys.exit(1)
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                wait = float(retry_after)
                print(f"Rate limited. Retry-After header says to wait {wait} seconds. Waiting...")
            else:
                wait = DEFAULT_WAIT
                print(f"Rate limited (no Retry-After header). Waiting {wait} seconds before retry {attempt + 1}...")
            time.sleep(wait)
            continue

        if response.status_code >= 500:
            if attempt == MAX_RETRIES:
                print(f"Server error {response.status_code}. Giving up after {MAX_RETRIES} attempts.")
                print("Response body:", response.text)
                sys.exit(1)
            print(
                f"Server error {response.status_code} on attempt {attempt}. "
                f"Waiting {DEFAULT_WAIT} seconds before retry {attempt + 1}..."
            )
            time.sleep(DEFAULT_WAIT)
            continue

        if not response.ok:
            print(f"HTTP {response.status_code} error")
            print("Response body:", response.text)
            sys.exit(1)

        try:
            data = response.json()
        except ValueError as exc:
            print(f"Could not parse response as JSON: {exc}")
            print("Response body:", response.text)
            sys.exit(1)

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            print("Unexpected response format: choices[0].message.content was not found.")
            print("Full response body:", response.text)
            sys.exit(1)

        return content

    sys.exit(1)


# ---------------------------------------------------------------------------
# Agent helpers
# ---------------------------------------------------------------------------

def parse_action(raw):
    """
    Parse a JSON action from the model's reply.
    Strips markdown code fences if present, then parses.
    Returns the parsed dict, or None if parsing fails.
    """
    text = raw.strip()

    # Remove ```json ... ``` or ``` ... ``` wrappers
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        text = match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def format_history(history):
    """Format the agent's step history into readable text for the model prompt."""
    if not history:
        return "None yet."

    lines = []
    for entry in history:
        n      = entry["step"]
        action = entry["action"]

        if action == "SEARCH":
            lines.append(f"Step {n}: SEARCH  query={repr(entry['query'])}")
            results = entry["result"]
            if results:
                for i, r in enumerate(results, 1):
                    lines.append(f"  [{i}] {r['title']}")
                    lines.append(f"       URL: {r['url']}")
                    lines.append(f"       {r['snippet']}")
            else:
                lines.append("  No results returned.")

        elif action == "READ":
            lines.append(f"Step {n}: READ  url={entry['url']}")
            text = entry["result"]
            if text:
                lines.append(f"  Text: {text}")
            else:
                lines.append("  Page could not be loaded or returned no text.")

        elif action == "NOTE":
            lines.append(f"Step {n}: NOTE  {entry['result']}")

    return "\n".join(lines)


def build_messages(question, history, step):
    """Build the messages list to send to the model for this step."""
    remaining = MAX_STEPS - step + 1
    user_content = (
        f"Research question: {question}\n"
        f"\n"
        f"Steps used: {step - 1} of {MAX_STEPS}. Steps remaining: {remaining}.\n"
        f"\n"
        f"History:\n"
        f"{format_history(history)}\n"
        f"\n"
        f"What is your next action?"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]


def print_report(question, report, pages_read, also_found):
    """Print the final research brief with two separate source lists."""
    print("\n" + "=" * 60)
    print("RESEARCH BRIEF")
    print("=" * 60)
    print(f"Question: {question}\n")
    print(report)

    print("\nPages read:")
    if pages_read:
        for url in sorted(pages_read):
            print(f"  {url}")
    else:
        print("  (none)")

    print("\nAlso found (in search results, not opened):")
    if also_found:
        for url in sorted(also_found):
            print(f"  {url}")
    else:
        print("  (none)")

    print("=" * 60)


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

def source_lists(history):
    """
    Return (pages_read, also_found) derived from history.

    pages_read  – URLs successfully fetched via READ (non-empty text returned).
    also_found  – URLs that appeared in search results but were never attempted via READ.
    Failed page loads are excluded from both lists.
    """
    urls_attempted        = {e["url"] for e in history if e["action"] == "READ"}
    pages_read            = {e["url"] for e in history if e["action"] == "READ" and e["result"]}
    search_result_urls    = {
        r["url"]
        for e in history if e["action"] == "SEARCH"
        for r in (e.get("result") or [])
        if r.get("url")
    }
    also_found = search_result_urls - urls_attempted
    return pages_read, also_found


def run_agent(settings, question):
    """Run the tool-using agent loop until FINISH or the step limit is reached."""
    history      = []
    urls_attempted = set()   # all URLs ever attempted via READ (prevents duplicates)

    for step in range(1, MAX_STEPS + 1):
        print(f"\n--- Step {step} of {MAX_STEPS} ---")

        messages = build_messages(question, history, step)
        raw = call_model(
            base_url=settings["API_BASE_URL"],
            api_key=settings["API_KEY"],
            model=settings["MODEL"],
            messages=messages,
        )

        action = parse_action(raw)
        if action is None:
            print("Could not parse the model's reply as JSON.")
            print("Raw reply:", raw)
            sys.exit(1)

        reason      = action.get("reason", "")
        action_type = action.get("action", "").upper()

        print(f"Reason : {reason}")
        print(f"Action : {action_type}")

        if action_type == "SEARCH":
            query   = action.get("query", "")
            results = search_web(query)
            summary = f"{len(results)} result(s)" if results else "no results (search failed)"
            print(f"Result : searched '{query}' → {summary}")
            history.append({"step": step, "action": "SEARCH", "query": query, "result": results})

        elif action_type == "READ":
            url = action.get("url", "")

            # Refuse duplicate reads
            if url in urls_attempted:
                note = f"Refused READ of {url} — already read this page. Choose a different URL."
                print(f"Refused: already read {url}")
                history.append({"step": step, "action": "NOTE", "result": note})
                continue

            urls_attempted.add(url)
            text    = read_webpage(url)
            summary = f"{len(text)} characters" if text else "failed to load"
            print(f"Result : fetched page → {summary}")
            history.append({"step": step, "action": "READ", "url": url, "result": text})

        elif action_type == "FINISH":
            report       = action.get("report", "")
            pages_read   = {e["url"] for e in history if e["action"] == "READ" and e["result"]}
            pages_count  = len(pages_read)

            # Refuse if the report is empty
            if not report.strip():
                note = "Refused FINISH — report was empty. Write the report in the 'report' field."
                print("Refused: report was empty.")
                history.append({"step": step, "action": "NOTE", "result": note})
                continue

            # Refuse if fewer than three pages were successfully read
            if pages_count < 3:
                note = (
                    f"Refused FINISH — only {pages_count} page(s) read successfully; "
                    f"3 are required. Choose READ next."
                )
                print(f"Refused: only {pages_count} page(s) read, need 3.")
                history.append({"step": step, "action": "NOTE", "result": note})
                continue

            pages_read_set, also_found = source_lists(history)
            print_report(question, report, pages_read_set, also_found)
            return {"history": history, "report": report, "steps_used": step, "finished": True}

        else:
            print(f"Unknown action '{action_type}'. Stopping.")
            sys.exit(1)

    print(f"\nStep limit of {MAX_STEPS} reached without a FINISH action. Research incomplete.")
    return {"history": history, "report": "", "steps_used": MAX_STEPS, "finished": False}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(result):
    """
    Check five properties of a completed run. Reads state and output directly —
    does not ask the model to assess itself.
    Returns a list of (description, passed) tuples.
    """
    history = result["history"]
    report  = result.get("report") or ""
    checks  = []

    # 1. Search tool used at least once
    searched = any(e["action"] == "SEARCH" for e in history)
    checks.append(("Search tool used at least once", searched))

    # 2. More than one distinct source consulted
    # Count every URL seen: URLs returned by searches + URLs fetched via READ.
    sources = set()
    for entry in history:
        if entry["action"] == "READ" and entry.get("url"):
            sources.add(entry["url"])
        if entry["action"] == "SEARCH":
            for r in (entry.get("result") or []):
                if r.get("url"):
                    sources.add(r["url"])
    checks.append(("More than one distinct source consulted", len(sources) > 1))

    # 3. Run stayed within the step limit
    checks.append((f"Run finished within the {MAX_STEPS}-step limit", result["finished"]))

    # 4. Brief contains a recommendation
    has_rec = "recommendation" in report.lower()
    checks.append(("Brief contains a recommendation", has_rec))

    # 5. Brief lists at least three sources (distinct URLs in the report text)
    import string
    raw_urls = re.findall(r"https?://\S+", report)
    urls_in_report = {u.rstrip(string.punctuation) for u in raw_urls}
    checks.append(("Brief lists at least three sources", len(urls_in_report) >= 3))

    return checks


def print_evaluation(checks):
    """Print PASS/FAIL for each check and a total score."""
    score = sum(1 for _, passed in checks if passed)
    print("\n" + "=" * 60)
    print("EVALUATION")
    print("=" * 60)
    for label, passed in checks:
        mark = "PASS" if passed else "FAIL"
        print(f"  [{mark}] {label}")
    print(f"\nScore: {score} / {len(checks)}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(eval_mode=False):
    settings = load_settings()

    print("Research Agent")
    print("-" * 40)

    question = input("Enter your research question: ").strip()
    if not question:
        print("No question entered. Exiting.")
        sys.exit(1)

    print(f"\nResearch question: {question}\n")
    result = run_agent(settings, question)

    if eval_mode:
        checks = evaluate(result)
        print_evaluation(checks)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "search":
        query = " ".join(sys.argv[2:])
        if not query:
            print("Usage: python3 research_agent.py search <query>")
            sys.exit(1)
        results = search_web(query)
        if not results:
            print("No results found.")
        for i, r in enumerate(results, 1):
            print(f"\n[{i}] {r['title']}")
            print(f"    URL:     {r['url']}")
            print(f"    Snippet: {r['snippet']}")

    elif len(sys.argv) >= 2 and sys.argv[1] == "fetch":
        url = sys.argv[2] if len(sys.argv) >= 3 else ""
        if not url:
            print("Usage: python3 research_agent.py fetch <url>")
            sys.exit(1)
        text = read_webpage(url)
        if not text:
            print("No text returned.")
        else:
            print(text)

    elif len(sys.argv) >= 2 and sys.argv[1] == "--eval":
        main(eval_mode=True)

    else:
        main()
