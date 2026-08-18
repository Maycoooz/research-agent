#!/usr/bin/env python3
"""
research_agent.py – Ask a research question and get an answer from an AI model.

Reads API_BASE_URL, API_KEY and MODEL from a .env file in the same directory.
Uses the OpenAI-compatible chat completions API over plain HTTP.

Usage:
  python3 research_agent.py                  # interactive research agent
  python3 research_agent.py search <query>   # test web search
  python3 research_agent.py fetch <url>      # test webpage fetching
"""

import os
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

REQUEST_TIMEOUT = 60   # seconds
MAX_RETRIES     = 3
DEFAULT_WAIT    = 2    # seconds to wait on 429 (no Retry-After) or 5xx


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
    """Fetch a webpage and return its visible text, stripped of HTML, capped at 2000 characters."""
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
    return text[:2000]


# ---------------------------------------------------------------------------
# API call
# ---------------------------------------------------------------------------

def call_model(base_url, api_key, model, prompt):
    """
    POST a chat completion request to the model and return the reply text.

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
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }

    for attempt in range(1, MAX_RETRIES + 1):

        # --- send the request ---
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

        # --- handle rate limiting (429) ---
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

        # --- handle server errors (5xx) ---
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

        # --- handle any other non-2xx status ---
        if not response.ok:
            print(f"HTTP {response.status_code} error")
            print("Response body:", response.text)
            sys.exit(1)

        # --- parse JSON ---
        try:
            data = response.json()
        except ValueError as exc:
            print(f"Could not parse response as JSON: {exc}")
            print("Response body:", response.text)
            sys.exit(1)

        # --- extract the reply text ---
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            print("Unexpected response format: choices[0].message.content was not found.")
            print("Full response body:", response.text)
            sys.exit(1)

        return content

    # Unreachable – all retry paths call sys.exit above.
    sys.exit(1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    settings = load_settings()

    print("Research Agent")
    print("-" * 40)

    question = input("Enter your research question: ").strip()
    if not question:
        print("No question entered. Exiting.")
        sys.exit(1)

    print(f"\nResearch question: {question}")
    print("\nContacting model, please wait...\n")

    answer = call_model(
        base_url=settings["API_BASE_URL"],
        api_key=settings["API_KEY"],
        model=settings["MODEL"],
        prompt=question,
    )

    print("Answer:")
    print("-" * 40)
    print(answer)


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

    else:
        main()
