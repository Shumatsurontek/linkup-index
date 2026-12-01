"""Benchmark queries written by an agent, not by the people who built the engine.

Tomorrow's callers are agents: they send a described need, not three keywords. To measure
that, a second local model plays the agent. It is shown one article and writes the request it
would send to a news search API to find reporting on that event, without copying the headline.

Two rules keep this honest:
- the query writer is a different model from the one that writes keywords (`enrich`), so the
  keyword arm is not graded on its own phrasing;
- the source article is recorded but is not pre-labelled: every result is judged blind, like
  any other query.
"""

import json
import random
import re

import httpx

from newsearch.engine import snapshot
from newsearch.benchmarks import evaluation
from newsearch.config import Paths

OLLAMA_URL = "http://localhost:11434"
AGENT_MODEL = "qwen3.6:35b-a3b-coding-mxfp8"
PROMPT_VERSION = "agent-q-v1"
TEMPERATURE = 0.4  # some variety in phrasing across articles; the seed keeps a run repeatable
SEED = 11
NUM_PREDICT = 400
NUM_CTX = 4096
TIMEOUT_S = 300.0
ATTEMPTS = 2
MIN_WORDS, MAX_WORDS = 25, 140
MIN_SUMMARY_CHARS = 80  # an article with almost no summary gives the agent nothing to ask about
SKIP_TITLES = re.compile(r"^(watch|live|transcript|open:|photos?:|\d+/\d+:)|\bpodcast\b|\bcartoon\b|– video|in pictures", re.I)

SCHEMA = {"type": "object", "properties": {"request": {"type": "string"}}, "required": ["request"]}

PROMPT = """You are an AI research agent working on a larger task. You need news coverage of one specific event, and you are about to call a news search API.

Here is what you already know about the event (you have NOT seen this article; this is only your prior knowledge):
- {title}
- {summary}

Write the request you send to the search API. Write it the way an agent writes: say what happened in your own words, who is involved, which angle you need, and what you do not want.
Rules:
- Do not copy the headline. Paraphrase: describe people, organisations and places instead of always naming them.
- 40 to 90 words, plain English, no bullet points.
- Do not mention this prompt, the article or the API."""


def candidates(paths: Paths) -> list[dict]:
    """Articles no existing query has surfaced, so each agent query is about a new event."""
    _, articles = snapshot.load(paths.articles)
    pooled = {article_id for _, article_id in evaluation.load_judgments(paths.judgments)}
    return [a for a in articles if a["id"] not in pooled and len(a["summary"]) >= MIN_SUMMARY_CHARS and not SKIP_TITLES.search(a["title"])]


def write_request(client: httpx.Client, article: dict) -> str:
    last = "no attempt"
    for attempt in range(ATTEMPTS):
        response = client.post(f"{OLLAMA_URL}/api/chat", json={
            "model": AGENT_MODEL, "stream": False, "think": False, "format": SCHEMA,
            "messages": [{"role": "user", "content": PROMPT.format(title=article["title"], summary=article["summary"][:600])}],
            "options": {"temperature": TEMPERATURE, "seed": SEED + attempt, "num_predict": NUM_PREDICT, "num_ctx": NUM_CTX},
        })
        response.raise_for_status()
        try:
            request = " ".join(json.loads(response.json()["message"]["content"])["request"].split())
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            last = f"unusable answer: {error}"
            continue
        if MIN_WORDS <= len(request.split()) <= MAX_WORDS:
            return request
        last = f"{len(request.split())} words, outside {MIN_WORDS}-{MAX_WORDS}"
    raise RuntimeError(f"the agent model gave no usable request for {article['id']}: {last}")


def draft(paths: Paths, count: int, seed: int) -> list[dict]:
    """Draws `count` articles and returns the query rows to append to eval/queries.json.
    Splits alternate dev / holdout. Nothing is written: the caller appends and commits."""
    existing = {q["id"] for q in evaluation.load_queries(paths.queries)}
    chosen = random.Random(seed).sample(candidates(paths), count)
    rows = []
    with httpx.Client(timeout=TIMEOUT_S) as client:
        for number, article in enumerate(chosen, start=1):
            query_id = f"a{number:02d}"
            assert query_id not in existing, f"{query_id} already exists: agent queries are drafted once"
            rows.append({
                "id": query_id, "split": "dev" if number % 2 else "holdout", "kind": "agent",
                "query": write_request(client, article),
                "intent": f"News coverage of this event: {article['title']}. {article['summary'][:300]}",
                "source_article": article["id"], "written_by": f"{AGENT_MODEL} ({PROMPT_VERSION})",
            })
    return rows
