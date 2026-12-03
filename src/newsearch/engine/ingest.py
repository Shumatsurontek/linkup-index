"""Feeds -> normalized articles -> snapshot. The only module that touches the network.

Only the feed title and description are kept: the engine indexes summaries, not full text.
"""

import calendar
import hashlib
import html
import json
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import feedparser
import httpx

from newsearch.engine import snapshot

FETCH_TIMEOUT_S = 20.0
FETCH_ATTEMPTS = 2
MAX_FEED_BYTES = 8 * 1024 * 1024
USER_AGENT = "newsearch/0.1 (rss reader)"


@dataclass(frozen=True)
class Feed:
    key: str
    source: str  # publisher, the unit that must never be merged across
    url: str


FEEDS = (
    Feed("bbc_top", "BBC News", "https://feeds.bbci.co.uk/news/rss.xml"),
    Feed("bbc_world", "BBC News", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    Feed("bbc_business", "BBC News", "https://feeds.bbci.co.uk/news/business/rss.xml"),
    Feed("bbc_tech", "BBC News", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
    Feed("bbc_politics", "BBC News", "https://feeds.bbci.co.uk/news/politics/rss.xml"),
    Feed("bbc_science", "BBC News", "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml"),
    Feed("guardian_world", "The Guardian", "https://www.theguardian.com/world/rss"),
    Feed("guardian_us", "The Guardian", "https://www.theguardian.com/us-news/rss"),
    Feed("guardian_business", "The Guardian", "https://www.theguardian.com/uk/business/rss"),
    Feed("guardian_tech", "The Guardian", "https://www.theguardian.com/uk/technology/rss"),
    Feed("nyt_home", "The New York Times", "https://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml"),
    Feed("nyt_world", "The New York Times", "https://rss.nytimes.com/services/xml/rss/nyt/World.xml"),
    Feed("nyt_politics", "The New York Times", "https://rss.nytimes.com/services/xml/rss/nyt/Politics.xml"),
    Feed("nyt_business", "The New York Times", "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml"),
    Feed("nyt_tech", "The New York Times", "https://rss.nytimes.com/services/xml/rss/nyt/Technology.xml"),
    Feed("npr_news", "NPR", "https://feeds.npr.org/1001/rss.xml"),
    Feed("npr_world", "NPR", "https://feeds.npr.org/1004/rss.xml"),
    Feed("aljazeera", "Al Jazeera", "https://www.aljazeera.com/xml/rss/all.xml"),
    Feed("dw", "DW", "https://rss.dw.com/rdf/rss-en-all"),
    Feed("france24", "France 24", "https://www.france24.com/en/rss"),
    Feed("cbs", "CBS News", "https://www.cbsnews.com/latest/rss/main"),
    Feed("abc", "ABC News", "https://abcnews.go.com/abcnews/topstories"),
    Feed("cnbc", "CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
    Feed("wapo_world", "The Washington Post", "https://feeds.washingtonpost.com/rss/world"),
    Feed("sky_world", "Sky News", "https://feeds.skynews.com/feeds/rss/world.xml"),
)

MAX_FEEDS = 512
MAX_FEED_WORKERS = 8
MAX_FEED_LIST_BYTES = 1024 * 1024


def corpus_feeds(root: Path) -> tuple[Feed, ...]:
    """A root may supply its own list. OPML titles label publishers, URLs identify feeds."""
    lists = [path for path in (root / "feeds.json", root / "feeds.opml") if path.exists()]
    if not lists:
        return FEEDS
    if len(lists) != 1:
        raise ValueError("choose one feed list: feeds.json or feeds.opml")
    path = lists[0]
    with path.open("rb") as stream:
        raw = stream.read(MAX_FEED_LIST_BYTES + 1)
    if len(raw) > MAX_FEED_LIST_BYTES:
        raise ValueError(f"{path} exceeds {MAX_FEED_LIST_BYTES} bytes")
    if path.suffix == ".json":
        feeds = tuple(Feed(**entry) for entry in json.loads(raw))
    else:
        feeds = tuple(Feed(article_id(url), node.get("title") or node.get("text") or urlsplit(url).netloc, url)
                      for node in ET.fromstring(raw).iter("outline") if (url := node.get("xmlUrl")))
    if not 1 <= len(feeds) <= MAX_FEEDS:
        raise ValueError(f"expected between 1 and {MAX_FEEDS} feeds in {path}")
    if len({feed.key for feed in feeds}) != len(feeds) or len({feed.url for feed in feeds}) != len(feeds):
        raise ValueError(f"duplicate feed key or URL in {path}")
    for feed in feeds:
        if not feed.key or not feed.source or urlsplit(feed.url).scheme not in {"https", "http"} or not urlsplit(feed.url).hostname:
            raise ValueError(f"invalid feed in {path}: {feed!r}")
    return feeds


# Query parameters that identify the referrer, not the article.
TRACKING_PREFIXES = ("utm_", "at_")
TRACKING_PARAMS = frozenset(
    {"emc", "partner", "smid", "cmp", "ref", "src", "fbclid", "gclid", "ito", "traffic_source", "maca"}  # maca: DW feed tag
)


def canonical_url(url: str) -> str:
    parts = urlsplit(url.strip())
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith(TRACKING_PREFIXES) and k.lower() not in TRACKING_PARAMS
    ]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, urlencode(query), ""))


def article_id(url: str) -> str:
    """Stable across refreshes and machines: a pure function of the canonical URL."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def plain_text(markup: str) -> str:
    parser = _TextExtractor()
    parser.feed(markup)
    parser.close()
    return re.sub(r"\s+", " ", html.unescape(" ".join(parser.parts))).strip()


# Feed boilerplate, not article content: left in, it would be an indexed term on every Guardian item.
_BOILERPLATE = re.compile(r"\s*Continue reading\.\.\.$")


def parse_feed(content: bytes, feed: Feed) -> list[dict]:
    """Entries without a title or a link are not articles and are skipped."""
    articles = []
    for entry in feedparser.parse(content).entries:
        title = plain_text(entry.get("title", ""))
        link = entry.get("link", "")
        if not title or not link.startswith("http"):
            continue
        url = canonical_url(link)
        parsed = entry.get("published_parsed") or entry.get("updated_parsed")
        published_at = (
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(calendar.timegm(parsed))) if parsed else None
        )
        articles.append(
            {
                "id": article_id(url),
                "url": url,
                "source": feed.source,
                "feeds": [feed.key],
                "title": title,
                "summary": _BOILERPLATE.sub("", plain_text(entry.get("summary", ""))),
                "published_at": published_at,
            }
        )
    return articles


def merge(existing: list[dict], incoming: list[dict]) -> list[dict]:
    """Union by article id. First-seen content wins: relevance judgments were made on that
    title and summary, so a publisher's later edit must not silently change what was judged.
    Only provenance (`feeds`) accumulates. Two publishers never share a URL, hence never merge."""
    by_id = {a["id"]: {**a, "feeds": list(a["feeds"])} for a in existing}
    for article in incoming:
        known = by_id.get(article["id"])
        if known is None:
            by_id[article["id"]] = {**article, "feeds": list(article["feeds"])}
        else:
            known["feeds"] = sorted(set(known["feeds"]) | set(article["feeds"]))
    return sorted(by_id.values(), key=lambda a: a["id"])


@dataclass(frozen=True)
class Retention:
    """What a corpus that refreshes itself keeps: without it, it would only ever grow.
    An article older than `days` is not kept, and neither is one a feed gives no date for
    (it could never age out); beyond `max_articles`, the oldest go first. Every article left
    out is counted in the report."""

    days: int
    max_articles: int


def fetch(client: httpx.Client, feed: Feed, validators: dict | None = None) -> tuple[bytes | None, dict]:
    """The feed's bytes and the validators it answered with (ETag, Last-Modified). Sent back
    next time (`validators`), they let the publisher answer "nothing new" (304) in a few bytes:
    the content is then None."""
    last_error: Exception | None = None
    asked = {header: (validators or {}).get(key) for header, key in (("If-None-Match", "etag"), ("If-Modified-Since", "last_modified"))}
    for _ in range(FETCH_ATTEMPTS):
        try:
            with client.stream("GET", feed.url, headers={header: value for header, value in asked.items() if value}) as response:
                if response.status_code == 304:
                    return None, validators or {}
                response.raise_for_status()
                content = bytearray()
                for chunk in response.iter_bytes(chunk_size=65536):
                    if len(content) + len(chunk) > MAX_FEED_BYTES:
                        raise ValueError(f"feed larger than {MAX_FEED_BYTES} bytes")
                    content.extend(chunk)
                return bytes(content), {"etag": response.headers.get("ETag"), "last_modified": response.headers.get("Last-Modified")}
        except (httpx.HTTPError, ValueError) as error:
            last_error = error
    assert last_error is not None
    raise last_error


def retain(articles: list[dict], retention: Retention, now: float) -> tuple[list[dict], dict]:
    """Applies a retention rule. Returns what is kept and how many were left out, by reason."""
    oldest = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - retention.days * 86400))
    dated = [article for article in articles if article["published_at"]]
    recent = sorted((article for article in dated if article["published_at"] >= oldest), key=lambda article: (article["published_at"], article["id"]))
    kept = recent[-retention.max_articles:] if retention.max_articles else []
    left_out = {"undated": len(articles) - len(dated), "older_than_days": len(dated) - len(recent), "over_max_articles": len(recent) - len(kept)}
    return sorted(kept, key=lambda article: article["id"]), left_out


def refresh(articles_path: Path, manifest_path: Path, feeds: tuple[Feed, ...] = FEEDS, *, state_path: Path | None = None,
            retention: Retention | None = None, now: float | None = None) -> dict:
    """Fetches every feed and merges into the existing snapshot.

    A failed feed is reported, not hidden; since the merge is a union it removes nothing.
    If no feed could be read the snapshot on disk is left untouched and this raises.

    `state_path` and `retention` are for a corpus that refreshes itself (`engine/live.py`):
    the first makes the requests conditional, so that a feed with nothing new is a 304 and
    not an error; the second bounds the corpus. With either, "nothing changed" is a normal
    outcome (`unchanged`), and no file is rewritten.
    """
    existing = snapshot.load(articles_path)[1] if articles_path.exists() else []
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path and state_path.exists() else {}
    incoming: list[dict] = []
    report = []
    with httpx.Client(timeout=FETCH_TIMEOUT_S, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        def read_feed(feed: Feed) -> tuple[list[dict], dict, dict | None]:
            line = {"key": feed.key, "source": feed.source, "url": feed.url}
            try:
                content, validators = fetch(client, feed, state.get(feed.key) if state_path else None)
                parsed = parse_feed(content, feed) if content is not None else []
            except (httpx.HTTPError, ValueError) as error:
                return [], {**line, "items": 0, "error": repr(error)}, None
            return parsed, {**line, "items": len(parsed), "error": None, **({"not_modified": True} if content is None else {})}, validators

        # A publisher serves one feed at a time. Merge in configured order because first seen wins.
        by_host: dict[str | None, list[Feed]] = {}
        for feed in feeds:
            by_host.setdefault(urlsplit(feed.url).hostname, []).append(feed)

        def read_host(group: list[Feed]) -> dict:
            return {feed.key: read_feed(feed) for feed in group}

        with ThreadPoolExecutor(max_workers=MAX_FEED_WORKERS) as workers:
            results = {key: result for group in workers.map(read_host, by_host.values()) for key, result in group.items()}
        for feed in feeds:
            parsed, line, validators = results[feed.key]
            if validators is not None:
                state[feed.key] = validators
            incoming.extend(parsed)
            report.append(line)

    if all(feed["error"] for feed in report):
        raise RuntimeError("no feed could be read; snapshot left unchanged")
    if not incoming and not existing:
        raise RuntimeError("no feed returned any article; snapshot left unchanged")

    articles = merge(existing, incoming)
    left_out = None
    if retention is not None:
        articles, left_out = retain(articles, retention, time.time() if now is None else now)
    before, after = {article["id"] for article in existing}, {article["id"] for article in articles}
    changes = {"added": len(after - before), "removed": len(before - after), "left_out": left_out}
    if state_path:
        snapshot.write_atomic(state_path, (json.dumps(state, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    if (state_path or retention) and articles == existing:
        # Nothing new and nothing to forget: the snapshot, its id and everything derived from it stand.
        return {"snapshot_id": snapshot.load(articles_path)[0], "unchanged": True, **changes, "article_count": len(articles), "feeds": report}
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "article_count": len(articles),
        "indexed_fields": ["title", "summary"],
        "note": "Feed descriptions only. Article bodies are not fetched or indexed.",
        "with_summary": sum(1 for a in articles if a["summary"]),
        "with_date": sum(1 for a in articles if a["published_at"]),
        "sources": dict(sorted(Counter(a["source"] for a in articles).items())),
        "feeds": report,
    }
    snapshot_id = snapshot.save(articles, articles_path, manifest_path, manifest)
    return {"snapshot_id": snapshot_id, "unchanged": False, **changes, **manifest}
