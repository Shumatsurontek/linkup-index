"""Feeds -> normalized articles -> snapshot. The only module that touches the network.

Only the feed title and description are kept: the engine indexes summaries, not full text.
"""

import calendar
import hashlib
import html
import re
import time
from collections import Counter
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


def fetch(client: httpx.Client, feed: Feed) -> bytes:
    last_error: Exception | None = None
    for _ in range(FETCH_ATTEMPTS):
        try:
            response = client.get(feed.url)
            response.raise_for_status()
            if len(response.content) > MAX_FEED_BYTES:
                raise ValueError(f"feed larger than {MAX_FEED_BYTES} bytes")
            return response.content
        except (httpx.HTTPError, ValueError) as error:
            last_error = error
    assert last_error is not None
    raise last_error


def refresh(articles_path: Path, manifest_path: Path, feeds: tuple[Feed, ...] = FEEDS) -> dict:
    """Fetches every feed and merges into the existing snapshot.

    A failed feed is reported, not hidden; since the merge is a union it removes nothing.
    If nothing could be fetched the snapshot on disk is left untouched.
    """
    existing = snapshot.load(articles_path)[1] if articles_path.exists() else []
    incoming: list[dict] = []
    report = []
    with httpx.Client(timeout=FETCH_TIMEOUT_S, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        for feed in feeds:
            try:
                parsed = parse_feed(fetch(client, feed), feed)
            except (httpx.HTTPError, ValueError) as error:
                report.append({"key": feed.key, "source": feed.source, "url": feed.url, "items": 0, "error": repr(error)})
                continue
            incoming.extend(parsed)
            report.append({"key": feed.key, "source": feed.source, "url": feed.url, "items": len(parsed), "error": None})

    if not incoming:
        raise RuntimeError("no feed returned any article; snapshot left unchanged")

    articles = merge(existing, incoming)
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
    return {"snapshot_id": snapshot_id, "added": len(articles) - len(existing), **manifest}
