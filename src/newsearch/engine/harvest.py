"""A corpus from an archive: runs the indexer's `harvest` stage (`indexer/src/harvest.rs`).

The stage reads news pages from Common Crawl's CC-NEWS archive, so it asks nothing of a
publisher. It writes a whole corpus (articles, their text, crawl lines), which is why it is
refused on a benchmark corpus, like a refresh: that snapshot is what the judgments were made on.

The rule for what makes two URLs one article lives in `ingest.py`; it is passed to the stage,
which applies it. An article has one id whichever stage first saw its URL.
"""

from newsearch.config import Paths
from newsearch.engine import indexer, ingest, live

DEFAULT_TARGET = 100_000
DEFAULT_WARCS = 16  # about a gigabyte each, streamed and not stored


def run(paths: Paths, months: list[str], *, max_warcs: int = DEFAULT_WARCS, target: int = DEFAULT_TARGET, max_per_host: int | None = None,
        workers: int | None = None, base_url: str | None = None) -> dict:
    """NETWORK (Common Crawl only). Resumable: files already read are not read again."""
    live.guard(paths)
    options = {"months": ",".join(months), "max-warcs": max_warcs, "target": target, "max-per-host": max_per_host, "workers": workers, "base-url": base_url,
               "tracking-prefixes": ",".join(ingest.TRACKING_PREFIXES), "tracking-params": ",".join(sorted(ingest.TRACKING_PARAMS))}
    return indexer.run("harvest", paths, *(part for key, value in options.items() if value is not None for part in (f"--{key}", str(value))))
