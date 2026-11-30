"""RSS / Atom feed collector (default feeds: arXiv's daily cs.AI and cs.MA listings)."""
from __future__ import annotations

import re
import time
from typing import Callable
from urllib.parse import urlparse

import feedparser
import requests

from sources.http import get_with_retry
from sources.models import Paper, SourceError
from sources.normalize import make_paper, strip_html

# arXiv RSS descriptions start with "arXiv:2501.01234v1 Announce Type: new Abstract: ..."
_ARXIV_RSS_PREFIX = re.compile(r"^arXiv:\S+\s+Announce Type:\s*\S+\s*Abstract:\s*", re.I)


def feed_label(feed_url: str) -> str:
    p = urlparse(feed_url)
    return f"rss:{p.netloc}{p.path}"


def parse_feed(content: bytes | str, feed_url: str) -> list[Paper]:
    parsed = feedparser.parse(content)
    if parsed.bozo and not parsed.entries:
        raise SourceError(f"malformed feed: {type(parsed.get('bozo_exception')).__name__}")
    papers: list[Paper] = []
    for e in parsed.entries:
        summary = _ARXIV_RSS_PREFIX.sub("", strip_html(e.get("summary", "")))
        authors: list[str] = [a.get("name", "") for a in e.get("authors", []) if a.get("name")]
        if len(authors) == 1 and "," in authors[0]:  # arXiv RSS puts all authors in one field
            authors = [a.strip() for a in authors[0].split(",")]
        published = None
        if e.get("published_parsed"):
            published = time.strftime("%Y-%m-%d", e.published_parsed)
        papers.append(
            make_paper(
                raw_id=e.get("id") or e.get("link"),
                title=strip_html(e.get("title", "")),
                abstract=summary,
                authors=authors,
                published=published,
                url=e.get("link", ""),
                categories=[t.get("term", "") for t in e.get("tags", [])],
                source=feed_label(feed_url),
            )
        )
    return papers


class RssClient:
    def __init__(self, session: requests.Session | None = None, timeout: float = 20.0,
                 max_retries: int = 2, sleep: Callable[[float], None] = time.sleep):
        self.session = session
        self.timeout = timeout
        self.max_retries = max_retries
        self.sleep = sleep

    def fetch(self, feed_url: str, request_guard: Callable[[], None] | None = None) -> list[Paper]:
        resp = get_with_retry(feed_url, session=self.session, timeout=self.timeout,
                              max_retries=self.max_retries, sleep=self.sleep,
                              request_guard=request_guard)
        return parse_feed(resp.content, feed_url)
