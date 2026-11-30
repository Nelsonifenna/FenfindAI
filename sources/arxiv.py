"""Real arXiv API client (https://info.arxiv.org/help/api/).

Uses the public Atom endpoint, respects arXiv's request to wait ~3 seconds between
calls, and parses results into normalised ``Paper`` objects.
"""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from typing import Callable

import requests

from sources.http import RateLimiter, get_with_retry
from sources.models import Paper, SourceError
from sources.normalize import make_paper

ARXIV_API_URL = "https://export.arxiv.org/api/query"
NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}
# Shared across clients in this process so concurrent use still respects arXiv's limit.
ARXIV_RATE_LIMITER = RateLimiter(min_interval=3.0)


def _quote_term(term: str) -> str:
    term = term.replace('"', " ").strip()
    return f'all:"{term}"' if " " in term else f"all:{term}"


def build_query(keywords: list[str], exclusions: list[str] | None = None,
                categories: list[str] | None = None) -> str:
    """Build an arXiv search_query string from keywords, exclusions and categories."""
    if not keywords:
        raise ValueError("at least one keyword is required for an arXiv search")
    query = "(" + " OR ".join(_quote_term(k) for k in keywords) + ")"
    if categories:
        query += " AND (" + " OR ".join(f"cat:{c}" for c in categories) + ")"
    for ex in exclusions or []:
        query += f" ANDNOT {_quote_term(ex)}"
    return query


def parse_atom(xml_text: str | bytes) -> list[Paper]:
    """Parse an arXiv Atom feed. Raises ``SourceError`` for malformed or error feeds."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise SourceError(f"malformed arXiv response: {exc}") from exc
    papers: list[Paper] = []
    for entry in root.findall("atom:entry", NS):
        entry_id = (entry.findtext("atom:id", default="", namespaces=NS) or "").strip()
        title = entry.findtext("atom:title", default="", namespaces=NS)
        if "api/errors" in entry_id or (title or "").strip().lower() == "error":
            summary = entry.findtext("atom:summary", default="", namespaces=NS)
            raise SourceError(f"arXiv API error: {(summary or '').strip()[:200]}")
        link = entry_id
        for ln in entry.findall("atom:link", NS):
            if ln.get("rel") == "alternate" and ln.get("href"):
                link = ln.get("href")
        papers.append(
            make_paper(
                raw_id=entry_id,
                title=title,
                abstract=entry.findtext("atom:summary", default="", namespaces=NS),
                authors=[a.findtext("atom:name", default="", namespaces=NS)
                         for a in entry.findall("atom:author", NS)],
                published=entry.findtext("atom:published", default="", namespaces=NS),
                url=link,
                categories=[c.get("term", "") for c in entry.findall("atom:category", NS)],
                source="arxiv",
            )
        )
    return papers


class ArxivClient:
    def __init__(self, session: requests.Session | None = None, timeout: float = 20.0,
                 max_retries: int = 3, backoff: float = 3.0,
                 sleep: Callable[[float], None] = time.sleep,
                 rate_limiter: RateLimiter | None = ARXIV_RATE_LIMITER):
        self.session = session
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.sleep = sleep
        self.rate_limiter = rate_limiter

    def search(self, keywords: list[str], *, exclusions: list[str] | None = None,
               categories: list[str] | None = None, max_results: int = 25, start: int = 0,
               request_guard: Callable[[], None] | None = None) -> list[Paper]:
        params = {
            "search_query": build_query(keywords, exclusions, categories),
            "start": max(0, start),
            "max_results": max(1, min(max_results, 100)),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        resp = get_with_retry(
            ARXIV_API_URL, params=params, session=self.session, timeout=self.timeout,
            max_retries=self.max_retries, backoff=self.backoff, sleep=self.sleep,
            request_guard=request_guard, rate_limiter=self.rate_limiter,
        )
        return parse_atom(resp.content)
