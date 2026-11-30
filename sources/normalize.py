"""Normalisation and de-duplication of research items."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from urllib.parse import quote, urlparse

from sources.models import Paper

_NEW_ARXIV_ID = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5})(?:v\d+)?(?![\d])")
_OLD_ARXIV_ID = re.compile(r"([a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏‪-‮⁦-⁩]")
_TAGS = re.compile(r"<[^>]+>")

MAX_TITLE_LEN = 500
MAX_ABSTRACT_LEN = 6000


def clean_text(value: str | None, max_len: int | None = None) -> str:
    """Strip control / bidi characters and collapse whitespace."""
    if not value:
        return ""
    value = unicodedata.normalize("NFKC", str(value))
    value = _CONTROL_CHARS.sub("", value)
    value = " ".join(value.split())
    if max_len and len(value) > max_len:
        value = value[: max_len - 1].rstrip() + "…"
    return value


def strip_html(value: str | None) -> str:
    import html

    return clean_text(html.unescape(_TAGS.sub(" ", value or "")))


def normalize_arxiv_id(raw: str | None) -> str | None:
    """Return 'arxiv:<id>' without version suffix, or None if no arXiv ID is present."""
    if not raw:
        return None
    m = _NEW_ARXIV_ID.search(raw)
    if m:
        return f"arxiv:{m.group(1)}"
    m = _OLD_ARXIV_ID.search(raw)
    if m:
        return f"arxiv:{m.group(1)}"
    return None


def safe_url(url: str | None) -> str:
    """Only allow http(s) URLs to be stored/rendered; anything else becomes ''."""
    if not url:
        return ""
    url = clean_text(url, 1000)
    parsed = urlparse(url)
    if parsed.scheme.lower() in ("http", "https") and parsed.netloc:
        # Percent-encode characters that could break out of a Markdown/HTML link: ( ) [ ] < > " space
        return quote(url, safe=":/?#@!$&'*+,;=%~.-_")
    return ""


def fallback_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}:{digest}"


def title_fingerprint(title: str) -> str:
    """Case/punctuation-insensitive title key used to catch cross-source duplicates."""
    tokens = re.findall(r"[a-z0-9]+", clean_text(title).lower())
    return " ".join(tokens)


def make_paper(
    *,
    title: str,
    url: str,
    source: str,
    abstract: str = "",
    authors: list[str] | None = None,
    published: str | None = None,
    categories: list[str] | None = None,
    raw_id: str | None = None,
    is_demo: bool = False,
    paper_id: str | None = None,
) -> Paper:
    """Build a normalised ``Paper`` from raw source fields."""
    title = clean_text(title, MAX_TITLE_LEN) or "(untitled)"
    url = safe_url(url)
    pid = paper_id or normalize_arxiv_id(raw_id) or normalize_arxiv_id(url) or fallback_id(
        "item", url or title
    )
    published_iso = None
    if published:
        m = re.search(r"\d{4}-\d{2}-\d{2}", published)
        published_iso = m.group(0) if m else None
    return Paper(
        paper_id=pid,
        title=title,
        abstract=clean_text(abstract, MAX_ABSTRACT_LEN),
        authors=[a for a in (clean_text(x, 120) for x in (authors or [])) if a][:50],
        published=published_iso,
        url=url,
        categories=[c for c in (clean_text(x, 40) for x in (categories or [])) if c][:20],
        source=source,
        is_demo=is_demo,
    )


def deduplicate(
    papers: list[Paper], seen_ids: set[str] | None = None, seen_titles: set[str] | None = None
) -> tuple[list[Paper], list[Paper]]:
    """Split ``papers`` into (unique, duplicates).

    A paper is a duplicate if its ID or title fingerprint was already seen, either
    earlier in ``papers`` or in the optional ``seen_*`` sets (which are updated in place).
    """
    seen_ids = seen_ids if seen_ids is not None else set()
    seen_titles = seen_titles if seen_titles is not None else set()
    unique: list[Paper] = []
    dups: list[Paper] = []
    for p in papers:
        fp = title_fingerprint(p.title)
        if p.paper_id in seen_ids or (fp and fp in seen_titles):
            dups.append(p)
            continue
        seen_ids.add(p.paper_id)
        if fp:
            seen_titles.add(fp)
        unique.append(p)
    return unique, dups
