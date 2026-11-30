"""Normalisation, de-duplication, arXiv/RSS parsing and HTTP failure handling."""
from __future__ import annotations

import pytest
import requests

from conftest import load_fixture
from safety.guardrails import BudgetExceeded
from sources.arxiv import ArxivClient, build_query, parse_atom
from sources.demo import DemoOutageSource, DemoSource, load_demo_papers
from sources.http import RateLimiter, get_with_retry
from sources.models import SourceError
from sources.normalize import (clean_text, deduplicate, make_paper, normalize_arxiv_id, safe_url,
                               title_fingerprint)
from sources.rss import parse_feed


# ---------------------------------------------------------------- normalisation
@pytest.mark.parametrize("raw,expected", [
    ("http://arxiv.org/abs/2611.01234v2", "arxiv:2611.01234"),
    ("2611.01234", "arxiv:2611.01234"),
    ("oai:arXiv.org:2611.09999v1", "arxiv:2611.09999"),
    ("https://arxiv.org/abs/cs.AI/0601001v1", "arxiv:cs.AI/0601001"),
    ("https://example.com/paper", None),
    (None, None),
])
def test_normalize_arxiv_id(raw, expected):
    assert normalize_arxiv_id(raw) == expected


def test_clean_text_strips_control_and_bidi_characters():
    assert clean_text("  Hello\x00‮  world\n\t!  ") == "Hello world !"
    assert clean_text("x" * 50, max_len=10).endswith("…")


def test_safe_url_only_allows_http():
    assert safe_url("https://arxiv.org/abs/1") == "https://arxiv.org/abs/1"
    assert safe_url("javascript:alert(1)") == ""
    assert safe_url("file:///etc/passwd") == ""


def test_make_paper_normalises_fields():
    p = make_paper(title="  A  title ", url="http://arxiv.org/abs/2611.00001v3", source="arxiv",
                   published="2026-11-20T18:00:00Z", authors=[" A ", ""], abstract="x\ny")
    assert p.paper_id == "arxiv:2611.00001"
    assert p.title == "A title" and p.abstract == "x y"
    assert p.published == "2026-11-20" and p.authors == ["A"]


def test_title_fingerprint_ignores_case_and_punctuation():
    assert title_fingerprint("Budgeted Planning: for Agents!") == title_fingerprint("budgeted planning for agents")


# ---------------------------------------------------------------- de-duplication
def test_deduplicate_by_id_and_title():
    a = make_paper(title="Paper One", url="https://arxiv.org/abs/2611.00001", source="arxiv")
    a_rss = make_paper(title="Paper One (v2)", url="https://arxiv.org/abs/2611.00001v2", source="rss")
    b = make_paper(title="Paper Two", url="https://x.org/2", source="rss")
    b_dup_title = make_paper(title="paper two", url="https://y.org/other", source="rss")
    unique, dups = deduplicate([a, a_rss, b, b_dup_title])
    assert [p.title for p in unique] == ["Paper One", "Paper Two"]
    assert len(dups) == 2


def test_deduplicate_respects_previously_seen_sets():
    seen_ids, seen_titles = set(), set()
    a = make_paper(title="Paper One", url="https://arxiv.org/abs/2611.00001", source="arxiv")
    deduplicate([a], seen_ids, seen_titles)
    unique, dups = deduplicate([a], seen_ids, seen_titles)
    assert unique == [] and len(dups) == 1


# ---------------------------------------------------------------- arXiv
def test_build_query_combines_keywords_categories_exclusions():
    q = build_query(["LLM agents", "agentic"], ["robotics"], ["cs.AI", "cs.MA"])
    assert q == '(all:"LLM agents" OR all:agentic) AND (cat:cs.AI OR cat:cs.MA) ANDNOT all:robotics'
    with pytest.raises(ValueError):
        build_query([])


def test_parse_atom_extracts_all_fields():
    papers = parse_atom(load_fixture("arxiv_sample.xml"))
    assert len(papers) == 2
    p = papers[0]
    assert p.paper_id == "arxiv:2611.01234"
    assert p.title == "Safe Tool Use for LLM Agents"
    assert p.authors == ["Alice Example", "Bob Example"]
    assert p.published == "2026-11-20"
    assert p.categories == ["cs.AI", "cs.CR"]
    assert p.url == "http://arxiv.org/abs/2611.01234v2"
    assert p.abstract.startswith("We study tool use")
    assert p.source == "arxiv"


def test_parse_atom_errors():
    with pytest.raises(SourceError):
        parse_atom("<not xml")
    err = ('<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/api/errors#x</id>'
           '<title>Error</title><summary>bad query</summary></entry></feed>')
    with pytest.raises(SourceError, match="bad query"):
        parse_atom(err)


# ---------------------------------------------------------------- RSS
def test_parse_feed_cleans_arxiv_rss_items():
    papers = parse_feed(load_fixture("rss_sample.xml"), "https://rss.arxiv.org/rss/cs.AI")
    assert papers[0].paper_id == "arxiv:2611.01234"  # same ID as the arXiv API entry -> dedupes
    assert papers[0].abstract == "We study tool use by LLM agents and propose a permission layer."
    assert papers[0].authors == ["Alice Example", "Bob Example"]
    assert papers[1].title == "Agentic Systems for Scientific Discovery"  # HTML stripped
    assert papers[1].abstract == "We present agentic systems for discovery."
    assert papers[0].source == "rss:rss.arxiv.org/rss/cs.AI"


def test_parse_feed_rejects_garbage():
    with pytest.raises(SourceError):
        parse_feed(b"\x00\x01 definitely not a feed <<<", "https://x.org/feed")


# ---------------------------------------------------------------- HTTP retries / failures
class FakeResponse:
    def __init__(self, status=200, content=b"ok", headers=None):
        self.status_code = status
        self.content = content
        self.headers = headers or {}


class FakeSession:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append((url, params, timeout, headers))
        o = self.outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o


def test_retry_on_timeout_then_success():
    s = FakeSession([requests.Timeout(), FakeResponse(200, b"done")])
    sleeps = []
    resp = get_with_retry("https://x", session=s, sleep=sleeps.append, max_retries=3)
    assert resp.content == b"done" and len(s.calls) == 2 and sleeps == [2.0]
    assert "FenfindAI" in s.calls[0][3]["User-Agent"] and s.calls[0][2] == 20.0


def test_retry_on_503_and_honours_retry_after():
    s = FakeSession([FakeResponse(503, headers={"Retry-After": "7"}), FakeResponse(200)])
    sleeps = []
    get_with_retry("https://x", session=s, sleep=sleeps.append)
    assert sleeps == [7.0]


def test_non_retryable_status_fails_fast():
    s = FakeSession([FakeResponse(404)])
    with pytest.raises(SourceError, match="HTTP 404"):
        get_with_retry("https://x", session=s, sleep=lambda _: None)
    assert len(s.calls) == 1


def test_exhausted_retries_raise_source_error():
    s = FakeSession([requests.ConnectionError()] * 3)
    with pytest.raises(SourceError, match="failed after 3 attempts"):
        get_with_retry("https://x", session=s, sleep=lambda _: None, max_retries=3)


def test_request_guard_runs_before_every_attempt_and_can_abort():
    s = FakeSession([requests.Timeout(), requests.Timeout(), FakeResponse(200)])
    count = {"n": 0}

    def guard():
        count["n"] += 1
        if count["n"] > 2:
            raise BudgetExceeded("source_requests")

    with pytest.raises(BudgetExceeded):
        get_with_retry("https://x", session=s, sleep=lambda _: None, request_guard=guard)
    assert len(s.calls) == 2  # third HTTP request was never sent


def test_rate_limiter_waits_between_requests():
    t = {"now": 100.0}
    slept = []
    rl = RateLimiter(3.0, clock=lambda: t["now"], sleep=lambda d: slept.append(d))
    rl.wait()
    t["now"] += 1.0
    rl.wait()
    assert slept == [2.0]


def test_arxiv_client_search_end_to_end_with_mock_session():
    s = FakeSession([FakeResponse(200, load_fixture("arxiv_sample.xml").encode())])
    client = ArxivClient(session=s, rate_limiter=None, sleep=lambda _: None)
    papers = client.search(["LLM agents"], categories=["cs.AI"], max_results=5, start=10)
    params = s.calls[0][1]
    assert params["start"] == 10 and params["max_results"] == 5 and "cat:cs.AI" in params["search_query"]
    assert len(papers) == 2


def test_arxiv_client_api_down_raises_source_error():
    s = FakeSession([FakeResponse(500)] * 3)
    with pytest.raises(SourceError):
        ArxivClient(session=s, rate_limiter=None, sleep=lambda _: None).search(["agents"])


# ---------------------------------------------------------------- demo sources
def test_demo_papers_are_labelled_and_never_point_to_real_sites():
    papers = load_demo_papers()
    assert len(papers) >= 10
    assert all(p.is_demo and p.source == "demo-sample" for p in papers)
    assert all(p.url.startswith("https://example.org/fenfindai-demo/") for p in papers)


def test_demo_source_paging_and_outage():
    src = DemoSource()
    assert len(src.search(5, 0)) == 5 and src.search(5, 0)[0].paper_id != src.search(5, 5)[0].paper_id
    with pytest.raises(SourceError, match="simulated outage"):
        DemoOutageSource().fetch()
