"""End-to-end research runs (demo mode, mocked live mode, LLM path, failures, budgets)."""
from __future__ import annotations

from agent.agent import SourceAdapter
from agent.analyzer import GeminiAnalyzer
from agent.runner import build_sources, run_blocking
from config.settings import ResearchConfig
from conftest import (FakeGeminiClient, good_analysis_json, good_synthesis_json, load_fixture, make_agent)
from sources.arxiv import ArxivClient
from sources.models import SourceError
from sources.normalize import make_paper
from sources.rss import RssClient
from test_sources import FakeResponse, FakeSession


def _actions(db, run_id):
    return [t["action"] for t in db.get_traces(run_id)]


# ---------------------------------------------------------------- demo mode
def test_demo_run_completes_full_cycle(db, demo_config):
    agent = make_agent(demo_config, db)
    result = agent.run()
    s = result["stats"]
    assert result["status"] == "completed", result
    assert s["papers_found"] == 14 and s["duplicates_in_run"] == 1 and s["new_papers"] == 13
    assert s["cycles"] == 2                       # agent decided to run a second collection cycle
    assert s["sources_failed"] == ["demo-feed (simulated outage)"]  # recovered from outage
    assert s["analysed"] == 10 and s["fallback_analysed"] == 10 and s["llm_analysed"] == 0
    assert s["flagged_untrusted"] == 1

    run = db.get_run(agent.run_id)
    assert run["status"] == "completed" and run["ended_at"] and run["stats"]["analysed"] == 10
    acts = _actions(db, agent.run_id)
    for expected in ("run_started", "decide:collect", "source_failed", "decide:evaluate", "duplicates_removed",
                     "untrusted_content_flagged", "decide:new_cycle", "end_collection", "decide:analyse",
                     "paper_assessed", "decide:brief", "briefing_saved", "run_completed"):
        assert expected in acts, expected

    briefing = db.list_briefings()[0]
    assert briefing["run_id"] == agent.run_id and "DEMO MODE" in briefing["markdown"]
    for section in ("Top discoveries", "Major themes", "Interesting developments",
                    "Research gaps", "Suggested next research directions"):
        assert section in briefing["markdown"]
    lib = db.search_papers(mode="demo")
    assert len(lib) == 13 and all(p["is_demo"] for p in lib)
    assert db.search_papers(mode="live") == []


def test_second_run_detects_library_duplicates_and_skips_reanalysis(db, demo_config):
    make_agent(demo_config, db).run()
    agent = make_agent(demo_config, db)
    result = agent.run()
    s = result["stats"]
    assert result["status"] == "completed"
    assert s["new_papers"] == 0 and s["duplicates_in_library"] == 13 and s["analysed"] == 0
    assert "skip_known" in _actions(db, agent.run_id)


def test_trace_entries_have_required_fields(db, demo_config):
    agent = make_agent(demo_config, db)
    agent.run()
    for t in db.get_traces(agent.run_id):
        assert t["ts"] and t["run_id"] == agent.run_id and t["stage"] and t["action"] and t["status"]
    tool_rows = [t for t in db.get_traces(agent.run_id) if t["action"] == "tool_call"]
    assert {t["tool"] for t in tool_rows} >= {"load_demo_papers", "deduplicate", "score_relevance",
                                              "scan_untrusted_content", "analyse_paper", "save_papers",
                                              "generate_briefing"}


def test_run_blocking_prevents_concurrent_runs(db, demo_config):
    db.create_run("demo", "T", {})  # an active run with a fresh heartbeat
    try:
        run_blocking(demo_config, db)
        raise AssertionError("expected RunAlreadyActive")
    except Exception as exc:
        assert type(exc).__name__ == "RunAlreadyActive"


# ---------------------------------------------------------------- live mode (mocked network)
def test_live_mode_with_mocked_arxiv_and_rss_dedupes_across_sources(db):
    cfg = ResearchConfig(mode="live", max_papers_retrieve=25, rss_feeds=["https://rss.arxiv.org/rss/cs.AI"])
    arxiv = ArxivClient(session=FakeSession([FakeResponse(200, load_fixture("arxiv_sample.xml").encode())]),
                        rate_limiter=None, sleep=lambda _: None)
    rss = RssClient(session=FakeSession([FakeResponse(200, load_fixture("rss_sample.xml").encode())]),
                    sleep=lambda _: None)
    sources = build_sources(cfg, arxiv=arxiv, rss=rss)
    assert [s.name for s in sources] == ["arxiv", "rss:rss.arxiv.org/rss/cs.AI"]
    agent = make_agent(cfg, db, sources=sources)
    result = agent.run()
    s = result["stats"]
    assert result["status"] == "completed"
    assert s["papers_found"] == 4 and s["duplicates_in_run"] == 1 and s["new_papers"] == 3
    assert s["cycles"] == 1  # arXiv returned fewer than a page -> agent observed no more results
    assert all(not p["is_demo"] for p in db.search_papers())
    assert "DEMO MODE" not in db.list_briefings()[0]["markdown"]


def test_live_mode_all_sources_down_still_finishes_honestly(db):
    cfg = ResearchConfig(mode="live", rss_feeds=["https://feed.example/x"], max_source_requests=20)
    arxiv = ArxivClient(session=FakeSession([FakeResponse(503)] * 10), rate_limiter=None, sleep=lambda _: None)
    rss = RssClient(session=FakeSession([FakeResponse(500)] * 10), sleep=lambda _: None)
    agent = make_agent(cfg, db, sources=build_sources(cfg, arxiv=arxiv, rss=rss))
    result = agent.run()
    s = result["stats"]
    assert result["status"] == "completed"
    assert s["sources_checked"] == [] and len(s["sources_failed"]) == 2 and s["papers_found"] == 0
    assert "No new relevant papers" in db.list_briefings()[0]["markdown"]


def test_no_sources_enabled_fails_cleanly(db):
    cfg = ResearchConfig(mode="live", sources=[])
    result = make_agent(cfg, db, sources=[]).run()
    assert result["status"] == "failed" and "no sources" in result["error"]
    assert db.list_briefings() == []


# ---------------------------------------------------------------- LLM path (mocked Gemini)
def _llm_agent(db, cfg, responder):
    client = FakeGeminiClient(responder)
    g = GeminiAnalyzer("unused", "test-model", client=client)
    return make_agent(cfg, db, analyzer=g, analyzer_note="mock gemini"), client


def test_llm_analysis_and_synthesis_used_when_available(db):
    cfg = ResearchConfig(mode="demo", demo_step_delay=0, max_papers_analyse=3, max_llm_calls=10)

    def responder(prompt, config):
        return good_synthesis_json() if "Paper analyses" in prompt else good_analysis_json(88)

    agent, client = _llm_agent(db, cfg, responder)
    result = agent.run()
    assert result["status"] == "completed"
    assert result["stats"]["llm_analysed"] == 3 and len(client.prompts) == 4  # 3 analyses + 1 synthesis
    md = db.list_briefings()[0]["markdown"]
    assert "gemini:test\\-model" in md and "T1" in md


def test_llm_budget_reserves_call_for_briefing_then_falls_back(db):
    cfg = ResearchConfig(mode="demo", demo_step_delay=0, max_papers_analyse=5, max_llm_calls=3)

    def responder(prompt, config):
        return good_synthesis_json() if "Paper analyses" in prompt else good_analysis_json(88)

    agent, client = _llm_agent(db, cfg, responder)
    result = agent.run()
    s = result["stats"]
    assert s["llm_analysed"] == 2 and s["fallback_analysed"] == 3
    assert len(client.prompts) == 3 and result["budget"]["llm_calls"] == "3/3"
    assert "switch_to_fallback" in _actions(db, agent.run_id)


def test_llm_failures_trigger_fallback_and_run_still_completes(db):
    cfg = ResearchConfig(mode="demo", demo_step_delay=0, max_papers_analyse=4)

    def responder(prompt, config):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    agent, client = _llm_agent(db, cfg, responder)
    result = agent.run()
    s = result["stats"]
    assert result["status"] == "completed"
    assert s["llm_analysed"] == 0 and s["fallback_analysed"] == 4
    assert len(client.prompts) == 2  # gave up on the LLM after 2 consecutive failures
    assert _actions(db, agent.run_id).count("llm_failed") == 2


def test_llm_low_score_excludes_paper_from_top_discoveries(db):
    cfg = ResearchConfig(mode="demo", demo_step_delay=0, max_papers_analyse=2)
    agent, _ = _llm_agent(db, cfg, lambda p, c: good_synthesis_json() if "Paper analyses" in p
                          else good_analysis_json(10))
    agent.run()
    assert {p["status"] for p in db.search_papers(statuses=["analysed", "analysed_low"])} == {"analysed_low"}


# ---------------------------------------------------------------- execution limits
def test_source_request_budget_limits_collection(db, demo_config):
    cfg = demo_config.model_copy(update={"max_source_requests": 1})
    agent = make_agent(cfg, db)
    result = agent.run()
    assert result["budget"]["source_requests"] == "1/1"
    assert result["stats"]["papers_found"] == 8 and result["stats"]["cycles"] == 1
    assert result["status"] == "completed"


def test_retrieval_cap_keeps_highest_scoring(db, demo_config):
    from sources.demo import load_demo_papers
    papers = load_demo_papers()  # one big batch, like an RSS feed with many items
    cfg = demo_config.model_copy(update={"max_papers_retrieve": 3})
    agent = make_agent(cfg, db, sources=[SourceAdapter("bulk", "fetch_rss", lambda c, g: (g(), (papers, False))[1])])
    result = agent.run()
    kept = db.search_papers()
    assert len(kept) == 3 and result["stats"]["dropped_by_cap"] == 10  # 13 unique - 3 kept
    assert min(p["keyword_score"] for p in kept) >= 80
    assert "retrieval_cap" in _actions(db, agent.run_id)


def test_source_request_budget_exhaustion_is_reported(db):
    cfg = ResearchConfig(mode="live", rss_feeds=["https://feed.example/x"], max_source_requests=8)
    arxiv = ArxivClient(session=FakeSession([FakeResponse(503)] * 10), rate_limiter=None, sleep=lambda _: None)
    rss = RssClient(session=FakeSession([FakeResponse(500)] * 10), sleep=lambda _: None)
    agent = make_agent(cfg, db, sources=build_sources(cfg, arxiv=arxiv, rss=rss))
    result = agent.run()
    assert result["budget"]["source_requests"] == "8/8" and result["status"] == "completed"
    acts = _actions(db, agent.run_id)
    assert "budget_exhausted" in acts or "skip_collection" in acts


def test_timeout_produces_partial_status_not_completed(db, demo_config):
    t = {"now": 0.0}

    def slow_fetch(cycle, guard):
        guard()
        t["now"] += 1000  # simulate a source that takes "1000 s"
        return [make_paper(title="LLM agents", abstract="LLM agents", url="https://x.org/1", source="s")], True

    from agent.runner import create_agent
    rid = db.create_run("demo", "T", {})
    agent = create_agent(demo_config.model_copy(update={"run_timeout_seconds": 60}), db, rid,
                         sources=[SourceAdapter("slow", "load_demo_papers", slow_fetch)],
                         sleep=lambda s: None)
    agent.budget._clock = lambda: t["now"]
    agent.budget._start = 0.0
    result = agent.run()
    assert result["status"] == "partial" and "timeout" in result["end_reason"]
    assert db.get_run(rid)["status"] == "partial"


def test_source_error_is_retried_once_then_marked_unavailable(db, demo_config):
    calls = {"n": 0}

    def flaky(cycle, guard):
        guard()
        calls["n"] += 1
        raise SourceError("boom")

    agent = make_agent(demo_config, db, sources=[SourceAdapter("flaky", "fetch_rss", flaky)])
    result = agent.run()
    assert calls["n"] == 2 and result["stats"]["sources_failed"] == ["flaky"]
