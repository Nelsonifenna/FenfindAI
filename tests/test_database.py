"""SQLite library, runs, traces, briefings, settings, exports."""
from __future__ import annotations

from agent.runner import load_config, save_config
from config.settings import ResearchConfig
from reports.export import papers_to_csv, papers_to_markdown, traces_to_csv, traces_to_json


def _rec(pid="arxiv:1", **kw):
    base = {"paper_id": pid, "title": f"Title {pid}", "title_key": f"title {pid}", "abstract": "abs",
            "authors": ["A"], "source": "arxiv", "url": "https://arxiv.org/abs/1", "categories": ["cs.AI"],
            "topic": "T", "keyword_score": 50, "status": "screened", "is_demo": False}
    base.update(kw)
    return base


def test_upsert_reports_new_vs_existing_and_keeps_first_seen(db):
    assert db.upsert_paper(_rec(first_seen="2026-01-01T00:00:00+00:00")) is True
    assert db.upsert_paper(_rec(keyword_score=60)) is False
    row = db.get_paper("arxiv:1")
    assert row["first_seen"] == "2026-01-01T00:00:00+00:00" and row["keyword_score"] == 60
    assert row["authors"] == ["A"] and row["categories"] == ["cs.AI"]


def test_analysis_is_not_overwritten_by_later_screening(db):
    db.upsert_paper(_rec(status="analysed", relevance_score=90, summary="S", analysis={"summary": "S"},
                         analysis_engine="gemini:m"))
    db.upsert_paper(_rec(status="screened", relevance_score=None, analysis=None))
    row = db.get_paper("arxiv:1")
    assert row["status"] == "analysed" and row["relevance_score"] == 90 and row["summary"] == "S"


def test_search_filters_and_sorting(db):
    db.upsert_paper(_rec("a", title="Agent memory", relevance_score=90, status="analysed", topic="T1"))
    db.upsert_paper(_rec("b", title="Galaxy shapes", keyword_score=10, status="below_threshold", topic="T2"))
    db.upsert_paper(_rec("c", title="Agent tools", relevance_score=70, status="analysed", topic="T1", is_demo=True))
    assert [p["paper_id"] for p in db.search_papers("agent")] == ["a", "c"]
    assert [p["paper_id"] for p in db.search_papers(topic="T2")] == ["b"]
    assert [p["paper_id"] for p in db.search_papers(min_score=80)] == ["a"]
    assert [p["paper_id"] for p in db.search_papers(mode="demo")] == ["c"]
    assert [p["paper_id"] for p in db.search_papers(sort="title")] == ["a", "c", "b"]
    assert [p["paper_id"] for p in db.search_papers(statuses=["analysed"], sort="relevance")] == ["a", "c"]
    assert db.list_topics() == ["T1", "T2"]
    assert db.count_papers() == {"total": 3, "analysed": 2, "relevant": 2}


def test_find_existing_by_id_or_title_key(db):
    db.upsert_paper(_rec("arxiv:9", title_key="same title"))
    found = db.find_existing(["rss:other"], ["same title"])
    assert found["same title"]["paper_id"] == "arxiv:9"


def test_delete_demo_data_only_removes_demo_rows(db):
    db.upsert_paper(_rec("live"))
    db.upsert_paper(_rec("demo", is_demo=True))
    assert db.delete_demo_data() == 1
    assert db.get_paper("live") and not db.get_paper("demo")


def test_run_lifecycle_stop_flag_and_stale_detection(db):
    rid = db.create_run("demo", "T", {})
    assert db.get_active_run()["run_id"] == rid
    assert not db.is_stop_requested(rid)
    db.request_stop(rid)
    assert db.is_stop_requested(rid)
    db.update_run(rid, heartbeat="2000-01-01T00:00:00+00:00")
    assert db.mark_stale_runs(60) == 1
    assert db.get_run(rid)["status"] == "interrupted" and db.get_active_run() is None


def test_traces_and_briefings_roundtrip(db):
    rid = db.create_run("demo", "T", {})
    db.add_trace(rid, stage="s", action="a", status="ok")
    db.add_trace(rid, stage="s", action="b", status="error", error="boom")
    traces = db.get_traces(rid)
    assert [t["action"] for t in traces] == ["a", "b"]
    assert db.get_traces(rid, after_id=traces[0]["id"])[0]["action"] == "b"
    db.save_briefing(rid, "T", "demo", "# md", {"k": 1})
    assert db.list_briefings()[0]["data"] == {"k": 1}
    assert "boom" in traces_to_csv(traces) and '"action": "b"' in traces_to_json(traces)


def test_config_persists_and_invalid_config_falls_back_to_default(db):
    save_config(db, ResearchConfig(topic="Quantum agents", max_cycles=3))
    assert load_config(db).topic == "Quantum agents"
    db.set_setting("research_config", {"max_cycles": 999})
    assert load_config(db).max_cycles == ResearchConfig().max_cycles


def test_exports(db):
    db.upsert_paper(_rec("x", title="=HYPERLINK(evil)", summary="sum", is_demo=True))
    papers = db.search_papers()
    csv_text = papers_to_csv(papers)
    assert "'=HYPERLINK(evil)" in csv_text  # formula injection neutralised
    md = papers_to_markdown(papers)
    assert "DEMO SAMPLE" in md and "\\(evil\\)" in md
