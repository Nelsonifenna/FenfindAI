"""Headless render tests for every dashboard page (Streamlit AppTest), on a populated DB."""
from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from agent.runner import run_blocking
from config.settings import ResearchConfig, get_env_settings
from database.db import Database

PAGE_SCRIPT = """
import streamlit as st
from ui import dashboard as d
d.inject_css()
d.page_{name}()
"""


@pytest.fixture
def populated():
    db = Database(get_env_settings().db_path)  # path from the isolated test env
    run_blocking(ResearchConfig(mode="demo", demo_step_delay=0), db, sleep=lambda s: None)
    return db


def _render(name: str) -> AppTest:
    at = AppTest.from_string(PAGE_SCRIPT.format(name=name), default_timeout=30).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.mark.parametrize("name", ["overview", "library", "briefings", "activity", "settings"])
def test_pages_render_empty_state_without_errors(name):
    _render(name)


@pytest.mark.parametrize("name", ["overview", "library", "briefings", "activity", "settings"])
def test_pages_render_with_data(populated, name):
    _render(name)


def test_overview_shows_run_metrics(populated):
    at = _render("overview")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Papers discovered"] == "14" and metrics["Analysed"] == "10"
    labels = [b.label for b in at.button]
    assert "▶ Start research" in labels and "■ Stop agent" in labels


def test_library_lists_papers_and_flags_injection(populated):
    at = _render("library")
    html = " ".join(m.value for m in at.markdown)
    assert "embedded instructions" in html and "demo sample" in html


def test_settings_save_persists_config(populated):
    at = _render("settings")
    at.text_area[0].set_value("Retrieval-augmented agents")
    at.button[0].click().run()  # "Save settings" (first form submit button)
    assert not at.exception
    from agent.runner import load_config
    assert load_config(populated).topic == "Retrieval-augmented agents"


def test_untrusted_markdown_cannot_inject_images_or_links_in_html_blocks():
    db = Database(get_env_settings().db_path)
    db.upsert_paper({"paper_id": "x", "title": "Agents ![x](https://attacker.example/beacon.png) <img src=y>",
                     "authors": ["[a](https://evil.example)"], "status": "analysed", "relevance_score": 90,
                     "url": "https://x.org", "is_demo": False})
    at = _render("library")
    rendered = " ".join(m.value for m in at.markdown)
    assert "![x](" not in rendered and "[a](" not in rendered and "<img" not in rendered
    assert "!\\[x\\]\\(https://attacker.example/beacon.png\\)" in rendered  # shown as literal text


def test_stop_button_in_ui_sets_kill_switch():
    db = Database(get_env_settings().db_path)
    run_id = db.create_run("demo", "T", {})  # simulate an active run
    at = _render("overview")
    stop = next(b for b in at.button if b.label == "■ Stop agent")
    assert not stop.disabled
    stop.click().run()
    assert db.is_stop_requested(run_id)
    start = next(b for b in at.button if b.label == "▶ Start research")
    assert start.disabled  # cannot start a second run while one is active
