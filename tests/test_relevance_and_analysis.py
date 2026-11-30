"""Relevance ranking, heuristic fallback and Gemini analyzer behaviour (mocked)."""
from __future__ import annotations

import pytest

from agent.analyzer import (AnalyzerError, GeminiAnalyzer, HeuristicAnalyzer, make_analyzer)
from agent.relevance import score_paper, topic_terms
from config.settings import EnvSettings, ResearchConfig
from conftest import FAKE_KEY, FakeGeminiClient, good_analysis_json
from pydantic import SecretStr
from sources.demo import load_demo_papers
from sources.normalize import make_paper


def _p(title, abstract=""):
    return make_paper(title=title, abstract=abstract, url="https://x.org/1", source="test")


# ---------------------------------------------------------------- relevance
def test_relevant_paper_outscores_irrelevant_one():
    cfg = ResearchConfig()
    rel = score_paper(_p("Safety of LLM agents", "We study agent safety for autonomous agents with tool use."), cfg)
    irr = score_paper(_p("Protein folding", "Molecular dynamics of beta sheets."), cfg)
    assert rel.score > 70 and irr.score == 0
    assert "LLM agents" in rel.matched_terms and "Matched" in rel.explanation


def test_title_match_weighs_more_than_abstract_match():
    cfg = ResearchConfig(keywords=["tool use"], topic="xyz")
    in_title = score_paper(_p("Tool use at scale", "Nothing else."), cfg)
    in_abs = score_paper(_p("A study", "This covers tool use."), cfg)
    assert in_title.score > in_abs.score > 0


def test_exclusions_zero_the_score():
    cfg = ResearchConfig(exclusions=["robotics"])
    r = score_paper(_p("LLM agents for robotics", "Autonomous agents."), cfg)
    assert r.score == 0 and r.excluded_by == "robotics"


def test_plural_and_topic_phrases_are_matched():
    cfg = ResearchConfig(keywords=["agent"], topic="Agent infrastructure.")
    assert "agent infrastructure" in [t.lower() for t in topic_terms(cfg)]
    assert score_paper(_p("Agents everywhere"), cfg).score > 0


def test_demo_ranking_puts_off_topic_papers_last():
    cfg = ResearchConfig()
    scored = sorted(((score_paper(p, cfg).score, p.title) for p in load_demo_papers()), reverse=True)
    bottom = {t for _, t in scored[-3:]}
    assert bottom == {"Protein Folding Dynamics Under Thermal Stress",
                      "Galaxy Morphology Classification with Convolutional Networks",
                      "Crop Yield Forecasting from Satellite Imagery"}


# ---------------------------------------------------------------- heuristic fallback
def test_heuristic_analysis_is_extractive_and_labelled():
    cfg = ResearchConfig()
    p = load_demo_papers()[0]
    a = HeuristicAnalyzer().analyse(p, cfg, score_paper(p, cfg))
    assert a.engine == "heuristic-fallback" and a.basis == "abstract-only"
    assert a.summary.startswith("[Extractive summary - no LLM]")
    assert "We propose BudgetPlan" in a.approach
    assert "stationary tool latency" in a.limitations
    assert a.follow_up_question.startswith("[Template question]")


def test_heuristic_says_not_stated_rather_than_inventing():
    cfg = ResearchConfig()
    p = _p("LLM agents", "LLM agents are studied.")
    a = HeuristicAnalyzer().analyse(p, cfg, score_paper(p, cfg))
    assert a.limitations == "Not stated in the abstract."


# ---------------------------------------------------------------- analyzer selection
def test_missing_api_key_falls_back_with_clear_label():
    analyzer, note = make_analyzer(ResearchConfig(), EnvSettings(gemini_api_key=None))
    assert isinstance(analyzer, HeuristicAnalyzer) and "GEMINI_API_KEY not set" in note


def test_llm_disabled_in_settings_falls_back():
    env = EnvSettings(gemini_api_key=SecretStr(FAKE_KEY))
    analyzer, note = make_analyzer(ResearchConfig(use_llm=False), env)
    assert isinstance(analyzer, HeuristicAnalyzer) and "disabled" in note


def test_key_present_selects_gemini_with_configured_model():
    env = EnvSettings(gemini_api_key=SecretStr(FAKE_KEY), gemini_model="my-model")
    analyzer, note = make_analyzer(ResearchConfig(), env)
    assert isinstance(analyzer, GeminiAnalyzer) and analyzer.model == "my-model"
    assert FAKE_KEY not in note and FAKE_KEY not in repr(env)


# ---------------------------------------------------------------- Gemini (mocked client)
def test_gemini_analysis_parses_schema_and_labels_basis():
    client = FakeGeminiClient(lambda prompt, cfg: good_analysis_json(77))
    g = GeminiAnalyzer("unused", "m", client=client)
    p = load_demo_papers()[0]
    a = g.analyse(p, ResearchConfig(), score_paper(p, ResearchConfig()))
    assert a.relevance_score == 77 and a.engine == "gemini:m" and a.basis == "abstract-only"
    assert "untrusted_paper_" in client.prompts[0] and p.title in client.prompts[0]


@pytest.mark.parametrize("responder,match", [
    (lambda p, c: (_ for _ in ()).throw(RuntimeError("503 UNAVAILABLE")), "API call failed"),
    (lambda p, c: "not json at all", "schema validation"),
    (lambda p, c: '{"summary": "missing fields"}', "schema validation"),
    (lambda p, c: good_analysis_json(250), "schema validation"),
    (lambda p, c: "", "empty response"),
])
def test_gemini_failures_raise_analyzer_error(responder, match):
    g = GeminiAnalyzer("unused", "m", client=FakeGeminiClient(responder))
    p = load_demo_papers()[0]
    with pytest.raises(AnalyzerError, match=match):
        g.analyse(p, ResearchConfig(), score_paper(p, ResearchConfig()))


def test_gemini_error_messages_are_redacted(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    g = GeminiAnalyzer("unused", "m", client=FakeGeminiClient(
        lambda p, c: (_ for _ in ()).throw(RuntimeError(f"bad key {FAKE_KEY}"))))
    p = load_demo_papers()[0]
    with pytest.raises(AnalyzerError) as exc:
        g.analyse(p, ResearchConfig(), score_paper(p, ResearchConfig()))
    assert FAKE_KEY not in str(exc.value) and "[REDACTED]" in str(exc.value)
