"""Shared fixtures. The whole suite runs offline with no API keys."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.runner import create_agent  # noqa: E402
from config.settings import EnvSettings, ResearchConfig  # noqa: E402
from database.db import Database  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
FAKE_KEY = "AIzaFAKEKEYfortests_0123456789abcdefghij"


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch, tmp_path):
    """No real keys, and logs/DB go to a temp dir."""
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FENFINDAI_DB_PATH", str(tmp_path / "env.db"))
    monkeypatch.setenv("FENFINDAI_LOG_DIR", str(tmp_path / "logs"))


@pytest.fixture
def db(tmp_path) -> Database:
    return Database(tmp_path / "test.db")


@pytest.fixture
def demo_config() -> ResearchConfig:
    return ResearchConfig(mode="demo", demo_step_delay=0.0)


@pytest.fixture
def no_key_env(tmp_path) -> EnvSettings:
    return EnvSettings(gemini_api_key=None, db_path=tmp_path / "x.db", log_dir=tmp_path / "logs")


def make_agent(config, db, **kwargs):
    run_id = db.create_run(config.mode, config.topic, config.model_dump())
    kwargs.setdefault("env", EnvSettings())
    return create_agent(config, db, run_id, sleep=lambda s: None, **kwargs)


def load_fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


class FakeGeminiClient:
    """Stand-in for google.genai.Client. ``responder(prompt, config)`` returns text or raises."""

    def __init__(self, responder):
        self.prompts: list[str] = []
        self.system_instructions: list[str] = []
        outer = self

        class _Models:
            def generate_content(self, *, model, contents, config):
                outer.prompts.append(contents)
                outer.system_instructions.append(config.system_instruction)
                return SimpleNamespace(text=responder(contents, config))

        self.models = _Models()


def good_analysis_json(score: int = 82, summary: str = "A grounded summary.") -> str:
    return json.dumps({
        "summary": summary, "research_problem": "P", "approach": "A", "key_contribution": "C",
        "limitations": "Not stated in the abstract.", "relevance_rationale": "R",
        "relevance_score": score, "follow_up_question": "Q?",
    })


def good_synthesis_json() -> str:
    return json.dumps({"major_themes": ["T1"], "interesting_developments": ["D1"],
                       "research_gaps": ["G1"], "next_directions": ["N1"]})
