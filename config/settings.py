"""Configuration for FenfindAI.

Two kinds of configuration exist:

* ``ResearchConfig`` - user-editable research settings (topic, keywords, limits).
  Validated with Pydantic and persisted in SQLite so the dashboard and CLI share it.
* ``EnvSettings`` - deployment settings read from environment variables / ``.env``
  (API key, model name, file locations). The API key is held as a ``SecretStr`` so it
  is never printed by accident.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_TOPIC = (
    "Autonomous AI agents, agentic systems, AI agent safety, and agent infrastructure."
)
DEFAULT_KEYWORDS = [
    "AI agents",
    "agentic",
    "autonomous agents",
    "LLM agents",
    "agent safety",
    "multi-agent",
    "tool use",
    "agent infrastructure",
    "prompt injection",
]
DEFAULT_RSS_FEEDS = [
    "https://rss.arxiv.org/rss/cs.AI",
    "https://rss.arxiv.org/rss/cs.MA",
]
DEFAULT_ARXIV_CATEGORIES = ["cs.AI", "cs.CL", "cs.LG", "cs.MA", "cs.CR"]
# "-latest" aliases are maintained by Google and track the current Flash model,
# so the default never silently points at a retired model. Override with GEMINI_MODEL.
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"

SUPPORTED_SOURCES = ("arxiv", "rss")


def _clean_list(values: list[str], max_items: int, max_len: int = 120) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        v = " ".join(str(v).split())[:max_len]
        if v and v.lower() not in seen:
            seen.add(v.lower())
            out.append(v)
    return out[:max_items]


class ResearchConfig(BaseModel):
    """User-editable research settings and execution limits."""

    mode: Literal["demo", "live"] = "demo"
    topic: str = Field(DEFAULT_TOPIC, min_length=3, max_length=500)
    keywords: list[str] = Field(default_factory=lambda: list(DEFAULT_KEYWORDS))
    exclusions: list[str] = Field(default_factory=list)

    # Sources (live mode)
    sources: list[str] = Field(default_factory=lambda: ["arxiv", "rss"])
    rss_feeds: list[str] = Field(default_factory=lambda: list(DEFAULT_RSS_FEEDS))
    arxiv_categories: list[str] = Field(default_factory=lambda: list(DEFAULT_ARXIV_CATEGORIES))

    # Research limits
    max_papers_retrieve: int = Field(25, ge=1, le=200, description="Max candidate papers kept per run")
    max_papers_analyse: int = Field(10, ge=0, le=50)
    min_relevance: int = Field(40, ge=0, le=100)

    # Safety / execution limits
    max_cycles: int = Field(2, ge=1, le=5, description="Max collection cycles per run")
    max_source_requests: int = Field(8, ge=1, le=50, description="Max HTTP requests to sources")
    max_llm_calls: int = Field(12, ge=0, le=100)
    run_timeout_seconds: int = Field(300, ge=10, le=3600)

    use_llm: bool = True
    demo_step_delay: float = Field(
        0.6, ge=0, le=5, description="Pacing delay in demo mode so the live feed is watchable"
    )

    @field_validator("topic")
    @classmethod
    def _strip_topic(cls, v: str) -> str:
        return " ".join(v.split())

    @field_validator("keywords")
    @classmethod
    def _clean_keywords(cls, v: list[str]) -> list[str]:
        return _clean_list(v, max_items=20)

    @field_validator("exclusions")
    @classmethod
    def _clean_exclusions(cls, v: list[str]) -> list[str]:
        return _clean_list(v, max_items=20)

    @field_validator("sources")
    @classmethod
    def _valid_sources(cls, v: list[str]) -> list[str]:
        return [s for s in _clean_list(v, 5) if s in SUPPORTED_SOURCES]

    @field_validator("rss_feeds")
    @classmethod
    def _valid_feeds(cls, v: list[str]) -> list[str]:
        # Only plain http(s) URLs; anything else (file://, javascript:) is dropped.
        return [u for u in _clean_list(v, 10, 500) if u.lower().startswith(("https://", "http://"))]

    @field_validator("arxiv_categories")
    @classmethod
    def _valid_categories(cls, v: list[str]) -> list[str]:
        import re

        return [c for c in _clean_list(v, 15, 20) if re.fullmatch(r"[a-z\-]+(\.[A-Za-z\-]+)?", c)]


class EnvSettings(BaseModel):
    """Deployment settings from the environment. Never log ``gemini_api_key``."""

    gemini_api_key: SecretStr | None = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_timeout_seconds: int = 60
    db_path: Path = PROJECT_ROOT / "data" / "fenfindai.db"
    log_dir: Path = PROJECT_ROOT / "logs"

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.get_secret_value().strip())


def get_env_settings() -> EnvSettings:
    """Read environment settings fresh (so tests can monkeypatch the environment)."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    # SCOUTAI_* are the pre-rename names, still honoured so older setups keep their data location.
    db_path = os.environ.get("FENFINDAI_DB_PATH") or os.environ.get("SCOUTAI_DB_PATH")
    log_dir = os.environ.get("FENFINDAI_LOG_DIR") or os.environ.get("SCOUTAI_LOG_DIR")
    timeout = os.environ.get("GEMINI_TIMEOUT_SECONDS", "60")
    return EnvSettings(
        gemini_api_key=SecretStr(key) if key else None,
        gemini_model=(os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip(),
        gemini_timeout_seconds=int(timeout) if timeout.isdigit() else 60,
        db_path=Path(db_path) if db_path else PROJECT_ROOT / "data" / "fenfindai.db",
        log_dir=Path(log_dir) if log_dir else PROJECT_ROOT / "logs",
    )
