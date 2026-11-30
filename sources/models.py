"""Normalised data model shared by every research source."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Paper(BaseModel):
    """A research item after normalisation. All text fields are UNTRUSTED external data."""

    paper_id: str = Field(..., description="Stable ID, e.g. 'arxiv:2401.01234' or 'rss:<hash>'")
    title: str
    abstract: str = ""
    authors: list[str] = Field(default_factory=list)
    published: str | None = Field(None, description="ISO date (YYYY-MM-DD) if known")
    url: str
    categories: list[str] = Field(default_factory=list)
    source: str = Field(..., description="Where it was found: 'arxiv', 'rss:<feed>', 'demo-sample'")
    is_demo: bool = False


class SourceError(Exception):
    """A research source failed (network, HTTP status, malformed payload)."""
