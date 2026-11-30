"""Deterministic keyword-based relevance scoring (always available, no LLM needed).

Used for (1) initial screening of every candidate and (2) as the complete fallback
ranking when no LLM is configured. The score is explainable: it reports which topic
terms matched where.
"""
from __future__ import annotations

import math
import re

from pydantic import BaseModel

from config.settings import ResearchConfig
from sources.models import Paper

TITLE_WEIGHT = 3.0
ABSTRACT_WEIGHT = 1.5
REPEAT_WEIGHT = 0.5
PARTIAL_WEIGHT = 0.5
SATURATION = 4.0  # raw score at which relevance reaches ~63/100


class Relevance(BaseModel):
    score: int
    matched_terms: list[str]
    excluded_by: str | None = None
    explanation: str


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _tokens(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", (text or "").lower())]


def _contains(haystack: list[str], needle: list[str]) -> int:
    """Number of contiguous occurrences of ``needle`` in ``haystack``."""
    if not needle:
        return 0
    n = len(needle)
    return sum(1 for i in range(len(haystack) - n + 1) if haystack[i:i + n] == needle)


def topic_terms(config: ResearchConfig) -> list[str]:
    """Keywords plus phrases derived from the topic sentence."""
    phrases = re.split(r",|;|\band\b|\.", config.topic, flags=re.I)
    terms = list(config.keywords) + [p.strip() for p in phrases if len(p.strip()) > 3]
    seen, out = set(), []
    for t in terms:
        key = " ".join(_tokens(t))
        if key and key not in seen:
            seen.add(key)
            out.append(t)
    return out


def score_paper(paper: Paper, config: ResearchConfig) -> Relevance:
    title = _tokens(paper.title)
    abstract = _tokens(paper.abstract)
    abstract_set = set(abstract)

    for ex in config.exclusions:
        ex_tokens = _tokens(ex)
        if _contains(title, ex_tokens) or _contains(abstract, ex_tokens):
            return Relevance(score=0, matched_terms=[], excluded_by=ex,
                             explanation=f"Excluded: contains exclusion term '{ex}'.")

    raw = 0.0
    matched: list[str] = []
    where: list[str] = []
    for term in topic_terms(config):
        t = _tokens(term)
        in_title = _contains(title, t)
        in_abs = _contains(abstract, t)
        if in_title or in_abs:
            matched.append(term)
            raw += TITLE_WEIGHT * bool(in_title)
            raw += ABSTRACT_WEIGHT * bool(in_abs) + REPEAT_WEIGHT * min(max(in_abs - 1, 0), 2)
            where.append(f"'{term}' ({'title' if in_title else ''}{'+' if in_title and in_abs else ''}"
                         f"{'abstract' if in_abs else ''})")
        elif len(t) > 1 and all(tok in abstract_set for tok in t):
            raw += PARTIAL_WEIGHT
            where.append(f"'{term}' (scattered words)")

    score = round(100 * (1 - math.exp(-raw / SATURATION)))
    explanation = ("Matched " + ", ".join(where) + f" -> {score}/100.") if where else \
        "No topic terms matched -> 0/100."
    return Relevance(score=score, matched_terms=matched, explanation=explanation)
