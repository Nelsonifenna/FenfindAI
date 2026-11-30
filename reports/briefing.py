"""Research briefing generation (Markdown + structured data)."""
from __future__ import annotations

import re

from agent.analyzer import BriefingSynthesis, PaperAnalysis
from agent.relevance import Relevance
from sources.models import Paper

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-!|<>~])")


def md_escape(text: str | None) -> str:
    """Escape Markdown/HTML so untrusted text cannot inject links, images or markup."""
    return _MD_SPECIAL.sub(r"\\\1", " ".join((text or "").split()))


def build_briefing(*, run_id: str, mode: str, topic: str, started_at: str, stats: dict,
                   items: list[tuple[Paper, PaperAnalysis, Relevance, list[str]]],
                   synthesis: BriefingSynthesis, synthesis_engine: str, analysis_engine: str,
                   end_reason: str) -> tuple[str, dict]:
    """Return (markdown, data). ``items`` are analysed relevant papers, best first."""
    lines: list[str] = []
    lines.append(f"# Research briefing: {md_escape(topic)}")
    lines.append("")
    if mode == "demo":
        lines.append("> **DEMO MODE: sample data.** The papers below are fictional samples bundled "
                     "with FenfindAI to demonstrate the workflow. They are not live research results.")
        lines.append("")
    lines.append(f"- **Run:** `{run_id}`  |  **Started (UTC):** {started_at}")
    lines.append(f"- **Mode:** {mode}  |  **Analysis engine:** {md_escape(analysis_engine)}  |  "
                 f"**Synthesis:** {md_escape(synthesis_engine)}")
    lines.append(f"- **Sources checked:** {md_escape(', '.join(stats.get('sources_checked', [])) or 'none')}")
    if stats.get("sources_failed"):
        lines.append(f"- **Sources unavailable:** {md_escape(', '.join(stats['sources_failed']))}")
    lines.append(f"- **Completion:** {md_escape(end_reason)}")
    lines.append("")
    lines.append("| Papers found | New | Duplicates | Relevant | Analysed | Flagged untrusted |")
    lines.append("|---|---|---|---|---|---|")
    lines.append(f"| {stats.get('papers_found', 0)} | {stats.get('new_papers', 0)} | "
                 f"{stats.get('duplicates_in_run', 0) + stats.get('duplicates_in_library', 0)} | "
                 f"{stats.get('relevant', 0)} | {stats.get('analysed', 0)} | {stats.get('flagged_untrusted', 0)} |")
    lines.append("")
    lines.append("_All analysis is based on abstracts only, not full papers._")
    lines.append("")

    lines.append("## Top discoveries")
    if not items:
        lines.append("No new relevant papers were analysed in this run.")
    for i, (paper, a, rel, flags) in enumerate(items[:8], 1):
        flag = " ⚠ untrusted-content flag" if flags else ""
        lines.append(f"### {i}. {md_escape(paper.title)}{flag}")
        link = f"  |  [{md_escape(paper.paper_id)}]({paper.url})" if paper.url else ""
        lines.append(f"**Relevance:** {a.relevance_score}/100  |  **Published:** {paper.published or 'n/a'}{link}")
        lines.append("")
        lines.append(f"{md_escape(a.summary)}")
        lines.append("")
        lines.append(f"- **Contribution:** {md_escape(a.key_contribution)}")
        lines.append(f"- **Why relevant:** {md_escape(a.relevance_rationale)}")
        if flags:
            lines.append(f"- **Safety note:** abstract contained embedded instructions "
                         f"({md_escape(', '.join(flags))}); they were treated as data and not followed.")
        lines.append("")

    for title, values in (("Major themes", synthesis.major_themes),
                          ("Interesting developments", synthesis.interesting_developments),
                          ("Research gaps and open questions", synthesis.research_gaps),
                          ("Suggested next research directions", synthesis.next_directions)):
        lines.append(f"## {title}")
        lines.extend(f"- {md_escape(v)}" for v in values) if values else lines.append("- None identified.")
        lines.append("")

    data = {
        "run_id": run_id, "mode": mode, "topic": topic, "started_at": started_at, "stats": stats,
        "analysis_engine": analysis_engine, "synthesis_engine": synthesis_engine, "end_reason": end_reason,
        "top_discoveries": [{"paper_id": p.paper_id, "title": p.title, "url": p.url,
                             "score": a.relevance_score, "flags": f} for p, a, _, f in items[:8]],
        "synthesis": synthesis.model_dump(),
    }
    return "\n".join(lines), data
