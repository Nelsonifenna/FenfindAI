"""CSV / Markdown / JSON exports for the library and audit traces."""
from __future__ import annotations

import csv
import io
import json

from reports.briefing import md_escape

PAPER_COLUMNS = ["paper_id", "title", "authors", "published", "source", "url", "categories", "topic",
                 "status", "relevance_score", "keyword_score", "summary", "analysis_engine",
                 "safety_flags", "is_demo", "first_seen", "last_seen", "analysed_at"]
TRACE_COLUMNS = ["id", "run_id", "ts", "stage", "action", "tool", "input_summary", "output_summary",
                 "decision", "status", "error"]


def _csv_safe(value: object) -> str:
    """Neutralise spreadsheet formula injection (cells starting with = + - @)."""
    if isinstance(value, list):
        value = "; ".join(map(str, value))
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def papers_to_csv(papers: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(PAPER_COLUMNS)
    for p in papers:
        writer.writerow([_csv_safe(p.get(c)) for c in PAPER_COLUMNS])
    return buf.getvalue()


def papers_to_markdown(papers: list[dict], title: str = "FenfindAI research library") -> str:
    lines = [f"# {title}", "", f"{len(papers)} paper(s). Analyses are based on abstracts only.", ""]
    for p in papers:
        score = p.get("relevance_score") if p.get("relevance_score") is not None else p.get("keyword_score")
        demo = " (DEMO SAMPLE)" if p.get("is_demo") else ""
        lines.append(f"## {md_escape(p['title'])}{demo}")
        lines.append(f"- **ID:** {md_escape(p['paper_id'])}  |  **Score:** {score}  |  **Status:** {p.get('status')}")
        lines.append(f"- **Authors:** {md_escape(', '.join(p.get('authors') or []))}")
        lines.append(f"- **Published:** {p.get('published') or 'n/a'}  |  **Source:** {md_escape(p.get('source'))}")
        if p.get("url"):
            lines.append(f"- **URL:** <{p['url']}>")
        if p.get("summary"):
            lines.append(f"- **Summary ({md_escape(p.get('analysis_engine'))}):** {md_escape(p['summary'])}")
        lines.append("")
    return "\n".join(lines)


def traces_to_csv(traces: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(TRACE_COLUMNS)
    for t in traces:
        writer.writerow([_csv_safe(t.get(c)) for c in TRACE_COLUMNS])
    return buf.getvalue()


def traces_to_json(traces: list[dict]) -> str:
    return json.dumps(traces, indent=2, ensure_ascii=False)
