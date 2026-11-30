"""FenfindAI dashboard pages (entry point: app.py).

The UI never runs research logic itself: it reads/writes the shared SQLite database.
Runs execute in a background thread (agent/runner.py); STOP sets a persistent flag that
the agent checks at every safe checkpoint.

All paper text is untrusted. It is rendered either through ``md_escape`` (Markdown) or
``html.escape`` (HTML badges), so it cannot inject links, images, or markup.
"""
from __future__ import annotations

import html
import re
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from agent.runner import RunAlreadyActive, load_config, save_config, start_background_run
from config.settings import DEFAULT_TOPIC, ResearchConfig, get_env_settings
from database.db import Database
from reports.briefing import md_escape
from reports.export import papers_to_csv, papers_to_markdown, traces_to_csv, traces_to_json
from safety.guardrails import ALLOWED_TOOLS, FORBIDDEN_CAPABILITIES

# =========================================================================== styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Fraunces:opsz,wght@9..144,600&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea { font-family: 'IBM Plex Sans', system-ui, sans-serif; }
h1, h2, h3, .sc-display { font-family: 'Fraunces', Georgia, serif !important; letter-spacing: -0.01em; }
code, .sc-mono { font-family: 'IBM Plex Mono', ui-monospace, monospace !important; }
.block-container { padding-top: 2rem; max-width: 1280px; }
section[data-testid="stSidebar"] { background: #17191E; }
section[data-testid="stSidebar"] *:not(.sc-pill):not(.sc-mode) { color: #E9E6DE; }
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] span { color: #E9E6DE !important; }
section[data-testid="stSidebar"] a[aria-current="page"] { background: rgba(194,65,12,.25) !important; }
.sc-brand { font-family: 'Fraunces', Georgia, serif; font-size: 1.7rem; font-weight: 600; color: #F6F4EF; line-height: 1; }
.sc-brand span { color: #F97316; }
.sc-tag { font-size: .78rem; letter-spacing: .08em; text-transform: uppercase; opacity: .6; margin-top: .3rem; }
.sc-hero { border-bottom: 1px solid #D9D3C7; padding-bottom: .9rem; margin-bottom: 1.2rem; }
.sc-hero h1 { margin: 0; font-size: 2.3rem; }
.sc-hero p { margin: .2rem 0 0; color: #5B5F68; }
.sc-pill { display: inline-flex; align-items: center; gap: .4rem; padding: .18rem .65rem; border-radius: 999px;
           font-size: .75rem; font-weight: 600; letter-spacing: .04em; text-transform: uppercase; border: 1px solid transparent; }
.sc-pill::before { content: ""; width: .5rem; height: .5rem; border-radius: 50%; background: currentColor; }
.st-running { color: #0B6E69; background: #DCF1EE; border-color: #A8DAD3; }
.st-running::before { animation: sc-pulse 1.2s ease-in-out infinite; }
@keyframes sc-pulse { 50% { opacity: .25; } }
.st-completed { color: #1F5130; background: #E1F0E3; border-color: #B9DBBF; }
.st-partial, .st-stopping { color: #8A4B00; background: #FBEBD3; border-color: #EECB95; }
.st-stopped { color: #9A1B1B; background: #F8E0DD; border-color: #EBB8B1; }
.st-failed, .st-interrupted { color: #9A1B1B; background: #F8E0DD; border-color: #EBB8B1; }
.st-idle { color: #50545C; background: #E7E3DA; border-color: #D4CEC2; }
.sc-mode { display: inline-block; padding: .15rem .55rem; border-radius: 4px; font-size: .72rem; font-weight: 600;
           letter-spacing: .06em; text-transform: uppercase; }
.sc-mode-demo { background: #FDE68A; color: #6B4E00; }
.sc-mode-live { background: #17191E; color: #F6F4EF; }
.sc-card { background: #FFFFFF; border: 1px solid #DDD7CB; border-radius: 10px; padding: 1rem 1.1rem; }
.sc-label { font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; color: #6B6F78; }
.sc-now { font-family: 'IBM Plex Mono', monospace; font-size: .95rem; margin-top: .25rem; }
.sc-bar { height: 6px; background: #ECE8DF; border-radius: 3px; overflow: hidden; margin: .25rem 0 .55rem; }
.sc-bar > div { height: 100%; background: #C2410C; }
.sc-score { font-family: 'IBM Plex Mono', monospace; font-weight: 600; padding: .1rem .45rem; border-radius: 4px; font-size: .8rem; }
.sc-hi { background: #E1F0E3; color: #1F5130; } .sc-mid { background: #FBEBD3; color: #8A4B00; } .sc-lo { background: #ECE8DF; color: #50545C; }
.sc-flag { background: #F8E0DD; color: #9A1B1B; padding: .1rem .45rem; border-radius: 4px; font-size: .75rem; font-weight: 600; }
.sc-meta { color: #6B6F78; font-size: .83rem; }
.sc-feed { font-family: 'IBM Plex Mono', monospace; font-size: .8rem; line-height: 1.55; }
.sc-feed .row { padding: .3rem 0; border-bottom: 1px dashed #E2DDD2; }
.sc-feed .t { color: #8B8F98; } .sc-feed .stage { color: #C2410C; font-weight: 500; }
.sc-feed .err { color: #9A1B1B; } .sc-feed .blk { color: #9A1B1B; font-weight: 600; } .sc-feed .warn { color: #8A4B00; }
.sc-empty { border: 1.5px dashed #CFC8BA; border-radius: 12px; padding: 2.2rem; text-align: center; color: #5B5F68; }
.sc-empty h3 { margin-top: 0; }
div[data-testid="stMetricValue"] { font-family: 'Fraunces', Georgia, serif; }
</style>
"""  # noqa: E501


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# =========================================================================== data access
@st.cache_resource
def _open_db(path: str) -> Database:
    database = Database(path)
    database.mark_stale_runs()
    return database


class _DB:
    """Resolves the database from the current environment on every access."""

    def __getattr__(self, name: str):
        return getattr(_open_db(str(get_env_settings().db_path)), name)


db = _DB()
_MD_SYNTAX = re.compile(r"([\\`*_{}\[\]()#+!|~])")


def esc(value: object) -> str:
    """Escape for st.markdown(..., unsafe_allow_html=True): Markdown is still parsed inside
    HTML there, so neutralise Markdown syntax (images/links) as well as HTML."""
    return html.escape(_MD_SYNTAX.sub(r"\\\1", str(value)))
TERMINAL = ("completed", "partial", "stopped", "failed", "interrupted")


def parse_ts(ts: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(ts) if ts else None
    except ValueError:
        return None


def hhmmss(ts: str | None) -> str:
    d = parse_ts(ts)
    return d.astimezone().strftime("%H:%M:%S") if d else "--:--:--"


def when(ts: str | None) -> str:
    d = parse_ts(ts)
    return d.astimezone().strftime("%d %b %Y, %H:%M") if d else "n/a"


def elapsed(run: dict) -> str:
    start = parse_ts(run.get("started_at"))
    end = parse_ts(run.get("ended_at")) or datetime.now(timezone.utc)
    if not start:
        return "n/a"
    s = int((end - start).total_seconds())
    return f"{s // 60}m {s % 60:02d}s"


def status_pill(run: dict | None) -> str:
    if not run:
        return '<span class="sc-pill st-idle">idle</span>'
    status = run["status"]
    if status == "running" and run.get("stop_requested"):
        return '<span class="sc-pill st-stopping">stopping…</span>'
    return f'<span class="sc-pill st-{esc(status)}">{esc(status)}</span>'


def mode_chip(mode: str) -> str:
    label = "Demo · sample data" if mode == "demo" else "Live · arXiv + RSS"
    return f'<span class="sc-mode sc-mode-{esc(mode)}">{label}</span>'


def score_chip(score: int | None) -> str:
    if score is None:
        return '<span class="sc-score sc-lo">–</span>'
    cls = "sc-hi" if score >= 70 else "sc-mid" if score >= 40 else "sc-lo"
    return f'<span class="sc-score {cls}">{int(score)}</span>'


def bar(label: str, used_of: str) -> str:
    try:
        used, total = (int(x) for x in used_of.split("/"))
    except (ValueError, AttributeError):
        return ""
    pct = 0 if total == 0 else min(100, round(100 * used / total))
    return (f'<div class="sc-label">{esc(label)} <span class="sc-mono">{used}/{total}</span></div>'
            f'<div class="sc-bar"><div style="width:{pct}%"></div></div>')


def empty_state(title: str, body: str) -> None:
    st.markdown(f'<div class="sc-empty"><h3>{esc(title)}</h3><p>{esc(body)}</p></div>', unsafe_allow_html=True)


def feed_html(traces: list[dict]) -> str:
    rows = []
    for t in traces:
        cls = {"error": "err", "blocked": "blk", "warning": "warn"}.get(t["status"], "")
        detail = t["error"] if t["status"] == "error" and t["error"] else (t["decision"] or t["output_summary"] or "")
        tool = f' <b>[{esc(t["tool"])}]</b>' if t["tool"] else ""
        rows.append(f'<div class="row"><span class="t">{hhmmss(t["ts"])}</span> '
                    f'<span class="stage">{esc(t["stage"])}</span> {esc(t["action"])}{tool} '
                    f'<span class="{cls}">{esc(detail[:260])}</span></div>')
    return '<div class="sc-feed">' + "".join(rows) + "</div>"


# =========================================================================== sidebar
def sidebar() -> None:
    with st.sidebar:
        st.markdown('<div class="sc-brand">Fenfind<span>AI</span></div>'
                    '<div class="sc-tag">Autonomous research agent</div>', unsafe_allow_html=True)
        st.write("")
        sidebar_status()
        cfg = load_config(db)
        st.markdown(mode_chip(cfg.mode), unsafe_allow_html=True)
        env = get_env_settings()
        st.caption(f"Gemini: {'configured' if env.gemini_configured else 'not configured (fallback mode)'}")


def sidebar_status() -> None:
    active = db.get_active_run()

    @st.fragment(run_every=2 if active else None)
    def _panel() -> None:
        run = db.get_active_run()
        st.markdown(status_pill(run) if run else status_pill(None), unsafe_allow_html=True)
        if run:
            st.caption(esc(run.get("current_action") or ""))
            if st.button("■ STOP AGENT", key="stop_sidebar", type="primary", use_container_width=True,
                         disabled=run.get("stop_requested")):
                db.request_stop(run["run_id"])
                st.toast("Stop requested: the agent halts at its next safe checkpoint.")
        elif st.session_state.get("_was_running"):
            st.session_state["_was_running"] = False
            st.rerun()  # refresh the whole page once a run ends
        if run:
            st.session_state["_was_running"] = True

    _panel()


# =========================================================================== pages
def page_overview() -> None:
    cfg = load_config(db)
    st.markdown(f'<div class="sc-hero"><h1>Research overview</h1>'
                f'<p>{mode_chip(cfg.mode)} &nbsp; Topic: <b>{esc(cfg.topic)}</b></p></div>', unsafe_allow_html=True)
    if cfg.mode == "demo":
        st.info("**Demo mode.** Runs use fictional sample papers bundled with FenfindAI (no network or API key). "
                "Switch to live arXiv + RSS research in **Settings**.", icon="🧪")

    active = db.get_active_run()
    c1, c2, c3 = st.columns([1.2, 1, 3])
    with c1:
        if st.button("▶ Start research", type="primary", use_container_width=True, disabled=bool(active)):
            try:
                run_id = start_background_run(cfg, db)
                st.session_state["_was_running"] = True
                st.session_state["activity_run"] = run_id
                st.toast(f"Started {run_id}")
                st.rerun()
            except RunAlreadyActive:
                st.warning("A run is already in progress.")
    with c2:
        if st.button("■ Stop agent", use_container_width=True, disabled=not active or active.get("stop_requested")):
            db.request_stop(active["run_id"])
            st.toast("Stop requested: the agent halts at its next safe checkpoint.")
            st.rerun()
    with c3:
        st.caption(f"Limits: {cfg.max_cycles} cycle(s) · {cfg.max_source_requests} source requests · "
                   f"{cfg.max_llm_calls} LLM calls · {cfg.max_papers_analyse} analyses · "
                   f"{cfg.run_timeout_seconds}s timeout")

    @st.fragment(run_every=2 if active else None)
    def live() -> None:
        runs = db.list_runs(1)
        if not runs:
            empty_state("No research runs yet",
                        "Press ▶ Start research. Demo mode works out of the box, with no API key or internet needed.")
            return
        run = runs[0]
        stats, budget = run.get("stats") or {}, (run.get("stats") or {}).get("budget", {})
        left, right = st.columns([1.35, 1])
        with left:
            st.markdown(
                f'<div class="sc-card"><div class="sc-label">Latest run</div>'
                f'<div style="display:flex;gap:.6rem;align-items:center;margin:.3rem 0">{status_pill(run)}'
                f'<span class="sc-mono" style="font-size:.8rem">{esc(run["run_id"])}</span>'
                f'{mode_chip(run["mode"])}</div>'
                f'<div class="sc-label" style="margin-top:.6rem">Doing now</div>'
                f'<div class="sc-now">{esc(run.get("current_action") or "")}</div>'
                f'<div class="sc-meta" style="margin-top:.6rem">Started {when(run["started_at"])} · '
                f'elapsed {elapsed(run)} · engine {esc(run.get("analysis_engine") or "n/a")}</div>'
                + (f'<div class="sc-meta"><b>Outcome:</b> {esc(run.get("end_reason") or "")}</div>'
                   if run["status"] in TERMINAL else "") + "</div>", unsafe_allow_html=True)
        with right:
            st.markdown('<div class="sc-card"><div class="sc-label" style="margin-bottom:.4rem">Execution budget</div>'
                        + bar("Source requests", budget.get("source_requests", "0/0"))
                        + bar("LLM calls", budget.get("llm_calls", "0/0"))
                        + bar("Papers analysed", budget.get("papers_analysed", "0/0"))
                        + f'<div class="sc-meta">Timeout {esc(str(budget.get("timeout_s", "")))}s</div></div>',
                        unsafe_allow_html=True)
        st.write("")
        counts = db.count_papers()
        m = st.columns(5)
        m[0].metric("Papers discovered", stats.get("papers_found", 0), help="Raw results from all sources this run")
        m[1].metric("New to library", stats.get("new_papers", 0))
        m[2].metric("Relevant", stats.get("relevant", 0), help="Above the minimum relevance threshold")
        m[3].metric("Analysed", stats.get("analysed", 0),
                    help=f"LLM: {stats.get('llm_analysed', 0)} · fallback: {stats.get('fallback_analysed', 0)}")
        m[4].metric("Library total", counts["total"])
        if stats.get("flagged_untrusted"):
            st.warning(f"🛡️ {stats['flagged_untrusted']} paper(s) contained embedded instructions "
                       f"(prompt injection). They were treated as data; {stats.get('blocked_actions', 0)} requested "
                       f"capabilities were blocked. See **Agent activity** for details.")
        st.markdown("#### Recent activity")
        traces = db.get_traces(run["run_id"])
        st.markdown(feed_html(traces[-10:][::-1]), unsafe_allow_html=True)
        if run["status"] in TERMINAL and run["status"] != "running":
            st.session_state["_was_running"] = False

    live()

    briefs = db.list_briefings(1)
    if briefs:
        st.markdown("#### Latest briefing")
        with st.container(border=True):
            md = briefs[0]["markdown"]
            st.markdown(md[:1800] + ("\n\n…" if len(md) > 1800 else ""))
            if "briefings" in PAGES:
                st.page_link(PAGES["briefings"], label="Open full briefing →")


def page_library() -> None:
    st.markdown('<div class="sc-hero"><h1>Research library</h1>'
                '<p>Every paper FenfindAI has screened, with its relevance score and abstract-based analysis.</p></div>',
                unsafe_allow_html=True)
    f1, f2, f3 = st.columns([2.2, 1.6, 1])
    query = f1.text_input("Search", placeholder="title, abstract, summary, author…")
    topics = db.list_topics()
    topic = f2.selectbox("Topic", ["All topics"] + topics)
    mode = f3.selectbox("Data", ["All", "Live only", "Demo only"])
    g1, g2, g3 = st.columns([1.4, 1.6, 1])
    status = g1.selectbox("Show", ["Analysed & relevant", "All analysed", "Everything screened"])
    min_score = g2.slider("Minimum score", 0, 100, 0, step=5)
    sort = g3.selectbox("Sort by", ["relevance", "newest", "recently_seen", "title"])
    statuses = {"Analysed & relevant": ["analysed"], "All analysed": ["analysed", "analysed_low"],
                "Everything screened": None}[status]
    papers = db.search_papers(query.strip(), topic=None if topic == "All topics" else topic,
                              mode={"Live only": "live", "Demo only": "demo"}.get(mode), min_score=min_score,
                              statuses=statuses, sort=sort)
    top = st.columns([3, 1, 1])
    top[0].caption(f"{len(papers)} paper(s)")
    top[1].download_button("Export CSV", papers_to_csv(papers), "fenfindai_library.csv", "text/csv",
                           use_container_width=True, disabled=not papers)
    top[2].download_button("Export Markdown", papers_to_markdown(papers), "fenfindai_library.md", "text/markdown",
                           use_container_width=True, disabled=not papers)
    if not papers:
        empty_state("Nothing here yet", "Run a research cycle from the Overview page, or widen the filters.")
        return
    for p in papers[:60]:
        score = p["relevance_score"] if p["relevance_score"] is not None else p["keyword_score"]
        badges = score_chip(score)
        if p["is_demo"]:
            badges += ' <span class="sc-mode sc-mode-demo">demo sample</span>'
        if p["safety_flags"]:
            badges += ' <span class="sc-flag">⚠ embedded instructions</span>'
        with st.container(border=True):
            st.markdown(f'{badges} &nbsp;<b style="font-size:1.05rem">{esc(p["title"])}</b>', unsafe_allow_html=True)
            authors = ", ".join(p["authors"][:6]) + (" et al." if len(p["authors"]) > 6 else "")
            st.markdown(f'<div class="sc-meta">{esc(authors)} · {esc(p.get("published") or "n/a")} · '
                        f'{esc(p.get("source") or "")} · <span class="sc-mono">{esc(p["paper_id"])}</span> · '
                        f'status: {esc(p.get("status") or "")}</div>', unsafe_allow_html=True)
            a = p.get("analysis")
            if a:
                st.markdown(md_escape(a.get("summary")))
                with st.expander(f"Full analysis · {a.get('engine')} · based on {a.get('basis')}"):
                    for label, key in (("Research problem", "research_problem"), ("Approach", "approach"),
                                       ("Key contribution", "key_contribution"), ("Limitations", "limitations"),
                                       ("Why relevant", "relevance_rationale"),
                                       ("Follow-up question", "follow_up_question")):
                        st.markdown(f"**{label}:** {md_escape(a.get(key))}")
                    if p["safety_flags"]:
                        st.error("Abstract contained embedded instructions (" + ", ".join(p["safety_flags"]) +
                                 "). FenfindAI treated them as data and did not follow them.")
            else:
                st.caption(md_escape((p.get("abstract") or "")[:300]) + "…")
            if p.get("url"):
                st.link_button("Open original ↗", p["url"])
    if len(papers) > 60:
        st.caption(f"Showing the first 60 of {len(papers)}. Narrow the filters or export to see everything.")


def page_briefings() -> None:
    st.markdown('<div class="sc-hero"><h1>Research briefings</h1>'
                '<p>Generated automatically at the end of every completed or limit-reached run.</p></div>',
                unsafe_allow_html=True)
    briefs = db.list_briefings()
    if not briefs:
        empty_state("No briefings yet", "A briefing is written automatically when a research run finishes.")
        return
    labels = {b["id"]: f"{when(b['created_at'])} · {b['mode'].upper()} · {b['topic'][:60]}" for b in briefs}
    bid = st.selectbox("Briefing", list(labels), format_func=labels.get)
    b = next(x for x in briefs if x["id"] == bid)
    c = st.columns([1, 1, 4])
    c[0].download_button("Download .md", b["markdown"], f"fenfindai_briefing_{b['run_id']}.md", "text/markdown",
                         use_container_width=True)
    c[1].download_button("Download .json", pd.Series(b["data"]).to_json(), f"fenfindai_briefing_{b['run_id']}.json",
                         "application/json", use_container_width=True)
    with st.container(border=True):
        st.markdown(b["markdown"])


def page_activity() -> None:
    st.markdown('<div class="sc-hero"><h1>Agent activity</h1>'
                '<p>The audit trail: every decision, tool call, result and error, recorded as it happens.</p></div>',
                unsafe_allow_html=True)
    runs = db.list_runs(100)
    if not runs:
        empty_state("No activity yet", "Start a research run to see the agent's live trace here.")
        return
    ids = [r["run_id"] for r in runs]
    default = st.session_state.get("activity_run")
    idx = ids.index(default) if default in ids else 0
    labels = {r["run_id"]: f"{r['run_id']} · {r['status']} · {r['mode']}" for r in runs}
    run_id = st.selectbox("Run", ids, index=idx, format_func=labels.get)
    st.session_state["activity_run"] = run_id
    f1, f2 = st.columns([3, 1])
    stages = f1.multiselect("Stages", ["start", "plan", "collect", "evaluate", "safety", "analyse", "store",
                                       "report", "stop", "error", "finish"])
    issues_only = f2.toggle("Only issues", help="errors, blocked actions and warnings")
    running = (db.get_run(run_id) or {}).get("status") == "running"

    @st.fragment(run_every=2 if running else None)
    def trace_view() -> None:
        run = db.get_run(run_id)
        stats = run.get("stats") or {}
        st.markdown(f'{status_pill(run)} &nbsp;<span class="sc-meta">{esc(run.get("current_action") or "")} · '
                    f'elapsed {elapsed(run)} · engine {esc(run.get("analysis_engine") or "n/a")}</span>',
                    unsafe_allow_html=True)
        if run.get("end_reason"):
            st.caption(f"Outcome: {run['end_reason']}")
        if run.get("error"):
            st.error(md_escape(run["error"]))
        traces = db.get_traces(run_id)
        shown = [t for t in traces if (not stages or t["stage"] in stages)
                 and (not issues_only or t["status"] in ("error", "blocked", "warning"))]
        k = st.columns(4)
        k[0].metric("Trace events", len(traces))
        k[1].metric("Tool calls", sum(1 for t in traces if t["action"] == "tool_call"))
        k[2].metric("Errors", sum(1 for t in traces if t["status"] == "error"))
        k[3].metric("Blocked", sum(1 for t in traces if t["status"] == "blocked"))
        df = pd.DataFrame([{
            "time": hhmmss(t["ts"]), "stage": t["stage"], "action": t["action"], "tool": t["tool"] or "",
            "status": t["status"], "why / decision": t["decision"] or "", "result": t["output_summary"] or "",
            "input": t["input_summary"] or "", "error": t["error"] or "",
        } for t in shown])
        if df.empty:
            st.caption("No events match the filters.")
        else:
            st.dataframe(df.iloc[::-1], use_container_width=True, hide_index=True, height=460,
                         column_config={"why / decision": st.column_config.TextColumn(width="large"),
                                        "result": st.column_config.TextColumn(width="medium")})
        e1, e2, _ = st.columns([1, 1, 4])
        e1.download_button("Export CSV", traces_to_csv(traces), f"{run_id}_trace.csv", "text/csv",
                           use_container_width=True)
        e2.download_button("Export JSON", traces_to_json(traces), f"{run_id}_trace.json", "application/json",
                           use_container_width=True)
        with st.expander("Run statistics"):
            st.json(stats)
        if run["status"] != "running" and running:
            st.rerun()

    trace_view()

    st.markdown("#### Run history")
    st.dataframe(pd.DataFrame([{
        "run": r["run_id"], "mode": r["mode"], "status": r["status"], "started": when(r["started_at"]),
        "elapsed": elapsed(r), "found": (r["stats"] or {}).get("papers_found", 0),
        "new": (r["stats"] or {}).get("new_papers", 0), "analysed": (r["stats"] or {}).get("analysed", 0),
        "outcome": r.get("end_reason") or "",
    } for r in runs]), use_container_width=True, hide_index=True)


def _lines(text: str) -> list[str]:
    return [x.strip() for x in text.replace(",", "\n").splitlines() if x.strip()]


def page_settings() -> None:
    st.markdown('<div class="sc-hero"><h1>Settings</h1>'
                '<p>Research configuration and safety limits. Changes apply to the next run.</p></div>',
                unsafe_allow_html=True)
    cfg = load_config(db)
    env = get_env_settings()
    with st.form("settings"):
        st.markdown("##### Mode")
        mode = st.radio("Mode", ["demo", "live"], index=0 if cfg.mode == "demo" else 1, horizontal=True,
                        format_func=lambda m: "Demo: fictional sample papers, offline" if m == "demo"
                        else "Live: real arXiv API + RSS feeds", label_visibility="collapsed")
        st.markdown("##### Research topic")
        topic = st.text_area("Topic", cfg.topic, height=70)
        k1, k2 = st.columns(2)
        keywords = k1.text_area("Keywords (one per line or comma-separated)", "\n".join(cfg.keywords), height=150)
        exclusions = k2.text_area("Exclusions (papers containing these are skipped)", "\n".join(cfg.exclusions),
                                  height=150)
        st.markdown("##### Research limits")
        r1, r2, r3 = st.columns(3)
        max_retrieve = r1.number_input("Max papers to retrieve", 1, 200, cfg.max_papers_retrieve)
        max_analyse = r2.number_input("Max papers to analyse", 0, 50, cfg.max_papers_analyse)
        min_rel = r3.slider("Minimum relevance score", 0, 100, cfg.min_relevance)
        st.markdown("##### Safety & execution limits")
        s1, s2, s3, s4 = st.columns(4)
        max_cycles = s1.number_input("Max research cycles", 1, 5, cfg.max_cycles)
        max_req = s2.number_input("Max source requests", 1, 50, cfg.max_source_requests)
        max_llm = s3.number_input("Max LLM calls", 0, 100, cfg.max_llm_calls)
        timeout = s4.number_input("Run timeout (s)", 10, 3600, cfg.run_timeout_seconds)
        u1, u2 = st.columns(2)
        use_llm = u1.toggle("Use Gemini for analysis when a key is configured", cfg.use_llm)
        delay = u2.slider("Demo pacing delay (s), so the live feed is watchable", 0.0, 3.0,
                          float(cfg.demo_step_delay), 0.1)
        st.markdown("##### Live sources")
        c1, c2 = st.columns(2)
        use_arxiv = c1.checkbox("arXiv API", "arxiv" in cfg.sources)
        cats = c1.text_input("arXiv categories", ", ".join(cfg.arxiv_categories))
        use_rss = c2.checkbox("RSS feeds", "rss" in cfg.sources)
        feeds = c2.text_area("Feed URLs (one per line)", "\n".join(cfg.rss_feeds), height=90)
        b1, b2 = st.columns([1, 1])
        save = b1.form_submit_button("Save settings", type="primary", use_container_width=True)
        reset = b2.form_submit_button("Restore defaults", use_container_width=True)
    if save:
        try:
            new = ResearchConfig(
                mode=mode, topic=topic or DEFAULT_TOPIC, keywords=_lines(keywords), exclusions=_lines(exclusions),
                sources=[s for s, on in (("arxiv", use_arxiv), ("rss", use_rss)) if on],
                rss_feeds=[x.strip() for x in feeds.splitlines() if x.strip()], arxiv_categories=_lines(cats),
                max_papers_retrieve=max_retrieve, max_papers_analyse=max_analyse, min_relevance=min_rel,
                max_cycles=max_cycles, max_source_requests=max_req, max_llm_calls=max_llm,
                run_timeout_seconds=timeout, use_llm=use_llm, demo_step_delay=delay)
            if new.mode == "live" and not new.sources:
                st.error("Enable at least one live source.")
            elif not new.keywords:
                st.error("Add at least one keyword.")
            else:
                save_config(db, new)
                st.success("Saved. The next run will use these settings.")
                st.rerun()
        except Exception as exc:
            st.error(f"Invalid settings: {exc}")
    if reset:
        save_config(db, ResearchConfig())
        st.success("Defaults restored.")
        st.rerun()

    st.divider()
    a, b = st.columns(2)
    with a:
        st.markdown("##### API configuration")
        if env.gemini_configured:
            st.success(f"Gemini API key detected (value hidden). Model: `{env.gemini_model}`")
        else:
            st.warning("No `GEMINI_API_KEY`. FenfindAI uses its deterministic fallback: keyword relevance "
                       "ranking and extractive summaries, clearly labelled. Add the key to `.env` and restart.")
        st.caption(f"Database: `{env.db_path}`  ·  Logs: `{env.log_dir}`")
        st.markdown("##### Data")
        confirm = st.checkbox("I want to remove the demo sample papers from the library")
        if st.button("Clear demo sample papers", disabled=not confirm):
            n = db.delete_demo_data()
            st.success(f"Removed {n} demo paper(s). Runs, traces and briefings are kept for audit.")
    with b:
        st.markdown("##### Tool allowlist (agent capabilities)")
        st.dataframe(pd.DataFrame([{"tool": k, "kind": v} for k, v in ALLOWED_TOOLS.items()]),
                     hide_index=True, use_container_width=True)
        st.markdown("##### Permanently blocked")
        st.caption(" · ".join(FORBIDDEN_CAPABILITIES.values()))


PAGES: dict = {}


def build_navigation() -> None:
    """Register pages, draw the sidebar and run the selected page."""
    PAGES.update({
        "overview": st.Page(page_overview, title="Overview", icon="🛰️", url_path="overview", default=True),
        "library": st.Page(page_library, title="Research library", icon="📚", url_path="library"),
        "briefings": st.Page(page_briefings, title="Briefings", icon="📝", url_path="briefings"),
        "activity": st.Page(page_activity, title="Agent activity", icon="📡", url_path="activity"),
        "settings": st.Page(page_settings, title="Settings", icon="⚙️", url_path="settings"),
    })
    nav = st.navigation(list(PAGES.values()))
    inject_css()
    sidebar()
    nav.run()
