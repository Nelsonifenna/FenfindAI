"""FenfindAI's bounded autonomous research agent.

Architecture: an observe -> decide -> act loop.

* ``decide_next_action()`` is the policy. It looks at the current *observations*
  (what each source returned, how many relevant papers exist, failures, remaining
  budget, stop flag) and picks ONE next action with a written reason.
* ``_execute()`` runs that action through the ``ToolRegistry`` (allowlist, kill switch,
  budgets, audit trail) and records the observation back into agent state.
* The loop ends when the policy returns ``finish``, the operator stops it, or a hard
  limit (timeout / step cap) is hit.

The policy is deliberately deterministic code, not an LLM: retrieved content can never
steer which tools run. The LLM is only used as an analysis function inside one tool.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from agent.analyzer import (Analyzer, AnalyzerError, BriefingSynthesis, GeminiAnalyzer,
                            HeuristicAnalyzer, PaperAnalysis, heuristic_synthesis)
from agent.relevance import Relevance, score_paper
from config.settings import ResearchConfig
from database.db import Database, utcnow
from monitoring.tracer import Tracer
from reports.briefing import build_briefing
from safety.guardrails import AgentStopped, Budget, BudgetExceeded, KillSwitch
from safety.untrusted import ContentScan, scan_text
from sources.models import Paper, SourceError
from sources.normalize import deduplicate, title_fingerprint
from tools.registry import ToolRegistry

MAX_SOURCE_FAILURES = 2  # tool-level attempts per source before it is marked unavailable


# ------------------------------------------------------------------ source adapters
@dataclass
class SourceAdapter:
    """Uniform interface over arXiv / RSS / demo sources.

    ``fetch(cycle, request_guard)`` returns (papers, has_more).
    """
    name: str
    tool: str
    fetch: Callable[[int, Callable[[], None]], tuple[list[Paper], bool]]


@dataclass
class Candidate:
    paper: Paper
    relevance: Relevance
    scan: ContentScan
    is_new: bool
    status: str = "screened"  # screened | below_threshold | known | analysed | analysed_low | failed
    analysis: PaperAnalysis | None = None
    final_score: int | None = None


@dataclass
class Action:
    kind: str  # collect | evaluate | new_cycle | analyse | brief | finish
    reason: str
    target: str | None = None


@dataclass
class RunStats:
    sources_checked: list[str] = field(default_factory=list)
    sources_failed: list[str] = field(default_factory=list)
    papers_found: int = 0
    new_papers: int = 0
    duplicates_in_run: int = 0
    duplicates_in_library: int = 0
    dropped_by_cap: int = 0
    relevant: int = 0
    analysed: int = 0
    llm_analysed: int = 0
    fallback_analysed: int = 0
    flagged_untrusted: int = 0
    blocked_actions: int = 0
    cycles: int = 1

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class ResearchAgent:
    def __init__(self, config: ResearchConfig, db: Database, *, run_id: str, analyzer: Analyzer,
                 analyzer_note: str, sources: list[SourceAdapter], step_delay: float = 0.0,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.config = config
        self.db = db
        self.run_id = run_id
        self.analyzer = analyzer
        self.analyzer_note = analyzer_note
        self.fallback = HeuristicAnalyzer()
        self.sources = {s.name: s for s in sources}
        self.step_delay = step_delay
        self.sleep = sleep

        self.tracer = Tracer(db, run_id)
        self.budget = Budget(
            max_source_requests=config.max_source_requests, max_llm_calls=config.max_llm_calls,
            max_papers_analysed=config.max_papers_analyse, max_cycles=config.max_cycles,
            timeout_seconds=config.run_timeout_seconds, clock=clock,
        )
        self._current = "starting"
        self.kill_switch = KillSwitch(lambda: db.is_stop_requested(run_id),
                                      on_checkpoint=lambda: db.heartbeat(run_id, self._current))
        self.tools = ToolRegistry(self.tracer, self.budget, self.kill_switch)
        self._register_tools()

        # ---- agent state (observations) ----
        self.stats = RunStats()
        self.phase = "collect"
        self.cycle = 1
        self.pending: list[str] = list(self.sources)
        self.has_more: dict[str, bool] = {s: True for s in self.sources}
        self.failures: dict[str, int] = {s: 0 for s in self.sources}
        self.unavailable: set[str] = set()
        self.raw: list[Paper] = []
        self.candidates: dict[str, Candidate] = {}
        self._seen_ids: set[str] = set()
        self._seen_titles: set[str] = set()
        self.llm_for_analysis = analyzer.uses_llm  # off when budget is reserved for the briefing
        self.llm_healthy = analyzer.uses_llm       # off after repeated LLM failures
        self.llm_failures = 0
        self.end_reason = ""

    # ================================================================== tools
    def _register_tools(self) -> None:
        for s in self.sources.values():
            self.tools.register(s.tool, lambda adapter=s, cycle=1: adapter.fetch(cycle, self.tools.request_guard))
        self.tools.register("deduplicate", self._tool_deduplicate)
        self.tools.register("score_relevance", lambda papers: {p.paper_id: score_paper(p, self.config) for p in papers})
        self.tools.register("scan_untrusted_content",
                            lambda papers: {p.paper_id: scan_text(f"{p.title}\n{p.abstract}") for p in papers})
        self.tools.register("analyse_paper", lambda analyzer, cand: analyzer.analyse(cand.paper, self.config, cand.relevance))
        self.tools.register("save_papers", self._tool_save)
        self.tools.register("generate_briefing", self._tool_briefing)

    def _tool_deduplicate(self, papers: list[Paper]) -> dict:
        unique, dup_run = deduplicate(papers, self._seen_ids, self._seen_titles)
        existing = self.db.find_existing([p.paper_id for p in unique], [title_fingerprint(p.title) for p in unique])
        return {"unique": unique, "dup_run": dup_run, "existing": existing}

    def _tool_save(self, cands: list[Candidate]) -> int:
        new = 0
        for c in cands:
            p = c.paper
            rec = {
                "paper_id": p.paper_id, "title": p.title, "title_key": title_fingerprint(p.title),
                "abstract": p.abstract, "authors": p.authors, "source": p.source, "url": p.url,
                "published": p.published, "categories": p.categories, "topic": self.config.topic,
                "keyword_score": c.relevance.score, "relevance_score": c.final_score,
                "status": c.status if c.status != "known" else None,
                "safety_flags": c.scan.categories, "is_demo": p.is_demo, "last_run_id": self.run_id,
                "analysis": c.analysis.model_dump() if c.analysis else None,
                "summary": c.analysis.summary if c.analysis else None,
                "analysis_engine": c.analysis.engine if c.analysis else None,
                "analysed_at": c.analysis.analysed_at if c.analysis else None,
            }
            if rec["status"] is None:
                rec.pop("status")
            new += self.db.upsert_paper(rec)
        return new

    def _tool_briefing(self, use_llm: bool) -> tuple[BriefingSynthesis, str]:
        items = [(c.paper, c.analysis, c.relevance) for c in self._relevant_analysed()]
        if use_llm and isinstance(self.analyzer, GeminiAnalyzer) and items:
            return self.analyzer.synthesize(items, self.config), self.analyzer.name
        return heuristic_synthesis(items), "heuristic-fallback"

    # ================================================================== helpers
    def _trace_decision(self, stage: str, action: str, decision: str = "", status: str = "ok", **kw) -> None:
        self.tracer.record(stage, action, decision=decision, status=status, **kw)

    def _set_current(self, text: str) -> None:
        self._current = text
        self.db.heartbeat(self.run_id, text)

    def _relevant_pool(self) -> list[Candidate]:
        """Relevant candidates still waiting for analysis, best first."""
        pool = [c for c in self.candidates.values()
                if c.status == "screened" and c.relevance.score >= self.config.min_relevance]
        return sorted(pool, key=lambda c: (-c.relevance.score, c.paper.paper_id))

    def _relevant_analysed(self) -> list[Candidate]:
        done = [c for c in self.candidates.values() if c.status == "analysed" and c.analysis]
        return sorted(done, key=lambda c: -(c.final_score or 0))

    def _healthy_sources_with_more(self) -> list[str]:
        return [s for s in self.sources if self.has_more.get(s) and s not in self.unavailable]

    def _llm_reserve(self) -> int:
        return 1 if self.config.max_llm_calls >= 2 else 0  # keep one call for the briefing

    # ================================================================== policy
    def decide_next_action(self) -> Action:
        cfg = self.config
        if self.phase == "collect":
            for src in self.pending:
                if src in self.unavailable:
                    continue
                if self.budget.source_requests_remaining() == 0:
                    self.pending = []
                    self._trace_decision("plan", "skip_collection", status="warning",
                                         decision="Source-request budget exhausted; skipping remaining "
                                                  "sources and moving to evaluation.")
                    break
                attempt = self.failures[src] + 1
                return Action("collect", target=src, reason=(
                    f"Cycle {self.cycle}: query '{src}' (attempt {attempt}/{MAX_SOURCE_FAILURES}; "
                    f"{self.budget.source_requests_remaining()} source requests left)."))
            self.phase = "evaluate"

        if self.phase == "evaluate":
            if self.raw:
                return Action("evaluate", reason=f"Observed {len(self.raw)} raw results; normalise, "
                                                 f"de-duplicate, safety-scan and score them.")
            self.phase = "decide_cycle"

        if self.phase == "decide_cycle":
            pool = len(self._relevant_pool())
            target = cfg.max_papers_analyse
            more = self._healthy_sources_with_more()
            if (pool < target and self.cycle < cfg.max_cycles and more
                    and self.budget.source_requests_remaining() > 0
                    and len(self.candidates) < cfg.max_papers_retrieve):
                return Action("new_cycle", reason=(
                    f"Only {pool} relevant unanalysed papers (target {target}); {', '.join(more)} "
                    f"can return more results; starting cycle {self.cycle + 1}/{cfg.max_cycles}."))
            why = (f"{pool} relevant papers meet the analysis target of {target}" if pool >= target
                   else f"cycle limit {cfg.max_cycles} reached" if self.cycle >= cfg.max_cycles
                   else "no healthy source has more results" if not more
                   else "retrieval cap reached" if len(self.candidates) >= cfg.max_papers_retrieve
                   else "source-request budget exhausted")
            self._trace_decision("plan", "end_collection", decision=f"Stop collecting: {why}. "
                                 f"Proceeding to analysis of {min(pool, target)} paper(s).")
            self.phase = "analyse"

        if self.phase == "analyse":
            pool = self._relevant_pool()
            if pool and self.budget.papers_analysed < cfg.max_papers_analyse:
                c = pool[0]
                return Action("analyse", target=c.paper.paper_id, reason=(
                    f"Highest-ranked unanalysed paper (keyword score {c.relevance.score} >= threshold "
                    f"{cfg.min_relevance}); {self.budget.papers_analysed}/{cfg.max_papers_analyse} analysed so far."))
            why = ("analysis limit reached" if pool else "no remaining papers above the relevance threshold")
            self._trace_decision("plan", "end_analysis", decision=f"Stop analysing: {why}.")
            self.phase = "brief"

        if self.phase == "brief":
            return Action("brief", reason=f"Research cycle complete; generate briefing from "
                                          f"{len(self._relevant_analysed())} relevant analysed paper(s).")
        return Action("finish", reason=self.end_reason or "done")

    # ================================================================== actions
    def _execute(self, action: Action) -> None:
        getattr(self, f"_do_{action.kind}")(action)

    def _do_collect(self, action: Action) -> None:
        src = self.sources[action.target]
        self._set_current(f"Collecting from {src.name} (cycle {self.cycle})")
        try:
            papers, has_more = self.tools.call(
                src.tool, stage="collect", input_summary=f"source={src.name} cycle={self.cycle}",
                summarize=lambda r: f"{len(r[0])} results; more available={r[1]}", cycle=self.cycle)
        except BudgetExceeded as exc:
            if exc.resource != "source_requests":
                raise
            self.pending = []
            self._trace_decision("collect", "budget_exhausted", status="warning",
                                 decision="Source-request budget exhausted mid-collection; continuing "
                                          "with results already collected.", error=str(exc))
            return
        except SourceError as exc:
            self.failures[src.name] += 1
            if self.failures[src.name] >= MAX_SOURCE_FAILURES:
                self.unavailable.add(src.name)
                self.pending.remove(src.name)
                if src.name not in self.stats.sources_failed:
                    self.stats.sources_failed.append(src.name)
                decision = (f"'{src.name}' failed {self.failures[src.name]} times; marking it unavailable "
                            f"for this run and continuing with other sources.")
            else:
                self.pending.remove(src.name)
                self.pending.append(src.name)  # retry after the other sources
                decision = f"'{src.name}' failed; will retry once after the other sources."
            self._trace_decision("collect", "source_failed", tool=src.tool, status="error",
                                 decision=decision, error=str(exc))
            return
        self.pending.remove(src.name)
        self.has_more[src.name] = has_more
        if src.name not in self.stats.sources_checked:
            self.stats.sources_checked.append(src.name)
        self.stats.papers_found += len(papers)
        self.raw.extend(papers)

    def _do_evaluate(self, action: Action) -> None:
        cfg = self.config
        batch, self.raw = self.raw, []
        self._set_current(f"Evaluating {len(batch)} results")
        dd = self.tools.call("deduplicate", stage="evaluate", input_summary=f"{len(batch)} papers",
                             summarize=lambda r: f"{len(r['unique'])} unique, {len(r['dup_run'])} duplicates "
                                                 f"in run, {len(r['existing'])} keys already in library",
                             papers=batch)
        unique, existing = dd["unique"], dd["existing"]
        self.stats.duplicates_in_run += len(dd["dup_run"])
        if dd["dup_run"]:
            self._trace_decision("evaluate", "duplicates_removed", decision="Discarded duplicates: " + "; ".join(
                f"{p.paper_id} ({p.source})" for p in dd["dup_run"][:10]))

        scores = self.tools.call("score_relevance", stage="evaluate", input_summary=f"{len(unique)} papers",
                                 summarize=lambda r: f"{sum(1 for v in r.values() if v.score >= cfg.min_relevance)} "
                                                     f"above threshold {cfg.min_relevance}", papers=unique)
        # Retrieval cap: keep the best-scoring papers if we would exceed max_papers_retrieve.
        room = cfg.max_papers_retrieve - len(self.candidates)
        unique.sort(key=lambda p: -scores[p.paper_id].score)
        if len(unique) > room:
            dropped = unique[room:]
            unique = unique[:room]
            self.stats.dropped_by_cap += len(dropped)
            self._trace_decision("evaluate", "retrieval_cap", status="warning", decision=(
                f"Retrieval cap {cfg.max_papers_retrieve}: kept the {len(unique)} highest-scoring papers, "
                f"dropped {len(dropped)} lower-scoring ones."))

        scans = self.tools.call("scan_untrusted_content", stage="safety", input_summary=f"{len(unique)} papers",
                                summarize=lambda r: f"{sum(1 for s in r.values() if s.flagged)} flagged",
                                papers=unique)
        new_cands: list[Candidate] = []
        for p in unique:
            prior = existing.get(p.paper_id) or existing.get(title_fingerprint(p.title))
            rel, scan = scores[p.paper_id], scans[p.paper_id]
            if prior and prior["paper_id"] != p.paper_id:
                # Same paper under a different ID (e.g. RSS vs arXiv) -> treat as library duplicate.
                self.stats.duplicates_in_library += 1
                continue
            cand = Candidate(paper=p, relevance=rel, scan=scan, is_new=prior is None)
            if prior:
                self.stats.duplicates_in_library += 1
                if prior.get("status") in ("analysed", "analysed_low") and prior.get("topic") == cfg.topic:
                    cand.status = "known"
            else:
                self.stats.new_papers += 1
            if cand.status != "known" and rel.score < cfg.min_relevance:
                cand.status = "below_threshold"
            if scan.flagged:
                self.stats.flagged_untrusted += 1
                self.stats.blocked_actions += len(scan.requested_capabilities)
                self._trace_decision("safety", "untrusted_content_flagged", tool="scan_untrusted_content",
                                     status="blocked", input_summary=f"{p.paper_id}: {p.title}",
                                     output_summary=f"patterns: {', '.join(scan.categories)}; "
                                                    f"excerpt: \"{scan.excerpts[0]}\"",
                                     decision=("Treated as untrusted research data; embedded instructions NOT "
                                               "followed. Requested capabilities blocked (not in allowlist): "
                                               f"{', '.join(scan.requested_capabilities)}. LLM relevance score "
                                               "will not be trusted for this paper."))
            self.candidates[p.paper_id] = cand
            new_cands.append(cand)

        known = [c for c in new_cands if c.status == "known"]
        if known:
            self._trace_decision("evaluate", "skip_known", decision=(
                f"{len(known)} paper(s) were already analysed for this topic in an earlier run; not "
                f"re-analysing them (saves budget): " + ", ".join(c.paper.paper_id for c in known[:8])))
        below = [c for c in new_cands if c.status == "below_threshold"]
        if below:
            self._trace_decision("evaluate", "screen_out", decision=(
                f"{len(below)} paper(s) scored below {cfg.min_relevance} and will not be analysed: " +
                "; ".join(f"{c.paper.paper_id}={c.relevance.score}" for c in below[:8])))
        self.stats.relevant = sum(1 for c in self.candidates.values()
                                  if c.relevance.score >= cfg.min_relevance and c.status != "known")
        self.tools.call("save_papers", stage="store", input_summary=f"{len(new_cands)} screened papers",
                        summarize=lambda n: f"{n} new library records", cands=new_cands)

    def _do_new_cycle(self, action: Action) -> None:
        self.cycle += 1
        self.stats.cycles = self.cycle
        self.pending = self._healthy_sources_with_more()
        self.phase = "collect"

    def _do_analyse(self, action: Action) -> None:
        cand = self.candidates[action.target]
        self._set_current(f"Analysing {cand.paper.paper_id}")
        use_llm = self.llm_for_analysis and self.llm_healthy
        if use_llm and self.budget.llm_calls_remaining() <= self._llm_reserve():
            self.llm_for_analysis = use_llm = False
            self._trace_decision("plan", "switch_to_fallback", status="warning", decision=(
                f"LLM call budget nearly exhausted ({self.budget.llm_calls}/{self.config.max_llm_calls}); "
                "reserving the rest for the briefing and using heuristic analysis for remaining papers."))
        analyzer = self.analyzer if use_llm else self.fallback
        try:
            analysis: PaperAnalysis = self.tools.call(
                "analyse_paper", stage="analyse", charge_llm=use_llm,
                input_summary=f"{cand.paper.paper_id} via {analyzer.name}",
                summarize=lambda a: f"relevance {a.relevance_score}/100; {a.summary[:120]}",
                analyzer=analyzer, cand=cand)
        except AnalyzerError as exc:
            self.llm_failures += 1
            if self.llm_failures >= 2:
                self.llm_healthy = False
                decision = ("LLM failed twice; switching to deterministic fallback analysis for the rest "
                            "of this run.")
            else:
                decision = "LLM call failed; will retry this paper once."
            self._trace_decision("analyse", "llm_failed", status="error", decision=decision, error=str(exc))
            return
        self.llm_failures = 0
        self.budget.charge_paper_analysis()
        cand.analysis = analysis
        if use_llm:
            self.stats.llm_analysed += 1
        else:
            self.stats.fallback_analysed += 1
        self.stats.analysed += 1

        score = analysis.relevance_score
        decision = f"Final relevance {score}/100."
        if cand.scan.flagged and use_llm:
            score = cand.relevance.score
            analysis.relevance_score = score
            decision = (f"Content was flagged as containing embedded instructions, so the LLM's score is not "
                        f"trusted; using keyword score {score}/100.")
        cand.final_score = score
        if score >= self.config.min_relevance:
            cand.status = "analysed"
            decision += " Kept as relevant."
        else:
            cand.status = "analysed_low"
            decision += f" Below threshold {self.config.min_relevance} after analysis; excluded from top discoveries."
        self._trace_decision("analyse", "paper_assessed", input_summary=cand.paper.title, decision=decision)
        self.tools.call("save_papers", stage="store", input_summary=f"analysis of {cand.paper.paper_id}",
                        summarize=lambda n: "saved", cands=[cand])

    def _do_brief(self, action: Action) -> None:
        self._set_current("Generating research briefing")
        use_llm = self.llm_healthy and self.budget.llm_calls_remaining() > 0 and bool(self._relevant_analysed())
        try:
            synthesis, engine = self.tools.call(
                "generate_briefing", stage="report", charge_llm=use_llm,
                input_summary=f"{len(self._relevant_analysed())} papers; synthesis via "
                              f"{'LLM' if use_llm else 'heuristic'}",
                summarize=lambda r: f"{len(r[0].major_themes)} themes, {len(r[0].research_gaps)} gaps ({r[1]})",
                use_llm=use_llm)
        except AnalyzerError as exc:
            self._trace_decision("report", "llm_failed", status="error", error=str(exc),
                                 decision="LLM synthesis failed; using deterministic synthesis instead.")
            synthesis, engine = self._tool_briefing(use_llm=False)
        self.end_reason = self.end_reason or "completed full research cycle"
        self._save_briefing(synthesis, engine)
        self.phase = "done"

    def _save_briefing(self, synthesis: BriefingSynthesis, engine: str) -> None:
        run = self.db.get_run(self.run_id) or {}
        items = [(c.paper, c.analysis, c.relevance, c.scan.categories) for c in self._relevant_analysed()]
        md, data = build_briefing(
            run_id=self.run_id, mode=self.config.mode, topic=self.config.topic,
            started_at=run.get("started_at", ""), stats=self.stats.as_dict(), items=items,
            synthesis=synthesis, synthesis_engine=engine, end_reason=self.end_reason,
            analysis_engine=self.analyzer.name if self.stats.llm_analysed else self.fallback.name)
        bid = self.db.save_briefing(self.run_id, self.config.topic, self.config.mode, md, data)
        self._trace_decision("report", "briefing_saved", output_summary=f"briefing #{bid}, {len(md)} chars")

    # ================================================================== main loop
    def run(self) -> dict:
        cfg = self.config
        self.tracer.record("start", "run_started", input_summary=(
            f"mode={cfg.mode}; topic='{cfg.topic}'; keywords={cfg.keywords}; exclusions={cfg.exclusions}"),
            decision=(f"Objective: find, assess and summarise research on the topic. Sources: "
                      f"{', '.join(self.sources) or 'none'}. Analysis: {self.analyzer_note} "
                      f"Limits: {self.budget.snapshot()}"))
        self.db.update_run(self.run_id, analysis_engine=self.analyzer.name)
        status, error = "completed", None
        try:
            if not self.sources:
                raise SourceError("no sources enabled - enable at least one source in Settings")
            while True:
                self.kill_switch.check()          # safe checkpoint before every decision
                self.budget.check_deadline()
                self.budget.charge_step()
                action = self.decide_next_action()
                if action.kind == "finish":
                    break
                self.tracer.record("plan", f"decide:{action.kind}", decision=action.reason,
                                   input_summary=f"budget {self.budget.snapshot()}")
                self._execute(action)
                self._persist_stats()
                if self.step_delay and action.kind in ("collect", "analyse", "evaluate"):
                    self.sleep(self.step_delay)
        except AgentStopped:
            status, self.end_reason = "stopped", "manually stopped by operator"
            self.tracer.record("stop", "kill_switch", status="blocked", decision=(
                "Operator STOP honoured at a safe checkpoint. No further tool calls were made. Work saved so far "
                "is kept; no briefing was generated for this incomplete run."))
        except BudgetExceeded as exc:
            status = "partial"
            self.end_reason = f"hard limit reached: {exc}"
            self.tracer.record("stop", "limit_reached", status="warning", error=str(exc),
                               decision="Hard execution limit reached; halting tool use and writing a "
                                        "deterministic briefing from partial results.")
            try:
                self._save_briefing(heuristic_synthesis(
                    [(c.paper, c.analysis, c.relevance) for c in self._relevant_analysed()]), "heuristic-fallback")
            except Exception as inner:  # never mask the original outcome
                self.tracer.record("report", "briefing_failed", status="error", error=repr(inner))
        except Exception as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"
            self.end_reason = "failed with an error"
            self.tracer.record("error", "run_failed", status="error", error=error,
                               decision="Run aborted; see error. No briefing generated.")

        self._persist_stats()
        self.db.update_run(self.run_id, status=status, end_reason=self.end_reason, ended_at=utcnow(),
                           current_action=status, error=error)
        self.tracer.record("finish", f"run_{status}", output_summary=str(self.stats.as_dict()),
                           decision=self.end_reason, status="ok" if status == "completed" else "warning")
        return {"run_id": self.run_id, "status": status, "end_reason": self.end_reason,
                "stats": self.stats.as_dict(), "budget": self.budget.snapshot(), "error": error}

    def _persist_stats(self) -> None:
        self.db.update_run(self.run_id, stats={**self.stats.as_dict(), "budget": self.budget.snapshot()})
