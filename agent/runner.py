"""Builds agents from configuration and runs them (blocking or in a background thread)."""
from __future__ import annotations

import threading
import time
from typing import Callable

from agent.agent import ResearchAgent, SourceAdapter
from agent.analyzer import Analyzer, make_analyzer
from config.settings import EnvSettings, ResearchConfig, get_env_settings
from database.db import Database
from monitoring.tracer import get_logger
from sources.arxiv import ArxivClient
from sources.demo import DemoOutageSource, DemoSource
from sources.rss import RssClient, feed_label

CONFIG_KEY = "research_config"


class RunAlreadyActive(Exception):
    pass


def load_config(db: Database) -> ResearchConfig:
    stored = db.get_setting(CONFIG_KEY)
    if stored:
        try:
            return ResearchConfig.model_validate(stored)
        except Exception:
            pass
    return ResearchConfig()


def save_config(db: Database, config: ResearchConfig) -> None:
    db.set_setting(CONFIG_KEY, config.model_dump())


def build_sources(config: ResearchConfig, *, arxiv: ArxivClient | None = None, rss: RssClient | None = None,
                  demo_latency: float | None = None) -> list[SourceAdapter]:
    """Create source adapters. Demo mode NEVER touches the network; live mode NEVER uses samples."""
    page = config.max_papers_retrieve
    if config.mode == "demo":
        demo = DemoSource(latency=config.demo_step_delay if demo_latency is None else demo_latency)
        outage = DemoOutageSource()
        per_page = max(1, min(page, 8))  # small pages so multi-cycle behaviour is visible
        return [
            SourceAdapter("demo-sample (arXiv-like)", "load_demo_papers",
                          lambda cycle, guard: (lambda r: (r, (cycle * per_page) < len(demo.papers)))(
                              demo.search(per_page, start=(cycle - 1) * per_page, request_guard=guard))),
            SourceAdapter("demo-feed (simulated outage)", "fetch_rss",
                          lambda cycle, guard: (outage.fetch(request_guard=guard), False)),
        ]

    adapters: list[SourceAdapter] = []
    if "arxiv" in config.sources and config.keywords:
        client = arxiv or ArxivClient()
        adapters.append(SourceAdapter(
            "arxiv", "search_arxiv",
            lambda cycle, guard: (lambda r: (r, len(r) >= page))(client.search(
                config.keywords, exclusions=config.exclusions, categories=config.arxiv_categories,
                max_results=page, start=(cycle - 1) * page, request_guard=guard))))
    if "rss" in config.sources:
        client_rss = rss or RssClient()
        for url in config.rss_feeds:
            adapters.append(SourceAdapter(
                feed_label(url), "fetch_rss",
                lambda cycle, guard, u=url: (client_rss.fetch(u, request_guard=guard), False)))
    return adapters


def create_agent(config: ResearchConfig, db: Database, run_id: str, *, env: EnvSettings | None = None,
                 analyzer: Analyzer | None = None, analyzer_note: str = "", sources: list[SourceAdapter] | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> ResearchAgent:
    env = env or get_env_settings()
    if analyzer is None:
        analyzer, analyzer_note = make_analyzer(config, env)
    return ResearchAgent(
        config, db, run_id=run_id, analyzer=analyzer, analyzer_note=analyzer_note or analyzer.name,
        sources=build_sources(config) if sources is None else sources,
        step_delay=config.demo_step_delay if config.mode == "demo" else 0.0, sleep=sleep,
    )


def _start_run_record(db: Database, config: ResearchConfig) -> str:
    db.mark_stale_runs()
    if db.get_active_run():
        raise RunAlreadyActive("a research run is already in progress")
    return db.create_run(config.mode, config.topic, config.model_dump())


def run_blocking(config: ResearchConfig, db: Database, **kwargs) -> dict:
    run_id = _start_run_record(db, config)
    get_logger(get_env_settings().log_dir)
    return create_agent(config, db, run_id, **kwargs).run()


def start_background_run(config: ResearchConfig, db: Database) -> str:
    """Start a run in a daemon thread and return its run_id immediately."""
    run_id = _start_run_record(db, config)
    get_logger(get_env_settings().log_dir)

    def _target() -> None:
        try:
            create_agent(config, db, run_id).run()
        except Exception as exc:  # agent.run() handles its own errors; this is a last resort
            db.update_run(run_id, status="failed", error=f"{type(exc).__name__}: {exc}")

    threading.Thread(target=_target, name=f"fenfindai-{run_id}", daemon=True).start()
    return run_id
