"""Headless, unattended research run.

    python -m agent.cli                 # uses saved settings (demo mode by default)
    python -m agent.cli --mode live     # live arXiv + RSS
    python -m agent.cli --stop          # kill switch for any running run (from another terminal)

Suitable for cron / Task Scheduler. Ctrl+C triggers the kill switch gracefully.
"""
from __future__ import annotations

import argparse
import sys
import threading

from agent.runner import RunAlreadyActive, create_agent, load_config
from config.settings import get_env_settings
from database.db import Database
from monitoring.tracer import get_logger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one FenfindAI research cycle unattended.")
    parser.add_argument("--mode", choices=["demo", "live"])
    parser.add_argument("--topic")
    parser.add_argument("--keywords", help="comma-separated")
    parser.add_argument("--no-llm", action="store_true", help="force deterministic fallback analysis")
    parser.add_argument("--stop", action="store_true", help="request stop of any running run and exit")
    args = parser.parse_args(argv)

    env = get_env_settings()
    db = Database(env.db_path)
    get_logger(env.log_dir)
    if args.stop:
        n = db.request_stop()
        print(f"Stop requested for {n} running run(s).")
        return 0

    config = load_config(db)
    updates = {}
    if args.mode:
        updates["mode"] = args.mode
    if args.topic:
        updates["topic"] = args.topic
    if args.keywords:
        updates["keywords"] = [k for k in args.keywords.split(",") if k.strip()]
    if args.no_llm:
        updates["use_llm"] = False
    if updates:
        config = config.model_validate({**config.model_dump(), **updates})
    if config.mode == "demo":
        config = config.model_copy(update={"demo_step_delay": 0.0})

    db.mark_stale_runs()
    if db.get_active_run():
        print("A run is already in progress.", file=sys.stderr)
        return 2
    try:
        run_id = db.create_run(config.mode, config.topic, config.model_dump())
    except RunAlreadyActive as exc:
        print(exc, file=sys.stderr)
        return 2
    agent = create_agent(config, db, run_id, env=env)
    print(f"FenfindAI run {run_id} | mode={config.mode} | {agent.analyzer_note}")
    result: dict = {}
    worker = threading.Thread(target=lambda: result.update(agent.run()), daemon=True)
    worker.start()
    try:
        while worker.is_alive():
            worker.join(0.5)
    except KeyboardInterrupt:
        print("\nCtrl+C - requesting stop at next safe checkpoint...")
        db.request_stop(run_id)
        worker.join()
    print(f"Status: {result.get('status')} - {result.get('end_reason')}")
    print(f"Stats: {result.get('stats')}")
    print(f"Budget used: {result.get('budget')}")
    return 0 if result.get("status") in ("completed", "partial") else 1


if __name__ == "__main__":
    sys.exit(main())
