"""Audit trail: every agent event goes to SQLite (for the dashboard) and to a
JSON-lines log file (for offline inspection). All text is secret-redacted first."""
from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from database.db import Database, utcnow
from safety.untrusted import redact

_MAX = 600
_LOGGER_NAME = "fenfindai"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": utcnow(), "level": record.levelname, "logger": record.name,
                   "message": redact(record.getMessage())}
        payload.update({k: redact(str(v)) for k, v in getattr(record, "fields", {}).items()})
        return json.dumps(payload, ensure_ascii=False)


def get_logger(log_dir: Path | None = None) -> logging.Logger:
    logger = logging.getLogger(_LOGGER_NAME)
    if log_dir and not any(isinstance(h, RotatingFileHandler) for h in logger.handlers):
        log_dir.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(log_dir / "fenfindai.log", maxBytes=2_000_000, backupCount=3,
                                      encoding="utf-8")
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def _clip(value: object) -> str:
    text = redact("" if value is None else str(value))
    return text if len(text) <= _MAX else text[: _MAX - 1] + "…"


class Tracer:
    def __init__(self, db: Database, run_id: str, logger: logging.Logger | None = None):
        self.db = db
        self.run_id = run_id
        self.logger = logger or logging.getLogger(_LOGGER_NAME)

    def record(self, stage: str, action: str, *, tool: str | None = None, input_summary: object = "",
               output_summary: object = "", decision: object = "", status: str = "ok",
               error: object = None) -> None:
        fields = {
            "stage": stage, "action": action, "tool": tool or "",
            "input_summary": _clip(input_summary), "output_summary": _clip(output_summary),
            "decision": _clip(decision), "status": status, "error": _clip(error) if error else None,
        }
        self.db.add_trace(self.run_id, **fields)
        level = logging.ERROR if status == "error" else logging.WARNING if status in ("blocked", "warning") \
            else logging.INFO
        self.logger.log(level, f"{stage}/{action}", extra={"fields": {"run_id": self.run_id, **fields}})
