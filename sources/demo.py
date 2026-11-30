"""DEMO MODE sources. Clearly simulated - never used in live mode.

* ``DemoSource`` pages through fictional sample papers bundled with the project.
* ``DemoOutageSource`` always fails, to demonstrate the agent's error recovery.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from sources.models import Paper, SourceError
from sources.normalize import make_paper

DEMO_DATA_PATH = Path(__file__).parent / "demo_data" / "demo_papers.json"
DEMO_SOURCE_LABEL = "demo-sample"


def load_demo_papers(path: Path = DEMO_DATA_PATH) -> list[Paper]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        make_paper(
            paper_id=item["id"],
            title=item["title"],
            abstract=item.get("abstract", ""),
            authors=item.get("authors", []),
            published=item.get("published"),
            url=f"https://example.org/fenfindai-demo/{item['id'].split(':')[-1]}",
            categories=item.get("categories", []),
            source=DEMO_SOURCE_LABEL,
            is_demo=True,
        )
        for item in data["papers"]
    ]


class DemoSource:
    """Serves the sample papers in pages, with optional simulated latency."""

    def __init__(self, path: Path = DEMO_DATA_PATH, latency: float = 0.0,
                 sleep: Callable[[float], None] = time.sleep):
        self.papers = load_demo_papers(path)
        self.latency = latency
        self.sleep = sleep

    def search(self, max_results: int, start: int = 0,
               request_guard: Callable[[], None] | None = None) -> list[Paper]:
        if request_guard:
            request_guard()
        if self.latency:
            self.sleep(self.latency)
        return self.papers[start:start + max_results]


class DemoOutageSource:
    """A simulated feed that is always down (demonstrates error recovery)."""

    def fetch(self, request_guard: Callable[[], None] | None = None) -> list[Paper]:
        if request_guard:
            request_guard()
        raise SourceError("simulated outage (demo mode): feed returned HTTP 503")
