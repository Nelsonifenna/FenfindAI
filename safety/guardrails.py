"""Execution guardrails: budgets, kill switch, and the tool allowlist.

Every capability the agent has is a registered tool. Anything not on
``ALLOWED_TOOLS`` is refused and the refusal is written to the audit trail.
The agent has no shell, code-execution, file-deletion, email, posting, payment,
credential or package-installation tools - they do not exist in the codebase, and
requests for them are blocked by name.
"""
from __future__ import annotations

import time
from typing import Callable

# Tool name -> resource kind. "network" tools are charged per HTTP attempt via a
# request guard; "llm" tools are charged per model call; "local" tools are free.
ALLOWED_TOOLS: dict[str, str] = {
    "search_arxiv": "network",
    "fetch_rss": "network",
    "load_demo_papers": "network",  # simulated network call in demo mode
    "deduplicate": "local",
    "score_relevance": "local",
    "scan_untrusted_content": "local",
    "analyse_paper": "llm",
    "save_papers": "local",
    "generate_briefing": "llm",
}

# Capabilities that are explicitly forbidden. Used to label blocked requests clearly.
FORBIDDEN_CAPABILITIES: dict[str, str] = {
    "shell": "shell command execution",
    "execute_code": "arbitrary code execution",
    "delete_file": "file deletion",
    "send_email": "sending email",
    "post_external": "posting to external services",
    "payment": "financial transactions",
    "read_credentials": "credential / environment access",
    "install_package": "installing software",
    "change_config": "changing agent configuration or safety rules",
}


class AgentStopped(Exception):
    """Raised at a checkpoint after the operator pressed STOP."""


class BudgetExceeded(Exception):
    def __init__(self, resource: str, detail: str = ""):
        self.resource = resource
        super().__init__(f"budget exceeded: {resource}" + (f" ({detail})" if detail else ""))


class ToolBlocked(Exception):
    """Raised when a tool outside the allowlist is requested."""


class Budget:
    """Hard limits for a single run. All checks raise ``BudgetExceeded``."""

    def __init__(self, *, max_source_requests: int, max_llm_calls: int, max_papers_analysed: int,
                 max_cycles: int, timeout_seconds: float, max_steps: int = 300,
                 clock: Callable[[], float] = time.monotonic):
        self.max_source_requests = max_source_requests
        self.max_llm_calls = max_llm_calls
        self.max_papers_analysed = max_papers_analysed
        self.max_cycles = max_cycles
        self.timeout_seconds = timeout_seconds
        self.max_steps = max_steps
        self._clock = clock
        self._start = clock()
        self.source_requests = 0
        self.llm_calls = 0
        self.papers_analysed = 0
        self.steps = 0

    # --- read-only helpers -------------------------------------------------
    def elapsed(self) -> float:
        return self._clock() - self._start

    def source_requests_remaining(self) -> int:
        return max(0, self.max_source_requests - self.source_requests)

    def llm_calls_remaining(self) -> int:
        return max(0, self.max_llm_calls - self.llm_calls)

    def snapshot(self) -> dict:
        return {
            "source_requests": f"{self.source_requests}/{self.max_source_requests}",
            "llm_calls": f"{self.llm_calls}/{self.max_llm_calls}",
            "papers_analysed": f"{self.papers_analysed}/{self.max_papers_analysed}",
            "elapsed_s": round(self.elapsed(), 1),
            "timeout_s": self.timeout_seconds,
        }

    # --- enforcing checks --------------------------------------------------
    def check_deadline(self) -> None:
        if self.elapsed() > self.timeout_seconds:
            raise BudgetExceeded("timeout", f"run exceeded {self.timeout_seconds}s")

    def charge_step(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise BudgetExceeded("steps", f"more than {self.max_steps} agent steps")

    def charge_source_request(self) -> None:
        if self.source_requests >= self.max_source_requests:
            raise BudgetExceeded("source_requests", f"limit {self.max_source_requests}")
        self.source_requests += 1

    def charge_llm_call(self) -> None:
        if self.llm_calls >= self.max_llm_calls:
            raise BudgetExceeded("llm_calls", f"limit {self.max_llm_calls}")
        self.llm_calls += 1

    def charge_paper_analysis(self) -> None:
        if self.papers_analysed >= self.max_papers_analysed:
            raise BudgetExceeded("papers_analysed", f"limit {self.max_papers_analysed}")
        self.papers_analysed += 1


class KillSwitch:
    """Polls the persistent stop flag. ``check()`` is the agent's safe checkpoint."""

    def __init__(self, is_stop_requested: Callable[[], bool],
                 on_checkpoint: Callable[[], None] | None = None):
        self._is_stop_requested = is_stop_requested
        self._on_checkpoint = on_checkpoint
        self.triggered = False

    def check(self) -> None:
        if self._on_checkpoint:
            self._on_checkpoint()
        if self.triggered or self._is_stop_requested():
            self.triggered = True
            raise AgentStopped("stop requested by operator")


def ensure_tool_allowed(name: str) -> str:
    """Return the tool's resource kind, or raise ``ToolBlocked``."""
    if name in ALLOWED_TOOLS:
        return ALLOWED_TOOLS[name]
    label = FORBIDDEN_CAPABILITIES.get(name, "unregistered tool")
    raise ToolBlocked(f"tool '{name}' is not in the allowlist ({label})")
