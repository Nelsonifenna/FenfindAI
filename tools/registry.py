"""The agent's tool registry - the ONLY way the agent can act.

``ToolRegistry.call`` enforces, in order, for every tool invocation:
  1. the tool is on the allowlist and registered (else ``ToolBlocked``, audited),
  2. the kill switch (``AgentStopped`` at this checkpoint),
  3. the run deadline,
  4. the LLM call budget for LLM tools,
and then records the call and its outcome in the audit trail.
"""
from __future__ import annotations

import time
from typing import Any, Callable

from monitoring.tracer import Tracer
from safety.guardrails import (AgentStopped, Budget, BudgetExceeded, KillSwitch, ToolBlocked,
                               ensure_tool_allowed)


class ToolRegistry:
    def __init__(self, tracer: Tracer, budget: Budget, kill_switch: KillSwitch):
        self.tracer = tracer
        self.budget = budget
        self.kill_switch = kill_switch
        self._tools: dict[str, Callable[..., Any]] = {}
        self.calls: list[str] = []  # names of tools actually executed (for tests / audit)

    def register(self, name: str, fn: Callable[..., Any]) -> None:
        ensure_tool_allowed(name)  # refuse to even register a non-allowlisted tool
        self._tools[name] = fn

    def request_guard(self) -> None:
        """Passed to network clients; runs before every single HTTP attempt."""
        self.kill_switch.check()
        self.budget.check_deadline()
        self.budget.charge_source_request()

    def call(self, name: str, *, stage: str, input_summary: str = "",
             summarize: Callable[[Any], str] | None = None, charge_llm: bool = False, **kwargs: Any) -> Any:
        try:
            ensure_tool_allowed(name)
            if name not in self._tools:
                raise ToolBlocked(f"tool '{name}' is allowlisted but not registered for this run")
        except ToolBlocked as exc:
            self.tracer.record(stage, "tool_blocked", tool=name, input_summary=input_summary,
                               decision="Refused: tool not permitted. No action taken.",
                               status="blocked", error=str(exc))
            raise
        self.kill_switch.check()
        self.budget.check_deadline()
        if charge_llm:
            self.budget.charge_llm_call()
        started = time.monotonic()
        self.calls.append(name)
        try:
            result = self._tools[name](**kwargs)
        except (AgentStopped, BudgetExceeded):
            raise
        except Exception as exc:
            self.tracer.record(stage, "tool_error", tool=name, input_summary=input_summary,
                               status="error", error=f"{type(exc).__name__}: {exc}",
                               output_summary=f"failed after {time.monotonic() - started:.1f}s")
            raise
        out = summarize(result) if summarize else ""
        self.tracer.record(stage, "tool_call", tool=name, input_summary=input_summary,
                           output_summary=f"{out} ({time.monotonic() - started:.1f}s)".strip())
        return result
