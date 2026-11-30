"""Polite HTTP GET with timeouts, bounded retries, rate limiting and a guard hook.

``request_guard`` is called before *every* HTTP attempt (including retries). The agent
uses it to charge the source-request budget and to honour the kill switch, so a stop
request or exhausted budget prevents any further network traffic.
"""
from __future__ import annotations

import threading
import time
from typing import Callable

import requests

from sources.models import SourceError

USER_AGENT = "FenfindAI/0.1 (autonomous research agent; open-source hackathon project)"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_RESPONSE_BYTES = 10 * 1024 * 1024  # refuse absurdly large payloads


class RateLimiter:
    """Ensures at least ``min_interval`` seconds between requests (thread-safe)."""

    def __init__(self, min_interval: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.min_interval = min_interval
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = self._clock()
            if self._last is not None:
                remaining = self.min_interval - (now - self._last)
                if remaining > 0:
                    self._sleep(remaining)
            self._last = self._clock()


def get_with_retry(
    url: str,
    *,
    params: dict | None = None,
    session: requests.Session | None = None,
    timeout: float = 20.0,
    max_retries: int = 3,
    backoff: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
    request_guard: Callable[[], None] | None = None,
    rate_limiter: RateLimiter | None = None,
) -> requests.Response:
    """GET ``url``; retry on timeouts, connection errors and 429/5xx. Raises ``SourceError``."""
    http = session or requests
    last_error = "unknown error"
    for attempt in range(1, max_retries + 1):
        if request_guard:
            request_guard()  # may raise AgentStopped / BudgetExceeded - deliberately not caught
        if rate_limiter:
            rate_limiter.wait()
        retry_after = None
        try:
            resp = http.get(url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT})
        except requests.Timeout:
            last_error = f"timeout after {timeout}s"
        except requests.ConnectionError as exc:
            last_error = f"connection error: {type(exc).__name__}"
        except requests.RequestException as exc:
            raise SourceError(f"request failed: {type(exc).__name__}") from exc
        else:
            if resp.status_code == 200:
                if len(resp.content) > MAX_RESPONSE_BYTES:
                    raise SourceError("response too large")
                return resp
            if resp.status_code not in RETRYABLE_STATUS:
                raise SourceError(f"HTTP {resp.status_code} (not retryable)")
            last_error = f"HTTP {resp.status_code}"
            ra = resp.headers.get("Retry-After", "")
            retry_after = min(float(ra), 30.0) if ra.isdigit() else None
        if attempt < max_retries:
            sleep(retry_after if retry_after is not None else backoff * (2 ** (attempt - 1)))
    raise SourceError(f"failed after {max_retries} attempts: {last_error}")
