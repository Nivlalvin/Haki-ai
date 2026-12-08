"""Circuit breaker around a model backend.

Free tiers rate-limit (HTTP 429) and time out. After `threshold` consecutive
availability failures the breaker opens: for `cooldown` seconds every call
returns at once with error "circuit_open" instead of waiting on a provider that
is down. The API then falls back to unassisted manual triage. After the
cooldown one trial call is let through; success closes the breaker.

Only availability failures count. A malformed answer or a safety decline is a
real answer from a working provider and does not trip the breaker.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

from pydantic import BaseModel

from .llm import LLM, LLMResult, _failure
from .schemas import Document

UNAVAILABLE = {"rate_limited", "timeout", "connection_error", "circuit_open", "api_error_500", "api_error_502", "api_error_503", "api_error_504", "api_error_529"}


class CircuitBreakerLLM:
    def __init__(self, inner: LLM, threshold: int = 3, cooldown: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.inner = inner
        self.threshold = threshold
        self.cooldown = cooldown
        self.clock = clock
        self.failures = 0
        self.opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "open" if self.clock() - self.opened_at < self.cooldown else "half_open"

    def generate(self, *, system: str, documents: list[Document], instruction: str, output_model: type[BaseModel]) -> LLMResult:
        with self._lock:
            if self.state == "open":
                return _failure("circuit_open")
        res = self.inner.generate(system=system, documents=documents, instruction=instruction, output_model=output_model)
        with self._lock:
            if res.error in UNAVAILABLE:
                self.failures += 1
                if self.failures >= self.threshold or self.opened_at is not None:
                    self.opened_at = self.clock()  # open, or re-open after a failed trial
            else:
                self.failures = 0
                self.opened_at = None
        return res
