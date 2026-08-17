"""Stage-by-stage latency instrumentation.

Usage:
    tracker = LatencyTracker()
    with tracker.stage("stt"):
        ...
    with tracker.stage("retrieval"):
        ...
    breakdown = tracker.finish()  # -> LatencyBreakdown
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator

from app.schemas import LatencyBreakdown


class LatencyTracker:
    def __init__(self) -> None:
        self._stages: dict[str, float] = {}
        self._t0 = time.perf_counter()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self._stages[name] = self._stages.get(name, 0.0) + elapsed_ms

    def get(self, name: str) -> float | None:
        return self._stages.get(name)

    def finish(self) -> LatencyBreakdown:
        total_ms = (time.perf_counter() - self._t0) * 1000.0
        return LatencyBreakdown(
            stt_ms=self._stages.get("stt"),
            embedding_ms=self._stages.get("embedding"),
            retrieval_ms=self._stages.get("retrieval"),
            generation_ms=self._stages.get("generation"),
            guardrails_ms=self._stages.get("guardrails"),
            total_ms=round(total_ms, 2),
        )
