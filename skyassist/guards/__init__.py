"""
Guards package: one module per guardrail layer.
================================================
input.py   -> INPUT layer   (runs before the agent, in parallel)
context.py -> CONTEXT layer (runs inside the agent, on every tool result)
output.py  -> OUTPUT layer  (runs after the agent, in parallel)
patterns.py-> shared regexes used by all layers and by the trace anonymizer

`timed_result` is the one helper every guard uses so that each GuardResult
carries its own latency, turn and attempt.
"""

from __future__ import annotations

import time

from skyassist.state import GuardResult


def timed_result(guard: str, stage: str, passed: bool, reason: str, started: float, state=None) -> GuardResult:
    """Build a GuardResult, measuring latency from `started` (a time.perf_counter() value)."""
    return GuardResult(
        guard=guard, stage=stage, passed=passed, reason=reason,
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
        turn_id=getattr(state, "turn_id", "") if state is not None else "",
        attempt=getattr(state, "attempts", 0) if state is not None else 0,
    )
