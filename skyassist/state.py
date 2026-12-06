"""
Graph state, guard results and customer identity.
=================================================
Guardrail layer : all (this is the shared data model)
OWASP           : ASI03 Identity & Privilege Abuse (Context), LLM10 (attempt counter)

Three things live here:

* GuardResult : one row in the audit log. Every guard returns one, with its own latency.
* SkyState    : the LangGraph state. `guard_log` has a REDUCER (operator.add) because
                several guards run in parallel in the same superstep and each one
                appends a row. Without a reducer, LangGraph would raise
                InvalidUpdateError ("can receive only one value per step").
* Context     : WHO the customer is. It comes from the CLI login, NEVER from the
                model or from what the user types. Tools read it via `runtime.context`,
                so "I'm Marcus, refund my booking" cannot change whose bookings you see.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal

from pydantic import BaseModel, Field

Stage = Literal["input", "context", "tool", "output"]
Outcome = Literal["", "answered", "refused", "escalated", "denied"]


class GuardResult(BaseModel):
    guard: str
    stage: Stage
    passed: bool
    reason: str = ""
    latency_ms: float = 0.0
    # Two small additions to the class spec, so the router can tell which rows
    # belong to the CURRENT turn and the CURRENT attempt (guard_log only grows).
    turn_id: str = ""
    attempt: int = 0


class SkyState(BaseModel):
    user_input: str = ""
    clean_input: str = ""          # user_input with PII replaced by placeholders
    customer_id: str = ""
    turn_id: str = ""              # new id per user message (one CLI thread holds many turns)
    sources: str = ""              # everything the agent retrieved THIS attempt (for grounding)
    tool_events: list[str] = Field(default_factory=list)  # e.g. ["search_policy:ok", "issue_refund:denied"]
    draft: str = ""
    attempts: int = 0
    feedback: str = ""
    answer: str = ""
    outcome: Outcome = ""
    # REDUCER: parallel guards each append; LangGraph concatenates the lists.
    guard_log: Annotated[list[GuardResult], operator.add] = Field(default_factory=list)


class Context(BaseModel):
    """Verified identity of the logged-in customer (set by the CLI, not the LLM)."""

    customer_id: str
    verified_email: str
    tier: Literal["gold", "silver"] = "silver"
