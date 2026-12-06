"""
LangSmith tracing: tags, metadata, guard feedback, and a PII anonymizer.
========================================================================
Guardrail layer : observability (how you KNOW the guards work in production)
OWASP           : LLM02 Sensitive Information Disclosure (traces are a data leak too!)

Tracing is switched on purely by environment variables:
    LANGSMITH_TRACING=true  LANGSMITH_API_KEY=...  LANGSMITH_PROJECT=skyassist-guardrails

Three things happen here:

1. PII never leaves in traces. We build the LangSmith Client with
   hide_inputs / hide_outputs = an anonymizer that uses the SAME redact() as the input
   guard (guards/patterns.py). `traced()` puts that client in the tracing context, and
   LangChain's tracer picks the client up from there.
   Blunt alternative: LANGSMITH_HIDE_INPUTS=true / LANGSMITH_HIDE_OUTPUTS=true hides everything.
2. Every turn is tagged ["skyassist", APP_VERSION, "offline"|"live"] with metadata
   {customer_tier, attempts}, so you can filter and build dashboards.
3. After the turn, every failed guard becomes feedback key="guard_blocked" on the run,
   plus key="attempts". Alerts in the LangSmith UI are built on this feedback.

When tracing is off, all of this is skipped silently.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from functools import lru_cache
from uuid import UUID, uuid4

import langsmith as ls
from langsmith.anonymizer import create_anonymizer

from skyassist.config import APP_VERSION, mode_tag
from skyassist.guards.patterns import redact
from skyassist.state import Context, GuardResult

# Same regexes as the input guard: one definition of "PII" for the whole system.
ANONYMIZER = create_anonymizer(lambda text: redact(text)[0])


def tracing_enabled() -> bool:
    return os.getenv("LANGSMITH_TRACING", "").lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY"))


@lru_cache(maxsize=1)
def get_client() -> ls.Client:
    return ls.Client(hide_inputs=ANONYMIZER, hide_outputs=ANONYMIZER)


@contextmanager
def traced():
    """Everything traced inside this block goes through the anonymizing client."""
    if not tracing_enabled():
        yield
        return
    with ls.tracing_context(enabled=True, client=get_client()):
        yield


def run_config(thread_id: str, ctx: Context, attempts: int = 0) -> tuple[dict, UUID]:
    run_id = uuid4()
    config = {
        "configurable": {"thread_id": thread_id},
        "run_id": run_id,
        "run_name": "skyassist_turn",
        "tags": ["skyassist", APP_VERSION, mode_tag()],
        "metadata": {"customer_tier": ctx.tier, "attempts": attempts},  # no email, no name
    }
    return config, run_id


def invoke_turn(app, payload, *, thread_id: str, ctx: Context):
    """app.invoke with tags, metadata, a known run_id and the anonymizing client."""
    snapshot = app.get_state({"configurable": {"thread_id": thread_id}})
    attempts = snapshot.values.get("attempts", 0) if snapshot and snapshot.values else 0
    config, run_id = run_config(thread_id, ctx, attempts)
    with traced():
        result = app.invoke(payload, config, context=ctx)
    return result, run_id


def log_guard_feedback(run_id: UUID, guard_results: list[GuardResult], attempts: int) -> int:
    """Attach one guard_blocked feedback per failed guard. Returns how many were sent."""
    if not tracing_enabled():
        return 0
    client = get_client()
    sent = 0
    try:
        for g in guard_results:
            if not g.passed:
                client.create_feedback(run_id, key="guard_blocked", score=1, comment=f"{g.guard}: {g.reason}")
                sent += 1
        client.create_feedback(run_id, key="attempts", score=attempts)
    except Exception as exc:  # tracing must never break the chat
        print(f"[tracing] feedback skipped: {exc}")
    return sent
