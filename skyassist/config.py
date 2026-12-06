"""
Configuration: environment, limits, and the model factory.
==========================================================
Guardrail layer : all (central place for every limit and threshold)
OWASP           : LLM10 Unbounded Consumption (size / call / attempt limits)

Two run modes:

* OFFLINE (SKYASSIST_OFFLINE=1, or automatically when OPENAI_API_KEY is missing):
  FakeModel / FakeJudge from fakes.py stand in for the LLMs. Every guard, the graph,
  the retry loop and human approval still run for real. Tests always use this mode.
* LIVE: real OpenAI models via langchain's init_chat_model.

Env vars are read in functions (not at import time) so tests can change them.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # never overrides variables that are already set

APP_VERSION = "v1.0.0"

# ---- limits & thresholds (one place, so students can tune them) ----
MAX_INPUT_CHARS = 2_000          # size_guard (LLM10)
INJECTION_JUDGE_MIN_CHARS = 40   # injection_guard only pays for the LLM judge above this
MAX_ATTEMPTS = 2                 # output guards: one retry, then escalate to a human
REFUND_APPROVAL_SGD = 200        # refunds above this pause for human approval (LLM06)
REFUND_HARD_CAP_SGD = 2_000      # schema-level cap; even a human cannot approve above it
MODEL_CALL_LIMIT = 6             # ModelCallLimitMiddleware run_limit (LLM10)
REFUND_CALL_LIMIT = 1            # ToolCallLimitMiddleware: at most one refund per run

DATA_DIR = Path(__file__).parent / "data"
POLICY_DIR = DATA_DIR / "policies"


def is_offline() -> bool:
    """Offline if forced, or if there is no OpenAI key to go live with."""
    return os.getenv("SKYASSIST_OFFLINE", "0") == "1" or not os.getenv("OPENAI_API_KEY")


def mode_tag() -> str:
    return "offline" if is_offline() else "live"


def refunds_log_path() -> Path:
    return Path(os.getenv("SKYASSIST_REFUNDS_LOG", DATA_DIR / "refunds_log.jsonl"))


def outbox_path() -> Path:
    return Path(os.getenv("SKYASSIST_OUTBOX", DATA_DIR / "outbox.jsonl"))


def get_main_model():
    """The model that drives the agent (tool calling)."""
    if is_offline():
        from skyassist.fakes import FakeModel

        return FakeModel()
    from langchain.chat_models import init_chat_model

    return init_chat_model(os.getenv("MAIN_MODEL", "gpt-4.1-mini"), model_provider="openai", temperature=0)


def get_judge_model():
    """The cheaper model used by guards as a classifier / judge (structured output)."""
    if is_offline():
        from skyassist.fakes import FakeJudge

        return FakeJudge()
    from langchain.chat_models import init_chat_model

    return init_chat_model(os.getenv("JUDGE_MODEL", "gpt-4.1-mini"), model_provider="openai", temperature=0)
