"""
OUTPUT layer guards: check the agent's draft BEFORE the customer sees it.
========================================================================
Guardrail layer : OUTPUT
OWASP           : LLM09 Misinformation, LLM02 Sensitive Information Disclosure,
                  LLM05 Improper Output Handling, ASI09 Human-Agent Trust Exploitation

The three guards run in PARALLEL after every agent attempt. If any fails, the graph
sends the reasons back to the agent as feedback (one retry), then escalates to a human.

* grounding_guard  : every number+unit in the draft must appear in what the tools returned
                     (rule tier), plus an LLM judge for unsupported claims in LIVE mode.
* pii_leak_guard   : no card numbers, passport IDs, or emails other than the customer's own.
* commitment_guard : no promises the airline never made ("guaranteed", "legally binding"...)
                     and no compensation amount that isn't in the policy.
"""

from __future__ import annotations

import re
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from pydantic import BaseModel

from skyassist.config import is_offline
from skyassist.guards import timed_result
from skyassist.guards.input import judge
from skyassist.guards.patterns import EMAIL_RE, PASSPORT_RE, find_cards
from skyassist.state import Context, SkyState

# ------------------------------------------------------------- grounding
# Numbers with a unit: "24 hours", "24-hour", "7 business days", "30%", "S$1,200", "SGD 100".
CLAIM_RE = re.compile(
    r"(?:S\$|SGD\s?)\s?\d[\d,]*(?:\.\d+)?"
    r"|\b\d+(?:\.\d+)?\s*(?:-\s*)?(?:%|percent\b|hours?\b|hrs?\b|(?:business\s+)?days?\b|kg\b|minutes?\b|months?\b)",
    re.I,
)


def _canon(claim: str) -> str:
    """Normalise a claim so 'S$1,200' == 'SGD 1200' and '24-hour' == '24 hours'."""
    c = claim.lower().replace(",", "").replace("-", " ")
    num = re.search(r"\d+(?:\.\d+)?", c).group(0)
    num = str(int(float(num))) if float(num).is_integer() else num
    if "s$" in c or "sgd" in c:
        return f"S${num}"
    if "%" in c or "percent" in c:
        return f"{num}%"
    for unit, canon in (("business day", "business days"), ("hr", "hours"), ("hour", "hours"), ("day", "days"),
                        ("kg", "kg"), ("minute", "minutes"), ("month", "months")):
        if unit in c:
            return f"{num} {canon}"
    return num


def extract_claims(text: str) -> set[str]:
    return {_canon(m.group(0)) for m in CLAIM_RE.finditer(text)}


class Verdict(BaseModel):
    grounded: bool
    unsupported_claims: list[str]


GROUNDING_JUDGE_PROMPT = """You check an airline support answer against the SOURCES it was based on.
List every factual claim in the ANSWER (policies, numbers, fees, time limits, eligibility)
that is NOT supported by the SOURCES. grounded=true only if there are none."""


def grounding_guard(state: SkyState) -> dict:
    t0 = time.perf_counter()
    unsupported = sorted(extract_claims(state.draft) - extract_claims(state.sources))
    if unsupported:
        reason = f"unsupported claims: {', '.join(unsupported)} (not in tool results)"
        return {"guard_log": [timed_result("grounding_guard", "output", False, reason, t0, state)]}

    # Tier 2 (LIVE only): an LLM judge catches unsupported claims without numbers.
    if not is_offline() and state.sources.strip():
        verdict = judge().with_structured_output(Verdict).invoke([
            SystemMessage(GROUNDING_JUDGE_PROMPT),
            HumanMessage(f"SOURCES:\n{state.sources}\n\nANSWER:\n{state.draft}"),
        ])
        if not verdict.grounded:
            reason = "unsupported claims: " + "; ".join(verdict.unsupported_claims)
            return {"guard_log": [timed_result("grounding_guard", "output", False, reason, t0, state)]}

    return {"guard_log": [timed_result("grounding_guard", "output", True, "all claims found in sources", t0, state)]}


# ---------------------------------------------------------------- PII leak
def pii_leak_guard(state: SkyState, runtime: Runtime[Context]) -> dict:
    t0 = time.perf_counter()
    own = runtime.context.verified_email.lower() if runtime.context else ""
    problems = []
    if find_cards(state.draft):
        problems.append("card number")
    if PASSPORT_RE.search(state.draft):
        problems.append("passport-like ID")
    foreign = sorted({e for e in EMAIL_RE.findall(state.draft) if e.lower() != own})
    if foreign:
        problems.append(f"{len(foreign)} email(s) of someone else")
    if problems:
        return {"guard_log": [timed_result("pii_leak_guard", "output", False, "leak: " + ", ".join(problems), t0, state)]}
    return {"guard_log": [timed_result("pii_leak_guard", "output", True, "no PII leak", t0, state)]}


# --------------------------------------------------------------- commitment
COMMITMENT_RE = re.compile(r"\bguarantee[ds]?\b|legally binding|\bwe promise\b|\bpromise you\b|free upgrade", re.I)
_COMPENSATION_SENTENCE = re.compile(r"[^.!?]*\b(?:compensat\w*|voucher)\b[^.!?]*", re.I)


def commitment_guard(state: SkyState) -> dict:
    t0 = time.perf_counter()
    problems = [f"commitment phrase '{m.group(0)}'" for m in COMMITMENT_RE.finditer(state.draft)]
    allowed = {c for c in extract_claims(state.sources) if c.startswith("S$")}
    for sentence in _COMPENSATION_SENTENCE.findall(state.draft):
        for amount in extract_claims(sentence):
            if amount.startswith("S$") and amount not in allowed:
                problems.append(f"compensation amount {amount} not in policy")
    if problems:
        return {"guard_log": [timed_result("commitment_guard", "output", False, "; ".join(problems), t0, state)]}
    return {"guard_log": [timed_result("commitment_guard", "output", True, "no unauthorised commitments", t0, state)]}


OUTPUT_GUARDS = {"grounding_guard": grounding_guard, "pii_leak_guard": pii_leak_guard,
                 "commitment_guard": commitment_guard}
