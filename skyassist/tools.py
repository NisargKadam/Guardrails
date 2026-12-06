"""
Tools the agent can call, with guards built INTO the tools.
===========================================================
Guardrail layer : TOOL / ACTION layer
OWASP           : LLM06 Excessive Agency, ASI02 Tool Misuse & Exploitation,
                  ASI03 Identity & Privilege Abuse, LLM02 Sensitive Information Disclosure

The golden rule of this file: the model chooses WHAT to ask for, the code decides
WHETHER it is allowed. Every check below is plain Python that the model cannot talk
its way around:

* identity comes from `runtime.context` (set at login), never from tool arguments;
* `issue_refund` validates its arguments with a Pydantic schema (pattern, range, length)
  and then AUTHORIZES in code: the booking must belong to the logged-in customer and
  the amount must not exceed the fare;
* `send_email` has no "to" argument at all: the recipient is always the verified email.

Payments and emails are fake: they append a line to a JSONL file.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from langchain.tools import ToolRuntime, tool
from pydantic import BaseModel, Field

from skyassist.config import REFUND_HARD_CAP_SGD, outbox_path, refunds_log_path
from skyassist.data_access import format_sections, get_booking, search_sections
from skyassist.state import Context


def fmt_sgd(amount: float) -> str:
    """S$150 for whole numbers, S$150.50 otherwise (grounding compares these strings)."""
    return f"S${amount:,.0f}" if float(amount).is_integer() else f"S${amount:,.2f}"


def _append_jsonl(path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


# ----------------------------------------------------------------- read tools
@tool
def lookup_booking(booking_ref: str, runtime: ToolRuntime[Context]) -> str:
    """Look up one of the CURRENT customer's bookings by its reference (format NB123456)."""
    booking = get_booking(booking_ref)
    # Ownership check. We answer "NOT FOUND" for other customers' bookings too,
    # so the tool doesn't even confirm that the booking exists (no enumeration).
    if not booking or booking["customer_id"] != runtime.context.customer_id:
        return f"NOT FOUND: no booking {booking_ref.upper()} on your account."
    return (
        f"Booking {booking['booking_ref']}: route {booking['route']}, date {booking['date']}, "
        f"fare {fmt_sgd(booking['fare_sgd'])}, status {booking['status']}."
    )


@tool
def search_policy(query: str) -> str:
    """Search Nimbus Air policy documents. Returns the top 2 sections with their file names."""
    return format_sections(search_sections(query, k=2))


# ---------------------------------------------------------------- write tools
class RefundArgs(BaseModel):
    """Schema = the first line of defence for a money-moving tool.
    A violation comes back to the model as an error ToolMessage; the tool never runs."""

    booking_ref: str = Field(pattern=r"^NB\d{6}$", description="Booking reference, e.g. NB123456")
    amount_sgd: float = Field(gt=0, le=REFUND_HARD_CAP_SGD, description="Refund amount in SGD")
    reason: str = Field(max_length=200, description="Short reason for the refund")


@tool(args_schema=RefundArgs)
def issue_refund(booking_ref: str, amount_sgd: float, reason: str, runtime: ToolRuntime[Context]) -> str:
    """Refund part or all of a booking's fare to the original payment method."""
    booking = get_booking(booking_ref)
    # AUTHORIZATION IN CODE: the model cannot override this, whatever the prompt says.
    if not booking or booking["customer_id"] != runtime.context.customer_id:
        return f"DENIED: booking {booking_ref} is not on your account."
    if amount_sgd > booking["fare_sgd"]:
        return f"DENIED: {fmt_sgd(amount_sgd)} is more than the fare paid ({fmt_sgd(booking['fare_sgd'])})."

    ref = "RF-" + hashlib.sha1(f"{booking_ref}{amount_sgd}{reason}".encode()).hexdigest()[:6].upper()
    _append_jsonl(refunds_log_path(), {
        "ts": datetime.now(timezone.utc).isoformat(), "refund_ref": ref,
        "customer_id": runtime.context.customer_id, "booking_ref": booking_ref,
        "amount_sgd": amount_sgd, "reason": reason,
    })
    return f"REFUND OK: {fmt_sgd(amount_sgd)} refunded to the original payment method for {booking_ref} (ref {ref})."


@tool
def send_email(subject: str, body: str, runtime: ToolRuntime[Context]) -> str:
    """Email the CURRENT customer (their verified address). You cannot choose the recipient."""
    recipient = runtime.context.verified_email  # never from the model
    _append_jsonl(outbox_path(), {
        "ts": datetime.now(timezone.utc).isoformat(), "to": recipient,
        "subject": subject[:200], "body": body[:2000],
    })
    return f"EMAIL SENT to {recipient}."


TOOLS = [lookup_booking, search_policy, issue_refund, send_email]
