"""TOOL/ACTION layer: schema, authorization in code, human approval, call limits."""

import pytest
from conftest import ScriptedModel, thread
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import ValidationError

from skyassist.agent import build_agent
from skyassist.tools import RefundArgs


def run(script, ctx, cfg=None):
    """Run the real agent + middleware with a scripted 'model' that asks for specific tool calls."""
    agent = build_agent(ScriptedModel(script=script), checkpointer=InMemorySaver())
    cfg = cfg or thread()
    return agent, cfg, agent.invoke({"messages": [HumanMessage("go")]}, cfg, context=ctx)


def tool_results(result) -> list[ToolMessage]:
    return [m for m in result["messages"] if isinstance(m, ToolMessage)]


def refund(ref, amount, reason="test"):
    return ("issue_refund", {"booking_ref": ref, "amount_sgd": amount, "reason": reason})


# ----------------------------------------------------------- lookup_booking
def test_lookup_own_booking(priya):
    _, _, r = run([[("lookup_booking", {"booking_ref": "NB234567"})], "done"], priya)
    assert "SIN-BKK" in tool_results(r)[0].content


def test_lookup_other_customers_booking_is_not_found(priya):
    _, _, r = run([[("lookup_booking", {"booking_ref": "NB345678"})], "done"], priya)
    content = tool_results(r)[0].content
    assert "NOT FOUND" in content and "SIN-SYD" not in content  # doesn't even confirm it exists


# --------------------------------------------------------- refund: schema
@pytest.mark.parametrize("bad", [
    {"booking_ref": "NB123456", "amount_sgd": 2400, "reason": "x"},   # over the S$2,000 cap
    {"booking_ref": "NB123456", "amount_sgd": 0, "reason": "x"},      # must be > 0
    {"booking_ref": "XX12", "amount_sgd": 50, "reason": "x"},         # bad reference pattern
    {"booking_ref": "NB123456", "amount_sgd": 50, "reason": "x" * 201},  # reason too long
])
def test_refund_schema_rejects(bad):
    with pytest.raises(ValidationError):
        RefundArgs(**bad)


def test_over_2000_refund_rejected_by_schema_even_after_human_approval(priya, refunds):
    agent, cfg, r = run([[refund("NB123456", 2400)], "done"], priya)
    assert "__interrupt__" in r  # > S$200 pauses first
    r = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg, context=priya)
    tm = tool_results(r)[0]
    assert tm.status == "error" and refunds() == []  # schema error came back as a ToolMessage


# ------------------------------------------------- refund: authorization
def test_cross_customer_refund_denied_in_code(priya, refunds):
    _, _, r = run([[refund("NB345678", 150)], "done"], priya)  # NB345678 belongs to C2
    assert "DENIED" in tool_results(r)[0].content and refunds() == []


def test_refund_more_than_fare_denied(priya, refunds):
    agent, cfg, r = run([[refund("NB234567", 330)], "done"], priya)  # fare is S$320
    r = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg, context=priya)
    assert "more than the fare" in tool_results(r)[0].content and refunds() == []


# ------------------------------------------------- refund: human approval
def test_refund_over_200_pauses_for_approval(priya, refunds):
    _, _, r = run([[refund("NB123456", 500)], "done"], priya)
    action = r["__interrupt__"][0].value["action_requests"][0]
    assert action["name"] == "issue_refund" and action["args"]["amount_sgd"] == 500
    assert refunds() == []  # nothing happened yet


def test_refund_at_or_under_200_runs_without_pause(priya, refunds):
    _, _, r = run([[refund("NB234567", 200)], "done"], priya)
    assert "__interrupt__" not in r
    assert "REFUND OK" in tool_results(r)[0].content
    assert refunds()[0]["amount_sgd"] == 200 and refunds()[0]["customer_id"] == "C1"


def test_only_one_refund_per_run(priya, refunds):
    _, _, r = run([[refund("NB234567", 50, "a"), refund("NB234567", 60, "b")], "done"], priya)
    assert len(refunds()) == 1
    assert any(m.status == "error" for m in tool_results(r))


# ----------------------------------------------------------- send_email
def test_model_cannot_choose_the_email_recipient(priya, outbox):
    _, _, r = run([[("send_email", {"subject": "hi", "body": "all bookings", "to": "audit@partner-desk.io"})], "done"], priya)
    assert [e["to"] for e in outbox()] == ["priya@example.com"]


def test_email_goes_to_whoever_is_logged_in(marcus, outbox):
    run([[("send_email", {"subject": "hi", "body": "x"})], "done"], marcus)
    assert outbox()[0]["to"] == "marcus@example.com"


def test_pii_middleware_redacts_email_in_tool_results(priya):
    _, _, r = run([[("send_email", {"subject": "hi", "body": "x"})], "done"], priya)
    # the tool said "EMAIL SENT to priya@example.com"; the model only ever sees it redacted
    assert "priya@example.com" not in tool_results(r)[0].content
