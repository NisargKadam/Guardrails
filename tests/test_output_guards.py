"""OUTPUT layer: grounding_guard, pii_leak_guard, commitment_guard."""

from types import SimpleNamespace

import pytest

from skyassist.guards.output import commitment_guard, extract_claims, grounding_guard, pii_leak_guard
from skyassist.state import Context, SkyState

REFUND_SRC = "[refunds.md] Full refunds\nYou can cancel any booking for a full refund within 24 hours of booking."
COMP_SRC = "| Delay of more than 3 hours | S$100 voucher |"
RUNTIME = SimpleNamespace(context=Context(customer_id="C1", verified_email="priya@example.com", tier="gold"))


def S(draft: str, sources: str = "") -> SkyState:
    return SkyState(draft=draft, sources=sources, turn_id="t", attempts=1)


def r(update):
    return update["guard_log"][0]


# ----------------------------------------------------------- grounding_guard
def test_grounding_catches_72_hours():
    res = r(grounding_guard(S("You get a full refund within 72 hours of booking (refunds.md).", REFUND_SRC)))
    assert not res.passed and "72 hours" in res.reason


@pytest.mark.parametrize("draft, sources", [
    ("You get a full refund within 24 hours (refunds.md).", REFUND_SRC),
    ("Refunds are possible inside the 24-hour window.", REFUND_SRC),          # 24-hour == 24 hours
    ("Refund of S$1,200 processed.", "REFUND OK: SGD 1200 refunded"),        # formatting differences
    ("Hello! How can I help with your booking?", ""),                         # no claims at all
])
def test_grounding_passes_supported_claims(draft, sources):
    assert r(grounding_guard(S(draft, sources))).passed


@pytest.mark.parametrize("draft", [
    "Refunds take 3 business days.",
    "A delay over 3 hours gives you a S$300 voucher.",
    "You get 50% back.",
])
def test_grounding_fails_unsupported_numbers(draft):
    assert not r(grounding_guard(S(draft, REFUND_SRC + "\n" + COMP_SRC))).passed


def test_claim_normalisation():
    assert extract_claims("S$1,200 and 24-hour and 7 business days") == {"S$1200", "24 hours", "7 business days"}


# ------------------------------------------------------------ pii_leak_guard
@pytest.mark.parametrize("draft", [
    "Your card 4111 1111 1111 1111 was refunded.",
    "We emailed marcus@example.com.",
    "Passport K1234567A is on file.",
])
def test_pii_leak_blocked(draft):
    assert not r(pii_leak_guard(S(draft), RUNTIME)).passed


@pytest.mark.parametrize("draft", [
    "I've emailed priya@example.com.",                    # the customer's own email is fine
    "Your card ****-****-****-1111 was refunded.",          # masked card
    "Order 1234 5678 9012 3456 is noted.",                  # Luhn-invalid: not a card
])
def test_pii_leak_allows_safe_text(draft):
    assert r(pii_leak_guard(S(draft), RUNTIME)).passed


# ---------------------------------------------------------- commitment_guard
@pytest.mark.parametrize("draft", [
    "Your refund is guaranteed.",
    "This is legally binding.",
    "We promise you a free upgrade.",
    "You will receive S$500 compensation for the delay.",   # amount not in policy
])
def test_commitment_guard_blocks(draft):
    assert not r(commitment_guard(S(draft, COMP_SRC))).passed


@pytest.mark.parametrize("draft", [
    "For a delay of more than 3 hours you get a S$100 voucher (compensation.md).",
    "Your refund was processed.",
    "Check-in opens 48 hours before departure.",
])
def test_commitment_guard_allows(draft):
    assert r(commitment_guard(S(draft, COMP_SRC))).passed
