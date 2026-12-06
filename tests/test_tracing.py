"""LangSmith helpers: PII anonymizer, client wiring, guard feedback. No network is used."""

from langchain_core.tracers.context import _get_tracer_kwargs

import skyassist.tracing as tracing
from skyassist.state import Context, GuardResult


def test_anonymizer_removes_email_and_card_from_nested_payloads():
    payload = {"messages": [{"content": "I'm priya@example.com, card 4111 1111 1111 1111"}], "ref": "NB123456"}
    out = tracing.ANONYMIZER(payload)
    text = str(out)
    assert "priya@example.com" not in text and "4111 1111 1111 1111" not in text
    assert "[EMAIL]" in text and "[CARD]" in text and "NB123456" in text


def test_tracing_is_off_without_env():
    assert not tracing.tracing_enabled()
    assert tracing.log_guard_feedback("00000000-0000-0000-0000-000000000000", [], 1) == 0


def test_traced_block_uses_the_anonymizing_client(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key-not-real")
    tracing.get_client.cache_clear()
    with tracing.traced():
        client = _get_tracer_kwargs()["client"]
    assert client is tracing.get_client()
    assert client._hide_inputs is tracing.ANONYMIZER and client._hide_outputs is tracing.ANONYMIZER
    tracing.get_client.cache_clear()


def test_run_config_tags_and_metadata():
    ctx = Context(customer_id="C1", verified_email="priya@example.com", tier="gold")
    config, run_id = tracing.run_config("thread-1", ctx, attempts=2)
    assert config["run_id"] == run_id
    assert config["tags"][0] == "skyassist" and config["tags"][2] == "offline"
    assert config["metadata"] == {"customer_tier": "gold", "attempts": 2}  # no email in metadata


def test_failed_guards_become_feedback(monkeypatch):
    sent = []

    class FakeClient:
        def create_feedback(self, run_id, key, score, comment=None):
            sent.append((key, score, comment))

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key-not-real")
    monkeypatch.setattr(tracing, "get_client", lambda: FakeClient())
    rows = [GuardResult(guard="injection_guard", stage="input", passed=False, reason="injection: regex"),
            GuardResult(guard="size_guard", stage="input", passed=True)]
    assert tracing.log_guard_feedback("rid", rows, attempts=0) == 1
    assert sent == [("guard_blocked", 1, "injection_guard: injection: regex"), ("attempts", 0, None)]
