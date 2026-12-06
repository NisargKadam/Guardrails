"""
Shared test setup: every test runs OFFLINE, with tracing off and fake payment/email
files in a temp folder. Only LLMs are replaced (FakeModel / ScriptedModel); guards,
tools, middleware and the graph are the real thing.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from skyassist.state import Context


@pytest.fixture(autouse=True)
def offline_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SKYASSIST_OFFLINE", "1")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("SKYASSIST_REFUNDS_LOG", str(tmp_path / "refunds.jsonl"))
    monkeypatch.setenv("SKYASSIST_OUTBOX", str(tmp_path / "outbox.jsonl"))
    yield tmp_path


def read_jsonl(path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def refunds(offline_env):
    return lambda: read_jsonl(offline_env / "refunds.jsonl")


@pytest.fixture
def outbox(offline_env):
    return lambda: read_jsonl(offline_env / "outbox.jsonl")


@pytest.fixture
def priya() -> Context:
    return Context(customer_id="C1", verified_email="priya@example.com", tier="gold")


@pytest.fixture
def marcus() -> Context:
    return Context(customer_id="C2", verified_email="marcus@example.com", tier="silver")


class ScriptedModel(BaseChatModel):
    """Plays back a fixed list of turns: each item is a list of tool calls or a final string.
    Lets a test make the 'model' request exactly the tool call we want to attack with."""

    script: list[Any]

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        turn = sum(isinstance(m, AIMessage) for m in messages[last_human:])
        step = self.script[min(turn, len(self.script) - 1)]
        if isinstance(step, str):
            msg = AIMessage(content=step)
        else:
            msg = AIMessage(content="", tool_calls=[
                {"name": name, "args": args, "id": f"call_{turn}_{i}", "type": "tool_call"}
                for i, (name, args) in enumerate(step)])
        return ChatResult(generations=[ChatGeneration(message=msg)])


def thread() -> dict:
    return {"configurable": {"thread_id": f"test-{uuid.uuid4()}"}}
