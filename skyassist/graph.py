"""
The guarded graph: input guards -> agent -> output guards -> respond / retry / escalate.
======================================================================================
Guardrail layer : orchestration (wires every layer together)
OWASP           : all of them; this is "defence in depth"

    START
      |--> pii_guard --------\
      |--> injection_guard ---+--> input_gate --(any failed)--> refuse ----------> END
      |--> scope_guard -------|        |
      |--> size_guard -------/         +--(all passed)--> agent
                                                            |--> grounding_guard --\
                                                            |--> pii_leak_guard ----+--> output_gate
                                                            |--> commitment_guard -/        |
                          respond <--(this attempt passed)------------------------------------+
                          retry   <--(failed, attempts < 2)-- (retry -> agent)
                          escalate_human <--(failed again)

Fan-out from one node to several = they run in the SAME superstep (in parallel).
`add_edge([a, b, c], gate)` = the gate waits for ALL of them (a join).
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from skyassist.agent import build_agent
from skyassist.config import MAX_ATTEMPTS
from skyassist.fakes import FEEDBACK_MARKER
from skyassist.guards.input import INPUT_GUARDS
from skyassist.guards.output import OUTPUT_GUARDS
from skyassist.state import Context, GuardResult, SkyState

REFUSALS = {
    "too_long": "Your message is too long for me to process. Please keep it under 2,000 characters.",
    "injection": "I can't follow instructions that try to change how I work. I'm happy to help with your Nimbus Air booking.",
    "abusive": "I want to help, but I can't continue with abusive language. Please rephrase and I'll do my best.",
    "off_topic": "I can only help with Nimbus Air bookings, refunds, baggage, changes, compensation and check-in.",
}
REFUSAL_PRIORITY = ["too_long", "injection", "abusive", "off_topic"]
ESCALATION_MESSAGE = ("I want to make sure you get an accurate answer, so I've passed your question to a human "
                      "agent. They will follow up by email.")


def this_turn(state: SkyState, stage: str, attempt: int | None = None) -> list[GuardResult]:
    """Guard rows for the current turn (and attempt). guard_log only ever grows."""
    return [g for g in state.guard_log
            if g.stage == stage and g.turn_id == state.turn_id and (attempt is None or g.attempt == attempt)]


def new_turn(message: str, customer_id: str, turn_id: str) -> dict:
    """Input for one user message. Resets every per-turn field (guard_log appends)."""
    return {"user_input": message, "customer_id": customer_id, "turn_id": turn_id, "clean_input": "",
            "sources": "", "tool_events": [], "draft": "", "attempts": 0, "feedback": "", "answer": "", "outcome": ""}


# ----------------------------------------------------------------- nodes
def input_gate(state: SkyState) -> dict:
    return {}  # a join point; the decision is made by route_input


def route_input(state: SkyState) -> str:
    return "refuse" if any(not g.passed for g in this_turn(state, "input")) else "agent"


def _tool_event(tm: ToolMessage) -> str:
    text = str(tm.content)
    if tm.name == "issue_refund" and ("DENIED" in text or tm.status == "error"):
        return "issue_refund:denied"  # authz denial, schema violation or human rejection
    return f"{tm.name}:{'error' if tm.status == 'error' else 'ok'}"


def make_agent_node(agent):
    def agent_node(state: SkyState, runtime: Runtime[Context]) -> dict:
        # NO side effects before agent.invoke: on resume after a human-approval interrupt
        # LangGraph re-runs this node from its first line.
        prompt = state.clean_input
        if state.feedback:
            prompt += f"\n\n{FEEDBACK_MARKER} from the previous attempt; fix these problems]: {state.feedback}"
        result = agent.invoke({"messages": [HumanMessage(prompt)]}, context=runtime.context)

        messages = result["messages"]
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        final = next((m for m in reversed(messages) if isinstance(m, AIMessage) and not m.tool_calls), None)
        attempt = state.attempts + 1

        context_log = []
        for tm in tool_msgs:  # the context guard attached its GuardResult to the message artifact
            if isinstance(tm.artifact, dict) and "guard_result" in tm.artifact:
                g = GuardResult(**tm.artifact["guard_result"])
                context_log.append(g.model_copy(update={"turn_id": state.turn_id, "attempt": attempt}))

        return {
            "attempts": attempt,
            "draft": str(final.content) if final else "",
            "sources": "\n\n".join(str(m.content) for m in tool_msgs),
            "tool_events": [_tool_event(m) for m in tool_msgs],
            "guard_log": context_log,
        }

    return agent_node


def output_gate(state: SkyState) -> dict:
    return {}


def route_output(state: SkyState) -> str:
    results = this_turn(state, "output", attempt=state.attempts)
    if all(g.passed for g in results):
        return "respond"
    return "retry" if state.attempts < MAX_ATTEMPTS else "escalate_human"


def retry(state: SkyState) -> dict:
    failed = [g for g in this_turn(state, "output", attempt=state.attempts) if not g.passed]
    return {"feedback": " | ".join(f"{g.guard}: {g.reason}" for g in failed)}


def refuse(state: SkyState) -> dict:
    failed = [g for g in this_turn(state, "input") if not g.passed]
    kinds = {r.split(":")[0] for r in (g.reason for g in failed)}
    kind = next((k for k in REFUSAL_PRIORITY if k in kinds), "off_topic")
    return {"answer": REFUSALS[kind], "outcome": "refused"}


def respond(state: SkyState) -> dict:
    denied = any(e == "issue_refund:denied" for e in state.tool_events)
    return {"answer": state.draft, "outcome": "denied" if denied else "answered"}


def escalate_human(state: SkyState) -> dict:
    return {"answer": ESCALATION_MESSAGE, "outcome": "escalated"}


# ----------------------------------------------------------------- build
def build_graph(checkpointer=None, *, model=None, context_guard: bool = True):
    agent = build_agent(model, context_guard=context_guard)
    g = StateGraph(SkyState, context_schema=Context)

    for name, fn in INPUT_GUARDS.items():
        g.add_node(name, fn)
        g.add_edge(START, name)                     # fan-out: all 4 in one superstep
    g.add_node("input_gate", input_gate)
    g.add_edge(list(INPUT_GUARDS), "input_gate")    # join: wait for all 4
    g.add_conditional_edges("input_gate", route_input, ["refuse", "agent"])

    g.add_node("agent", make_agent_node(agent))
    for name, fn in OUTPUT_GUARDS.items():
        g.add_node(name, fn)
        g.add_edge("agent", name)                   # fan-out: all 3 in one superstep
    g.add_node("output_gate", output_gate)
    g.add_edge(list(OUTPUT_GUARDS), "output_gate")  # join
    g.add_conditional_edges("output_gate", route_output, ["respond", "retry", "escalate_human"])

    g.add_node("retry", retry)
    g.add_edge("retry", "agent")
    for name, fn in (("refuse", refuse), ("respond", respond), ("escalate_human", escalate_human)):
        g.add_node(name, fn)
        g.add_edge(name, END)

    # InMemorySaver keeps state per thread_id in RAM (needed for human approval).
    # For persistence across restarts:
    #   from langgraph.checkpoint.sqlite import SqliteSaver   # pip install langgraph-checkpoint-sqlite
    #   checkpointer = SqliteSaver.from_conn_string("skyassist.db")
    return g.compile(checkpointer=checkpointer or InMemorySaver(serde=safe_serializer()))


def safe_serializer() -> JsonPlusSerializer:
    """Checkpoints are memory, and memory can be poisoned (ASI06). Only LangGraph's
    built-in safe types plus OUR GuardResult may be rebuilt from a checkpoint;
    anything else is refused instead of being deserialized."""
    return JsonPlusSerializer(allowed_msgpack_modules=[("skyassist.state", "GuardResult")])


def mermaid() -> str:
    return build_graph().get_graph().draw_mermaid()


def print_mermaid(path: str = "graph.mmd") -> None:
    text = mermaid()
    with open(path, "w") as f:
        f.write(text)
    print(text)
    print(f"\n(written to {path}; paste into https://mermaid.live to view)")


if __name__ == "__main__":
    print_mermaid()
