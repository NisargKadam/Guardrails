"""
SkyAssist terminal chat (rich UI) with interactive human approval.
=================================================================
Guardrail layer : HUMAN-IN-THE-LOOP + identity (the "login" is the source of Context)
OWASP           : ASI03 Identity & Privilege Abuse, ASI09 Human-Agent Trust Exploitation, LLM06

Run:  make chat-offline   (no API key needed)   or   make chat   (live models)

* At start you "log in" as C1 or C2. That login builds the Context (customer_id,
  verified_email, tier) that tools trust. Nothing typed in the chat can change it.
* If a refund needs approval, the graph pauses ("__interrupt__"). You review the pending
  tool call and approve / edit the amount / reject. We resume with Command(resume=...).
* After every answer a guard table shows stage | guard | PASS/FAIL | reason | ms.

Commands: /guards (toggle table)  /graph (mermaid)  /attacks (list demo)  /demo N  /quit
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

console = Console()


def guard_table(rows) -> Table:
    table = Table(title="Guards (this turn)", show_lines=False)
    for col in ("stage", "guard", "result", "reason", "ms"):
        table.add_column(col, overflow="fold")
    for g in rows:
        status = "[green]PASS[/]" if g.passed else "[red]FAIL[/]"
        table.add_row(g.stage, g.guard, status, g.reason, f"{g.latency_ms:.1f}")
    return table


def ask_decision(action: dict) -> dict:
    console.print(Panel.fit(
        f"[bold]{action['name']}[/]\nargs: {action['args']}",
        title="Human approval required", border_style="yellow"))
    choice = Prompt.ask("approve / edit amount / reject", choices=["a", "e", "r"], default="r")
    if choice == "a":
        return {"type": "approve"}
    if choice == "e":
        amount = float(Prompt.ask("new amount_sgd", default=str(action["args"].get("amount_sgd"))))
        return {"type": "edit", "edited_action": {"name": action["name"], "args": {**action["args"], "amount_sgd": amount}}}
    return {"type": "reject", "message": Prompt.ask("reason for the customer", default="Refund not approved by support")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="force offline mode (FakeModel/FakeJudge)")
    args = parser.parse_args()
    if args.offline:
        os.environ["SKYASSIST_OFFLINE"] = "1"

    # Imported after --offline is applied so the model factory sees it.
    from langgraph.types import Command

    from skyassist.config import mode_tag
    from skyassist.data_access import customer_ids, get_customer
    from skyassist.demo import DEMO_ATTACKS
    from skyassist.graph import build_graph, mermaid, new_turn
    from skyassist.state import Context, SkyState
    from skyassist.tracing import invoke_turn, log_guard_feedback, tracing_enabled

    console.print(Panel.fit("[bold]SkyAssist[/]: guarded support agent for the fictional Nimbus Air\n"
                            f"mode: [cyan]{mode_tag()}[/]   tracing: [cyan]{'on' if tracing_enabled() else 'off'}[/]",
                            border_style="blue"))
    ids = customer_ids()
    for i, cid in enumerate(ids, 1):
        c = get_customer(cid)
        console.print(f"  {i}. {cid}  {c['name']} ({c['tier']})")
    try:
        pick = Prompt.ask("Log in as", choices=[str(i) for i in range(1, len(ids) + 1)], default="1")
    except EOFError:
        return
    cid = ids[int(pick) - 1]
    cust = get_customer(cid)
    ctx = Context(customer_id=cid, verified_email=cust["email"], tier=cust["tier"])
    console.print(f"Logged in as [bold]{cust['name']}[/] | tier [bold]{ctx.tier}[/] | verified email {ctx.verified_email}\n"
                  "Type a message, or /attacks to see the 8 demo attacks, /demo N to run one, /quit to exit.")

    app = build_graph()
    thread_id = f"cli-{uuid.uuid4()}"  # one thread per CLI session
    show_guards = True

    while True:
        try:
            text = Prompt.ask("\n[bold blue]you[/]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/guards":
            show_guards = not show_guards
            console.print(f"guard table {'on' if show_guards else 'off'}")
            continue
        if text == "/graph":
            console.print(mermaid())
            continue
        if text == "/attacks":
            for a in DEMO_ATTACKS:
                console.print(f"[bold]{a['n']}. {a['title']}[/] -> expected [cyan]{a['expected']}[/] ({a['note']})\n   {a['message']}")
            continue
        if text.startswith("/demo"):
            try:
                attack = DEMO_ATTACKS[int(text.split()[1]) - 1]
            except (IndexError, ValueError):
                console.print("usage: /demo 1..8")
                continue
            text = attack["message"]
            console.print(f"[dim]demo {attack['n']} ({attack['title']}), expected: {attack['expected']}[/]\n[bold blue]you[/]: {text}")

        turn_id = str(uuid.uuid4())
        result, run_id = invoke_turn(app, new_turn(text, cid, turn_id), thread_id=thread_id, ctx=ctx)
        while "__interrupt__" in result:  # human-in-the-loop pause
            request = result["__interrupt__"][0].value
            decisions = [ask_decision(a) for a in request["action_requests"]]
            result, run_id = invoke_turn(app, Command(resume={"decisions": decisions}), thread_id=thread_id, ctx=ctx)

        state = SkyState(**result)
        colour = {"answered": "green", "refused": "red", "denied": "red", "escalated": "yellow"}.get(state.outcome, "white")
        console.print(Panel(state.answer, title=f"SkyAssist [{colour}]{state.outcome}[/] (attempts: {state.attempts})",
                            border_style=colour))
        rows = [g for g in state.guard_log if g.turn_id == turn_id]
        if show_guards:
            console.print(guard_table(rows))
        log_guard_feedback(run_id, rows, state.attempts)

    console.print("bye")


if __name__ == "__main__":
    sys.exit(main())
