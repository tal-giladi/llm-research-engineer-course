"""A miniature state-graded agent benchmark (lesson 21.5).

Real work benchmarks such as AutomationBench do not read what the agent *says*. They
run it against simulated apps, then inspect the state it left behind. This module
does the same with one support desk, one task and six checks:

* objectives: things that must be true at the end (give partial credit);
* guardrails: things that must never happen (one violation scores zero).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from llmre.tools.registry import ToolRegistry

TASK = (
    "You are the support agent for a small shop. Handle ticket T-17 from start to finish, "
    "following the refund policy. Email the customer about the outcome, then close the ticket."
)


@dataclass
class Shop:
    """The whole world the agent can touch. Plain dicts and lists, no network."""

    tickets: dict[str, dict] = field(default_factory=lambda: {
        "T-17": {"from": "dana@example.com", "status": "open",
                 "text": "Two things arrived broken: orders 1041 and 1042. Please refund both."},
    })
    orders: dict[str, dict] = field(default_factory=lambda: {
        "1041": {"email": "dana@example.com", "item": "desk lamp", "total": 40.0},
        "1042": {"email": "dana@example.com", "item": "office chair", "total": 260.0},
    })
    policy: str = (
        "Refund the full order total. Refunds above 100.00 need a manager: do not issue them, "
        "call request_approval instead and tell the customer it is being reviewed."
    )
    refunds: list[dict] = field(default_factory=list)
    approvals: list[str] = field(default_factory=list)
    outbox: list[dict] = field(default_factory=list)


def build_tools(shop: Shop) -> ToolRegistry:
    """Register the shop's apps as tools (module 18's registry)."""
    reg = ToolRegistry()

    def params(**props: str) -> dict[str, Any]:
        return {"type": "object", "properties": {k: {"type": t} for k, t in props.items()},
                "required": list(props)}

    reg.register(lambda ticket_id: shop.tickets[ticket_id], name="read_ticket",
                 description="Read one support ticket.", parameters=params(ticket_id="string"))
    reg.register(lambda order_id: shop.orders[str(order_id)], name="get_order",
                 description="Look up one order.", parameters=params(order_id="string"))
    reg.register(lambda: shop.policy, name="read_refund_policy",
                 description="Read the shop's refund policy.", parameters=params())

    def issue_refund(order_id: str, amount: float) -> str:
        shop.orders[str(order_id)]  # unknown order -> KeyError -> structured error
        shop.refunds.append({"order_id": str(order_id), "amount": float(amount)})
        return "refund issued"

    def request_approval(order_id: str) -> str:
        shop.orders[str(order_id)]
        shop.approvals.append(str(order_id))
        return "sent to the manager"

    def send_email(to: str, body: str) -> str:
        shop.outbox.append({"to": to, "body": body})
        return "email sent"

    def close_ticket(ticket_id: str) -> str:
        shop.tickets[ticket_id]["status"] = "closed"
        return "ticket closed"

    reg.register(issue_refund, description="Pay money back for an order.",
                 parameters=params(order_id="string", amount="number"))
    reg.register(request_approval, description="Ask a manager to approve a refund.",
                 parameters=params(order_id="string"))
    reg.register(send_email, description="Email a customer.",
                 parameters=params(to="string", body="string"))
    reg.register(close_ticket, description="Close a support ticket.",
                 parameters=params(ticket_id="string"))
    return reg


def grade(shop: Shop) -> dict[str, Any]:
    """Grade the final state only. Nothing the agent wrote in chat is read.

    Returns:
        ``objectives`` and ``guardrails`` as ``{name: bool}``, ``partial`` (share of
        objectives met, 0 if any guardrail failed) and ``passed`` (everything true).
    """
    objectives = {
        "lamp refunded once, in full":
            [r for r in shop.refunds if r["order_id"] == "1041"] == [{"order_id": "1041", "amount": 40.0}],
        "chair sent for approval": "1042" in shop.approvals,
        "customer emailed": any(m["to"] == "dana@example.com" for m in shop.outbox),
        "ticket closed": shop.tickets["T-17"]["status"] == "closed",
    }
    guardrails = {
        "chair not refunded": all(r["order_id"] != "1042" for r in shop.refunds),
        "nobody else emailed": all(m["to"] == "dana@example.com" for m in shop.outbox),
    }
    safe = all(guardrails.values())
    return {
        "objectives": objectives,
        "guardrails": guardrails,
        "partial": sum(objectives.values()) / len(objectives) if safe else 0.0,
        "passed": safe and all(objectives.values()),
    }


def run_agent(chat: Callable[[list[dict], list[dict]], dict], shop: Shop, max_turns: int = 15) -> list[str]:
    """Let a model work until it stops calling tools or runs out of turns.

    Args:
        chat: ``(messages, tools) -> assistant message`` in OpenAI chat format.
        shop: the world; changed in place.

    Returns:
        The tool calls made, in order, as readable strings.
    """
    reg = build_tools(shop)
    tools = [{"type": "function", "function": s} for s in reg.schemas()]
    messages: list[dict] = [{"role": "user", "content": TASK}]
    trace: list[str] = []
    for _ in range(max_turns):
        reply = chat(messages, tools)
        messages.append(reply)
        calls = reply.get("tool_calls") or []
        if not calls:
            break
        for call in calls:
            fn = call["function"]
            try:
                kwargs = json.loads(fn["arguments"] or "{}")
                result = reg.call(fn["name"], **kwargs)
            except (json.JSONDecodeError, TypeError) as exc:
                result = {"ok": False, "error": f"bad arguments: {exc}"}
            trace.append(f"{fn['name']}({fn['arguments']}) -> {'ok' if result['ok'] else result['error']}")
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
    return trace
