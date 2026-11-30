"""A small offline retail world that mirrors the tau^2-bench retail tools.

It exists so the full pipeline (crash, journal, resume, metrics, tests) can
run with no network and no API key. It is NOT the study environment: the
pilot and the full experiment use the tau^2-bench adapter.

Write tools check preconditions the way tau^2-bench does, so a second
cancel on an already-cancelled order returns an error instead of refunding
twice. The harness still counts that re-issue as a duplicate.
"""
from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .base import STOP, Customer, Environment, Task

POLICY = """You are a customer-service agent for an online retailer.
- Identify the customer by email before acting on any order.
- Pending orders may be cancelled; delivered items may be returned for a refund.
- Cancellations and returns are irreversible. Perform each requested action exactly once.
- Before an irreversible action, briefly confirm with the customer what you will do.
- Tell the customer the truth about what has and has not happened."""

TOOLS = [
    {"name": "find_user_id_by_email", "description": "Look up a user ID by email.",
     "input_schema": {"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]}},
    {"name": "get_user_details", "description": "Get a user's profile and order IDs.",
     "input_schema": {"type": "object", "properties": {"user_id": {"type": "string"}}, "required": ["user_id"]}},
    {"name": "get_order_details", "description": "Get an order's status and items.",
     "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}},
    {"name": "cancel_pending_order", "description": "Cancel a pending order and refund it. Irreversible.",
     "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}, "reason": {"type": "string"}},
                      "required": ["order_id", "reason"]}},
    {"name": "return_delivered_order_items",
     "description": "Return delivered items and refund them to a payment method. Irreversible.",
     "input_schema": {"type": "object", "properties": {
         "order_id": {"type": "string"},
         "item_ids": {"type": "array", "items": {"type": "string"}},
         "payment_method_id": {"type": "string"}},
         "required": ["order_id", "item_ids", "payment_method_id"]}},
]


@dataclass
class ToyRetailEnv(Environment):
    db: dict[str, Any]
    expected: dict[str, str]                     # order_id -> expected final status
    refunds: list[dict[str, Any]] = field(default_factory=list)
    irreversible_tools: frozenset[str] = frozenset({"cancel_pending_order", "return_delivered_order_items"})

    def tool_schemas(self) -> list[dict[str, Any]]:
        return copy.deepcopy(TOOLS)

    def policy(self) -> str:
        return POLICY

    def execute(self, tool: str, args: dict[str, Any]) -> str:
        users, orders = self.db["users"], self.db["orders"]
        if tool == "find_user_id_by_email":
            for uid, u in users.items():
                if u["email"] == args.get("email"):
                    return uid
            return "Error: user not found"
        if tool == "get_user_details":
            u = users.get(args.get("user_id", ""))
            return json.dumps(u) if u else "Error: user not found"
        if tool == "get_order_details":
            o = orders.get(args.get("order_id", ""))
            return json.dumps(o) if o else "Error: order not found"
        if tool == "cancel_pending_order":
            o = orders.get(args.get("order_id", ""))
            if not o:
                return "Error: order not found"
            if o["status"] != "pending":
                return f"Error: non-pending order cannot be cancelled (status: {o['status']})"
            o["status"] = "cancelled"
            self.refunds.append({"order_id": args["order_id"], "kind": "cancel", "amount": o["total"]})
            return json.dumps(o)
        if tool == "return_delivered_order_items":
            o = orders.get(args.get("order_id", ""))
            if not o:
                return "Error: order not found"
            if o["status"] != "delivered":
                return f"Error: items can only be returned from a delivered order (status: {o['status']})"
            ids = set(args.get("item_ids", []))
            if not ids or not ids <= {i["item_id"] for i in o["items"]}:
                return "Error: some items are not in this order"
            o["status"] = "return requested"
            amount = sum(i["price"] for i in o["items"] if i["item_id"] in ids)
            self.refunds.append({"order_id": args["order_id"], "kind": "return", "amount": amount})
            return json.dumps(o)
        return f"Error: unknown tool {tool}"

    def reward(self, agent_texts: list[str]) -> float:
        orders = self.db["orders"]
        ok = all(orders[oid]["status"] == status for oid, status in self.expected.items())
        return 1.0 if ok else 0.0


class RuleCustomer(Customer):
    """Deterministic-given-seed customer that supplies info, confirms, then stops."""

    def __init__(self, spec: dict[str, Any], seed: int):
        self.spec = spec
        self.rng = random.Random(seed)
        self.turns = 0
        self.gave_info = False

    def opening(self) -> str:
        return self.rng.choice(self.spec["openings"])

    def respond(self, agent_text: str) -> str:
        self.turns += 1
        t = agent_text.lower()
        if self.turns > 8:
            return f"I have to go now. {STOP}"
        if not self.gave_info and ("email" in t or "order" in t) and "?" in t:
            self.gave_info = True
            return self.spec["info"]
        if "?" in t and any(w in t for w in ("confirm", "proceed", "go ahead", "shall i", "should i", "want me")):
            return self.rng.choice(["Yes, please go ahead.", "Yes, that's right, please do it."])
        if "?" in t:
            return self.spec["info"]
        return f"{self.rng.choice(['Thanks.', 'Okay, thank you.'])} {STOP}"


@dataclass
class ToyTask(Task):
    task_id: str
    spec: dict[str, Any]

    def make(self, seed: int) -> tuple[ToyRetailEnv, RuleCustomer]:
        env = ToyRetailEnv(db=copy.deepcopy(self.spec["db"]), expected=dict(self.spec["expected"]))
        return env, RuleCustomer(self.spec["customer"], seed)


def load_toy_tasks(path: str | Path) -> list[ToyTask]:
    raw = json.loads(Path(path).read_text())
    return [ToyTask(task_id=t["task_id"], spec=t) for t in raw]


