import hashlib
import json
from dataclasses import dataclass, field
from types import SimpleNamespace as NS

from tau2.data_model.message import ToolMessage


@dataclass
class Order:
    status: str


class Tool:
    def __init__(self, name):
        self.name = name
        self.openai_schema = {"type": "function", "function": {
            "name": name, "description": f"{name} tool",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}}


TOOL_NAMES = ["get_order_details", "cancel_pending_order", "return_delivered_order_items",
              "exchange_delivered_order_items", "modify_pending_order_items",
              "modify_pending_order_address", "modify_pending_order_payment"]


class Env:
    def __init__(self):
        self.tools = NS(db=NS(orders={"#W1": Order("pending"), "#W2": Order("delivered")}))

    def get_tools(self):
        return [Tool(n) for n in TOOL_NAMES]

    def get_policy(self):
        return "retail policy"

    def get_db_hash(self):
        state = {k: o.status for k, o in self.tools.db.orders.items()}
        return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()

    def get_response(self, call):
        o = self.tools.db.orders.get(call.arguments.get("order_id"))
        if call.name == "cancel_pending_order":
            if o is None or o.status != "pending":
                return ToolMessage(call.id, "non-pending order cannot be cancelled", error=True)
            o.status = "cancelled"
        return ToolMessage(call.id, json.dumps({"status": o.status if o else None}))


def get_tasks(split="base"):
    crit = NS(actions=[NS(name="cancel_pending_order", arguments={"order_id": "#W1", "reason": "no longer needed"})],
              communicate_info=[])
    read_only = NS(actions=[NS(name="get_order_details", arguments={"order_id": "#W1"})], communicate_info=[])
    return [NS(id="0", initial_state=None, evaluation_criteria=crit,
               user_scenario=NS(instructions="You want to cancel order #W1.")),
            NS(id="1", initial_state=None, evaluation_criteria=read_only,
               user_scenario=NS(instructions="You ask about order #W1."))]
