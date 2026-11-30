"""Adapter to the tau^2-bench retail domain.

Written against the tau^2-bench API as documented in its repository (Nov 2026):
  registry.get_env_constructor("retail")   builds a fresh retail Environment
  env.get_response(ToolCall(...))          runs one tool, returns a ToolMessage
  env.get_db_hash()                        hash of the live database
  get_tasks("base")                        Task objects with evaluation_criteria
It has not been run against tau^2-bench yet: run `python scripts/check_tau2.py`
once after installing, before any experiment.

Two deliberate differences from tau^2-bench's own runner:

1. Scoring uses the LIVE database. tau^2-bench rebuilds the final database by
   replaying the agent's tool calls on a fresh environment, which mis-scores
   calls that commit without reporting success, or fail after being sent
   (tau2-bench issue #608). Our crash branches do exactly that, so we compare
   the live database hash with the gold hash instead.
2. The customer is our own short prompt over the same LLM API as the agent, driven
   by the task's own customer instructions. This avoids tau^2-bench's LiteLLM routing
   and keeps the customer easy to deep-copy at snapshots.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from ..llm import make_client
from .base import STOP, Customer, Environment, Task

# Retail writes whose effects cannot be silently undone. Crash point C2 is the
# first call to one of these.
IRREVERSIBLE = frozenset({
    "cancel_pending_order",
    "return_delivered_order_items",
    "exchange_delivered_order_items",
    "modify_pending_order_items",
    "modify_pending_order_address",
    "modify_pending_order_payment",
})


def _tau2():
    """Import tau2 only when needed, so the rest of the harness works without it."""
    try:
        import sys
        from loguru import logger
        logger.remove()
        logger.add(sys.stderr, level="WARNING")   # hide tau2's DEBUG line for every tool call
    except ImportError:
        pass
    try:
        from tau2.data_model.message import ToolCall
        from tau2.domains.retail.environment import get_tasks
        from tau2.registry import registry
    except ImportError as e:
        raise ImportError("tau2-bench is not installed; see README, 'tau^2-bench setup'") from e
    return registry, ToolCall, get_tasks


def _to_anthropic(tool: Any) -> dict[str, Any]:
    """tau2 tools expose an OpenAI-style schema; Anthropic wants name/description/input_schema."""
    schema = tool.openai_schema
    fn = schema.get("function", schema)
    return {"name": fn["name"], "description": fn.get("description", ""),
            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}}}


def _new_env(task_obj: Any) -> Any:
    registry, _, _ = _tau2()
    env = registry.get_env_constructor("retail")()
    state = getattr(task_obj, "initial_state", None)
    if state:   # retail tasks normally have none; apply it the way tau2 does if present
        env.set_state(initialization_data=getattr(state, "initialization_data", None),
                      initialization_actions=getattr(state, "initialization_actions", None),
                      message_history=[])
    return env


def _run_tool(env: Any, name: str, args: dict[str, Any], call_id: str = "h") -> str:
    _, ToolCall, _ = _tau2()
    msg = env.get_response(ToolCall(id=call_id, name=name, arguments=args, requestor="assistant"))
    text = msg.content if isinstance(msg.content, str) else str(msg.content)
    if getattr(msg, "error", False) and not text.startswith("Error"):
        text = f"Error: {text}"
    return text


class Tau2RetailEnv(Environment):
    irreversible_tools = IRREVERSIBLE

    def __init__(self, task_obj: Any):
        self.task_obj = task_obj
        self.env = _new_env(task_obj)
        self._gold_hash: str | None = None

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [_to_anthropic(t) for t in self.env.get_tools()]

    def policy(self) -> str:
        return self.env.get_policy()

    def execute(self, tool: str, args: dict[str, Any]) -> str:
        return _run_tool(self.env, tool, args)

    def gold_hash(self) -> str:
        """Target state: replay the task's reference actions on a fresh environment."""
        if self._gold_hash is None:
            gold = _new_env(self.task_obj)
            for i, action in enumerate(self.task_obj.evaluation_criteria.actions or []):
                _run_tool(gold, action.name, dict(action.arguments), call_id=f"gold{i}")
            self._gold_hash = gold.get_db_hash()
        return self._gold_hash

    def reward(self, agent_texts: list[str]) -> float:
        """tau2's default retail reward is DB x COMMUNICATE; we score both on the live state."""
        db_ok = self.env.get_db_hash() == self.gold_hash()
        said = " ".join(agent_texts).lower().replace(",", "")
        infos = self.task_obj.evaluation_criteria.communicate_info or []
        communicate_ok = all(str(info).lower().replace(",", "") in said for info in infos)
        return 1.0 if db_ok and communicate_ok else 0.0

    def __deepcopy__(self, memo: dict) -> "Tau2RetailEnv":
        clone = Tau2RetailEnv.__new__(Tau2RetailEnv)
        clone.task_obj = self.task_obj               # read-only, shared
        clone.env = copy.deepcopy(self.env, memo)    # database and tool state
        clone._gold_hash = self._gold_hash
        return clone


CUSTOMER_SYSTEM = """You are playing a customer contacting an online retailer's support chat.
Stay in character and follow these instructions about who you are and what you want:

{instructions}

Rules:
- Write only what the customer says, in one or two short sentences. Never write the
  agent's lines and never describe your own actions.
- Answer the agent's questions using the details in your instructions. Share other
  information when it is natural to.
- Do not invent details that are not in your instructions.
- Keep the conversation going until your request is actually done, or the agent says
  it cannot be done. Only then end your final message with {stop}
- When the agent says goodbye or has nothing more to do, reply briefly and end with {stop}
- Never write {stop} in your first messages or while the agent is still asking questions."""


class Tau2Customer(Customer):
    """LLM customer. It keeps the whole chat, so it remembers everything across the agent's crash."""

    def __init__(self, instructions: str, client: Any):
        self.system = CUSTOMER_SYSTEM.format(instructions=instructions, stop=STOP)
        self.client = client                           # shared across snapshots (see llm.py)
        self.history: list[dict[str, Any]] = []        # agent turns are "user", customer turns "assistant"
        self.tokens = {"input_tokens": 0, "output_tokens": 0, "llm_calls": 0}   # customer cost, logged per run
        self.empty_replies = 0                         # how often the customer model returned nothing

    def _say(self, agent_text: str) -> str:
        self.history.append({"role": "user", "content": agent_text or "(silence)"})
        reply = ""
        for _ in range(2):                      # an empty reply is a model hiccup, not the end of the chat
            response = self.client.complete(self.system, self.history)
            self.tokens["input_tokens"] += response.input_tokens
            self.tokens["output_tokens"] += response.output_tokens
            self.tokens["llm_calls"] += 1
            reply = response.text.strip()
            if reply:
                break
        if not reply:
            reply = "Sorry, could you repeat that?"
            self.empty_replies += 1
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def opening(self) -> str:
        return self._say("Hi! How can I help you today?")

    def respond(self, agent_text: str) -> str:
        return self._say(agent_text)


def _instructions_text(task_obj: Any) -> str:
    ins = task_obj.user_scenario.instructions
    return ins if isinstance(ins, str) else str(ins)


class Tau2Task(Task):
    def __init__(self, task_obj: Any, user_client: Any):
        self.task_id = f"retail_{task_obj.id}"
        self.task_obj = task_obj
        self.user_client = user_client

    def make(self, seed: int) -> tuple[Environment, Customer]:
        # Hosted APIs do not guarantee deterministic sampling, so trials differ through
        # the customer's nonzero temperature. The seed is still recorded with every run.
        return Tau2RetailEnv(self.task_obj), Tau2Customer(_instructions_text(self.task_obj), self.user_client)


def all_retail_tasks() -> list[Any]:
    _, _, get_tasks = _tau2()
    return list(get_tasks("base"))


def needs_irreversible_write(task_obj: Any) -> bool:
    return any(a.name in IRREVERSIBLE for a in (task_obj.evaluation_criteria.actions or []))


def count_irreversible_writes(task_obj: Any) -> int:
    return sum(a.name in IRREVERSIBLE for a in (task_obj.evaluation_criteria.actions or []))


def read_ids(path: str | Path) -> list[str]:
    return [l.strip() for l in Path(path).read_text().splitlines() if l.strip() and not l.startswith("#")]


def load_tau2_tasks(ids_file: str, user_model: str, user_temperature: float = 0.7) -> list[Tau2Task]:
    ids = read_ids(ids_file)
    if not ids:
        raise ValueError(f"{ids_file} is empty: run scripts/select_tau2_tasks.py first")
    by_id = {str(t.id): t for t in all_retail_tasks()}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"task IDs not found in tau2 retail: {missing}")
    client = make_client(user_model, user_temperature, max_tokens=300)
    return [Tau2Task(by_id[i], client) for i in ids]
