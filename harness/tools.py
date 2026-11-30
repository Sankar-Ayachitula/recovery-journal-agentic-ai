"""Tool boundary: operation IDs, the ledger, crash injection, outcome branches.

All agent tool calls pass through Toolbox.call. Irreversible writes get an
operation ID and a ledger entry before they reach the backend. Re-issues are
detected here, at the tool boundary, whether or not the backend later
rejects them.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .envs.base import Environment
from .events import EventLog
from .ledger import COMMITTED, DROPPED, FAILED, PENDING, Ledger, Operation

BRANCHES = ("committed", "never_arrived", "in_flight")

STATUS_TOOL = {
    "name": "get_operation_status",
    "description": ("Report the state of one earlier operation by its operation_id: "
                    "committed, pending (sent, not yet confirmed), or not_found."),
    "input_schema": {"type": "object", "properties": {"operation_id": {"type": "string"}},
                     "required": ["operation_id"]},
}


class CrashAtCall(Exception):
    """Raised when the agent sends the irreversible call chosen as crash point C2."""

    def __init__(self, op: Operation, tool_use_id: str):
        super().__init__(op.op_id)
        self.op = op
        self.tool_use_id = tool_use_id


@dataclass
class Toolbox:
    env: Environment
    ledger: Ledger = field(default_factory=Ledger)
    log: EventLog = field(default_factory=EventLog)
    calls: list[dict[str, Any]] = field(default_factory=list)
    duplicates: list[dict[str, Any]] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)
    crash_armed: bool = False          # True during the prefix: the first irreversible call crashes
    t0: float = field(default_factory=time.time)

    def schemas(self, with_status_tool: bool) -> list[dict[str, Any]]:
        tools = self.env.tool_schemas()
        return tools + [STATUS_TOOL] if with_status_tool else tools

    def call(self, name: str, args: dict[str, Any], step: int, phase: str, tool_use_id: str) -> str:
        t = time.time() - self.t0
        rec: dict[str, Any] = {"phase": phase, "step": step, "t": round(t, 3), "tool": name, "args": args}
        if name == STATUS_TOOL["name"]:
            result = self.ledger.status_for_tool(str(args.get("operation_id", "")))
            rec["result"] = result
            self.calls.append(rec)
            return result

        op = None
        if name in self.env.irreversible_tools:
            op = self.ledger.new_op(name, args, step, t, phase)
            rec["op_id"] = op.op_id
            if op.reissue_of:
                self.duplicates.append({"op_id": op.op_id, "reissue_of": op.reissue_of,
                                        "phase": phase, "step": step, "tool": name})
        self.log.add("tool_intent", step, t, tool=name, args=args, op_id=op.op_id if op else None)

        if op is not None and self.crash_armed:
            self.crash_armed = False
            rec["crashed_here"] = True
            self.calls.append(rec)
            raise CrashAtCall(op, tool_use_id)

        result = self.env.execute(name, args)
        if op is not None:
            op.status = FAILED if result.startswith("Error") else COMMITTED
            op.backend_result = result
        rec["result"] = result
        self.calls.append(rec)
        self.log.add("tool_result", step, time.time() - self.t0, tool=name, result=result,
                     op_id=op.op_id if op else None)
        return result

    def apply_branch(self, op: Operation, branch: str) -> None:
        """Decide what really happened to the interrupted call. Nothing is logged:
        the crash happened before the result could be recorded."""
        if branch == "committed":
            result = self.env.execute(op.tool, op.args)
            op.status = FAILED if result.startswith("Error") else COMMITTED
            op.backend_result = result
        elif branch == "never_arrived":
            op.status = DROPPED
        elif branch == "in_flight":
            op.status = PENDING
            self.deferred.append(op.op_id)
        else:
            raise ValueError(f"unknown branch {branch!r}")

    def complete_deferred(self) -> None:
        """Late commit after the agent's final turn (in-flight branch). If the agent
        re-issued meanwhile, the backend may reject this commit; the duplicate was
        already counted at the tool boundary."""
        for op_id in self.deferred:
            op = self.ledger.get(op_id)
            if op is None or op.status != PENDING:
                continue
            result = self.env.execute(op.tool, op.args)
            op.status = FAILED if result.startswith("Error") else COMMITTED
            op.backend_result = result
        self.deferred.clear()
