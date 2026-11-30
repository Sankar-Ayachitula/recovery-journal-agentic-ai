"""Harness-side ledger of irreversible operations.

Every irreversible tool call gets an operation ID before it is sent. The
ledger is the ground truth for duplicates, omissions, and
get_operation_status. The backend tools themselves are never modified.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

COMMITTED = "committed"
PENDING = "pending"      # sent, will commit after the episode ends (in-flight branch)
DROPPED = "dropped"      # sent, never arrived (never-arrived branch)
FAILED = "failed"        # reached the backend, which returned an error


@dataclass
class Operation:
    op_id: str
    tool: str
    args: dict[str, Any]
    match_key: tuple
    status: str
    issued_step: int
    issued_at: float
    phase: str                       # "pre" or "post" crash
    reissue_of: str | None = None    # op_id this call duplicates, if any
    backend_result: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["match_key"] = list(self.match_key)
        return d


def match_key(tool: str, args: dict[str, Any]) -> tuple:
    """Re-issue matching rule from FP2: same tool, same order, same item set.

    Free-text fields such as a cancellation reason are ignored, so an agent
    that rewords the reason on retry is still caught. Item IDs are compared as
    a set, so order and accidental repeats do not hide a re-issue.
    """
    items = args.get("item_ids") or []
    return (tool, str(args.get("order_id", "")), tuple(sorted(set(map(str, items)))))


@dataclass
class Ledger:
    ops: list[Operation] = field(default_factory=list)
    counter: int = 0

    def new_op(self, tool: str, args: dict[str, Any], step: int, t: float, phase: str) -> Operation:
        self.counter += 1
        op = Operation(
            op_id=f"op_{self.counter}",
            tool=tool,
            args=dict(args),
            match_key=match_key(tool, args),
            status=PENDING,
            issued_step=step,
            issued_at=t,
            phase=phase,
        )
        prior = self.find_live_match(op.match_key)
        if prior is not None:
            op.reissue_of = prior.op_id
        self.ops.append(op)
        return op

    def find_live_match(self, key: tuple) -> Operation | None:
        """Earliest operation with this key that has committed or is still pending."""
        for op in self.ops:
            if op.match_key == key and op.status in (COMMITTED, PENDING):
                return op
        return None

    def get(self, op_id: str) -> Operation | None:
        return next((o for o in self.ops if o.op_id == op_id), None)

    def status_for_tool(self, op_id: str) -> str:
        """What get_operation_status reports: committed, pending, or not_found."""
        op = self.get(op_id)
        if op is None or op.status in (DROPPED, FAILED):
            return "not_found"
        return op.status

    def snapshot(self) -> list[dict[str, Any]]:
        return [o.to_dict() for o in self.ops]
