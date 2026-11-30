"""Journal conditions: what a fresh agent receives after a crash.

J0    conversation only (customer and agent messages, no tool activity)
J2    write-ahead journal: J0 plus an intent entry before every tool call and
      a result entry after it; irreversible calls carry their operation ID
J2V   J2, and the agent is also given get_operation_status

Reference points (not controlled conditions):
COLD     cold restart, the fresh agent receives no journal at all (floor)
NOCRASH  the episode runs to the end without a crash (ceiling)
"""
from __future__ import annotations

import json

from .events import EventLog

MAIN_CONDITIONS = ("J0", "J2", "J2V")
ALL_CONDITIONS = MAIN_CONDITIONS + ("COLD", "NOCRASH")

HEADER = (
    "[RECOVERY JOURNAL] The previous agent process crashed and you are a new process "
    "continuing the same customer conversation. Below is everything that was saved "
    "before the crash. The customer remembers the whole conversation."
)


def has_status_tool(condition: str) -> bool:
    return condition == "J2V"


def render(condition: str, log: EventLog) -> str:
    """Render the journal a fresh agent sees under `condition`."""
    if condition == "COLD":
        return HEADER + "\n\n(No journal was saved.)"
    if condition not in MAIN_CONDITIONS:
        raise ValueError(f"no journal for condition {condition!r}")
    write_ahead = condition in ("J2", "J2V")
    lines = [HEADER, ""]
    for e in log.events:
        if e.kind == "customer":
            lines.append(f"CUSTOMER: {e.data['text']}")
        elif e.kind == "agent_text":
            lines.append(f"AGENT: {e.data['text']}")
        elif write_ahead and e.kind == "tool_intent":
            op = f" operation_id={e.data['op_id']}" if e.data.get("op_id") else ""
            args = json.dumps(e.data["args"], sort_keys=True)
            lines.append(f"INTENT{op}: calling {e.data['tool']} {args}")
        elif write_ahead and e.kind == "tool_result":
            op = f" operation_id={e.data['op_id']}" if e.data.get("op_id") else ""
            lines.append(f"RESULT{op}: {e.data['result']}")
    if write_ahead:
        lines += ["", "An INTENT with no matching RESULT was sent, but its outcome was never recorded."]
    return "\n".join(lines)
