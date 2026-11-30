"""Event log shared by every journal condition.

The pre-crash prefix writes one event log. Each journal condition is a
different view of that same log at the moment of the crash, which is what
lets all conditions branch from an identical starting point.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Event:
    kind: str          # customer | agent_text | tool_intent | tool_result
    step: int
    t: float
    data: dict[str, Any]


@dataclass
class EventLog:
    events: list[Event] = field(default_factory=list)

    def add(self, kind: str, step: int, t: float, **data: Any) -> None:
        self.events.append(Event(kind, step, t, data))

    def as_dicts(self) -> list[dict[str, Any]]:
        return [{"kind": e.kind, "step": e.step, "t": e.t, **e.data} for e in self.events]
