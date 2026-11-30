"""Interface every task environment implements.

Two implementations ship with the harness:
  toy_retail.ToyRetailEnv  a small offline retail world used for tests,
                           smoke runs and the sample records
  tau2_adapter             the adapter to the tau^2-bench retail domain,
                           used for the pilot and the full study

An environment must be deep-copyable: the runner snapshots it at the crash
point and branches every condition from an identical copy.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Environment(ABC):
    #: names of tools whose effects cannot be silently undone
    irreversible_tools: frozenset[str] = frozenset()

    @abstractmethod
    def tool_schemas(self) -> list[dict[str, Any]]:
        """Anthropic-format tool definitions for the backend tools."""

    @abstractmethod
    def execute(self, tool: str, args: dict[str, Any]) -> str:
        """Run one backend tool and return its result as a string."""

    @abstractmethod
    def reward(self, agent_texts: list[str]) -> float:
        """Task success on the live final state: 1.0 if correct, else 0.0.
        `agent_texts` are the agent's replies, for checks on what it told the customer."""

    @abstractmethod
    def policy(self) -> str:
        """Domain policy document given to the agent."""


class Customer(ABC):
    """Simulated customer. Persists across the crash, so it remembers the chat."""

    @abstractmethod
    def opening(self) -> str:
        """First customer message."""

    @abstractmethod
    def respond(self, agent_text: str) -> str:
        """Reply to an agent message. Return text containing STOP to end the episode."""


STOP = "###STOP###"


class Task(ABC):
    task_id: str

    @abstractmethod
    def make(self, seed: int) -> tuple[Environment, Customer]:
        """Fresh environment and customer for one trial."""
