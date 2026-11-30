from dataclasses import dataclass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    requestor: str = "assistant"


@dataclass
class ToolMessage:
    id: str
    content: str
    error: bool = False
