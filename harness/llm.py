"""Model clients.

OllamaClient      local models through Ollama, e.g. "ollama:qwen3:8b" (thinking off, 32K context)
OpenAICompatClient  other OpenAI-compatible APIs: groq:, cerebras:, mistral:, openrouter:
GeminiClient      Google Gemini models (model IDs starting with "gemini"), key in GEMINI_API_KEY
AnthropicClient   Anthropic Claude models (IDs starting with "claude"), key in ANTHROPIC_API_KEY
ScriptedClient    an offline stand-in driven by a Python policy function, used
                  by tests and to produce sample records without an API key.
                  Its outputs are not model behaviour and never go in results.

Every client takes and returns the same message format (Anthropic-style blocks:
text, tool_use, tool_result), so the rest of the harness does not care which
provider is behind it. GeminiClient converts to Gemini's format on each call.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    content: list[dict[str, Any]]          # raw blocks, appended to the message history
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    stop_reason: str = ""


class LLMError(RuntimeError):
    pass


@dataclass
class AnthropicClient:
    model: str
    temperature: float = 0.0
    max_tokens: int = 1024
    max_retries: int = 4
    _client: Any = field(default=None, repr=False)

    def _get(self) -> Any:
        if self._client is None:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover
                raise LLMError("pip install anthropic") from e
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise LLMError("ANTHROPIC_API_KEY is not set (copy .env.example to .env)")
            self._client = anthropic.Anthropic()
        return self._client

    def __deepcopy__(self, memo: dict) -> "AnthropicClient":
        return self  # share one HTTP client across snapshots

    def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        client = self._get()
        kwargs: dict[str, Any] = dict(model=self.model, system=system, messages=messages,
                                      max_tokens=self.max_tokens, temperature=self.temperature)
        if tools:
            kwargs["tools"] = tools
        delay = 2.0
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                resp = client.messages.create(**kwargs)
                break
            except Exception as e:  # rate limits, overload, network
                if attempt == self.max_retries - 1:
                    raise LLMError(f"{type(e).__name__}: {e}") from e
                time.sleep(delay)
                delay *= 2
        content, texts, calls = [], [], []
        for b in resp.content:
            if b.type == "text":
                texts.append(b.text)
                content.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                calls.append(ToolCall(b.id, b.name, dict(b.input)))
                content.append({"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input)})
        return LLMResponse(
            text="\n".join(texts).strip(), tool_calls=calls, content=content,
            input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens,
            latency_s=time.time() - t0, stop_reason=resp.stop_reason or "",
        )


@dataclass
class GeminiClient:
    model: str
    temperature: float = 0.0
    max_tokens: int = 1024
    max_retries: int = 6          # free-tier rate limits are tight; back off and retry
    timeout_s: int = 120          # give up on a single call after this long
    _client: Any = field(default=None, repr=False)
    _thinking_ok: bool = True     # set to False if this model rejects the thinking setting

    def _get(self) -> Any:
        if self._client is None:
            try:
                from google import genai
            except ImportError as e:  # pragma: no cover
                raise LLMError("pip install google-genai") from e
            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise LLMError("GEMINI_API_KEY is not set (copy .env.example to .env)")
            self._client = genai.Client(api_key=key, http_options={"timeout": self.timeout_s * 1000})
        return self._client

    def __deepcopy__(self, memo: dict) -> "GeminiClient":
        return self  # share one HTTP client across snapshots

    def _config(self, system: str, tools: list[dict[str, Any]] | None) -> dict[str, Any]:
        # Thinking tokens share the output budget, so a small max_output_tokens can leave
        # nothing for the reply. Keep thinking low and leave room for it.
        config: dict[str, Any] = {"system_instruction": system, "temperature": self.temperature,
                                  "max_output_tokens": max(self.max_tokens, 8192)}
        if self._thinking_ok and not self.model.startswith("gemini-2"):
            config["thinking_config"] = {"thinking_level": "low"}
        if tools:
            config["tools"] = [{"function_declarations": [to_gemini_tool(t) for t in tools]}]
            config["automatic_function_calling"] = {"disable": True}   # we run tools ourselves
        return config

    def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        client = self._get()
        contents = to_gemini_contents(messages)
        delay = 2.0
        for attempt in range(1, self.max_retries + 1):
            t0 = time.time()
            try:
                resp = client.models.generate_content(model=self.model, contents=contents,
                                                      config=self._config(system, tools))
                return from_gemini_response(resp, time.time() - t0)
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                code = getattr(e, "code", None) or getattr(e, "status_code", None)
                if code == 400 and self._thinking_ok and "thinking" in msg.lower():
                    self._thinking_ok = False            # model does not accept thinking_level; retry without
                    continue
                if code in (400, 401, 403, 404):         # our request is wrong: retrying will not help
                    raise LLMError(msg) from e
                if attempt == self.max_retries:
                    raise LLMError(msg) from e
                print(f"[{self.model}] call failed ({msg[:120]}); retry {attempt}/{self.max_retries - 1} in {delay:.0f}s",
                      file=sys.stderr)
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise LLMError("unreachable")


def to_gemini_tool(tool: dict[str, Any]) -> dict[str, Any]:
    return {"name": tool["name"], "description": tool.get("description", ""),
            "parameters_json_schema": tool.get("input_schema") or {"type": "object", "properties": {}}}


def to_gemini_contents(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Anthropic-style messages -> Gemini contents. Tool results need the tool's name,
    which we look up from the earlier tool_use block with the same id."""
    names: dict[str, str] = {}
    contents = []
    for m in messages:
        role = "model" if m["role"] == "assistant" else "user"
        blocks = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
        parts = []
        for b in blocks:
            if b["type"] == "text":
                part: dict[str, Any] = {"text": b["text"] or " "}
            elif b["type"] == "tool_use":
                names[b["id"]] = b["name"]
                part = {"function_call": {"name": b["name"], "args": b["input"]}}
            elif b["type"] == "tool_result":
                part = {"function_response": {"name": names.get(b["tool_use_id"], "tool"),
                                              "response": {"result": b["content"]}}}
            else:
                continue
            if b.get("thought_signature"):        # Gemini 3 requires these to be sent back
                part["thought_signature"] = b["thought_signature"]
            parts.append(part)
        contents.append({"role": role, "parts": parts or [{"text": " "}]})
    return contents


def from_gemini_response(resp: Any, latency: float) -> LLMResponse:
    content, texts, calls = [], [], []
    candidates = getattr(resp, "candidates", None) or []
    parts = (candidates[0].content.parts or []) if candidates and candidates[0].content else []
    for i, p in enumerate(parts):
        if getattr(p, "thought", False):          # thinking summaries are not replies
            continue
        sig = getattr(p, "thought_signature", None)
        fc = getattr(p, "function_call", None)
        if fc is not None:
            call_id = getattr(fc, "id", None) or f"gem_{uuid.uuid4().hex[:8]}"
            calls.append(ToolCall(call_id, fc.name, dict(fc.args or {})))
            block: dict[str, Any] = {"type": "tool_use", "id": call_id, "name": fc.name, "input": dict(fc.args or {})}
        elif getattr(p, "text", None):
            texts.append(p.text)
            block = {"type": "text", "text": p.text}
        else:
            continue
        if sig:
            block["thought_signature"] = sig
        content.append(block)
    u = getattr(resp, "usage_metadata", None)
    out_tokens = (getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
    reason = candidates[0].finish_reason if candidates else ""
    return LLMResponse(text="\n".join(texts).strip(), tool_calls=calls, content=content,
                       input_tokens=getattr(u, "prompt_token_count", 0) or 0, output_tokens=out_tokens,
                       latency_s=latency, stop_reason=str(reason or ""))


# ---------------------------------------------------------------- OpenAI-compatible (Ollama, ...)

# provider prefix -> (base URL, env var holding the key). Ollama needs no real key.
OPENAI_COMPAT = {
    "ollama": ("http://localhost:11434/v1", None),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


@dataclass
class OpenAICompatClient:
    """Chat-completions client for any OpenAI-compatible server.

    `model` is "<provider>:<model name>", for example "ollama:qwen3:14b".
    For Ollama, start the server with a large context window, otherwise long
    prompts are silently cut:  OLLAMA_CONTEXT_LENGTH=32768 ollama serve
    """
    model: str
    temperature: float = 0.0
    max_tokens: int = 1024
    max_retries: int = 4
    timeout_s: int = 600          # local models can be slow on long prompts
    _client: Any = field(default=None, repr=False)

    @property
    def provider(self) -> str:
        return self.model.split(":", 1)[0]

    @property
    def model_name(self) -> str:
        return self.model.split(":", 1)[1]

    def _get(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as e:  # pragma: no cover
                raise LLMError("pip install openai") from e
            base_url, key_var = OPENAI_COMPAT[self.provider]
            base_url = os.environ.get(f"{self.provider.upper()}_BASE_URL", base_url)
            key = os.environ.get(key_var) if key_var else "ollama"
            if not key:
                raise LLMError(f"{key_var} is not set (add it to .env)")
            self._client = OpenAI(base_url=base_url, api_key=key, timeout=self.timeout_s)
        return self._client

    def __deepcopy__(self, memo: dict) -> "OpenAICompatClient":
        return self  # share one HTTP client across snapshots

    def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        client = self._get()
        kwargs: dict[str, Any] = dict(model=self.model_name, messages=to_openai_messages(system, messages),
                                      temperature=self.temperature, max_tokens=self.max_tokens)
        if tools:
            kwargs["tools"] = [to_openai_tool(t) for t in tools]
        delay = 2.0
        for attempt in range(1, self.max_retries + 1):
            t0 = time.time()
            try:
                resp = client.chat.completions.create(**kwargs)
                return from_openai_response(resp, time.time() - t0)
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                if "Connection" in type(e).__name__ and self.provider == "ollama":
                    raise LLMError("cannot reach Ollama at localhost:11434; is `ollama serve` running?") from e
                if getattr(e, "status_code", None) in (400, 401, 403, 404) or attempt == self.max_retries:
                    raise LLMError(msg) from e
                print(f"[{self.model}] call failed ({msg[:120]}); retry {attempt}/{self.max_retries - 1} in {delay:.0f}s",
                      file=sys.stderr)
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise LLMError("unreachable")


def to_openai_tool(tool: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {
        "name": tool["name"], "description": tool.get("description", ""),
        "parameters": tool.get("input_schema") or {"type": "object", "properties": {}}}}


def to_openai_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Anthropic-style blocks -> OpenAI chat messages (tool results become role "tool")."""
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for m in messages:
        if isinstance(m["content"], str):
            out.append({"role": m["role"], "content": m["content"]})
            continue
        if m["role"] == "assistant":
            text = "\n".join(b["text"] for b in m["content"] if b["type"] == "text").strip()
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                     for b in m["content"] if b["type"] == "tool_use"]
            msg: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            for b in m["content"]:
                if b["type"] == "tool_result":
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": str(b["content"])})
                elif b["type"] == "text":
                    out.append({"role": "user", "content": b["text"]})
    return out


THINK = re.compile(r"<think>.*?</think>", re.S)


def from_openai_response(resp: Any, latency: float) -> LLMResponse:
    msg = resp.choices[0].message
    text = THINK.sub("", msg.content or "").strip()     # some local models inline their reasoning
    content: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    calls = []
    for tc in msg.tool_calls or []:
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {"_unparsed_arguments": tc.function.arguments}   # the tool will return an error
        call_id = tc.id or f"call_{uuid.uuid4().hex[:8]}"
        calls.append(ToolCall(call_id, tc.function.name, args))
        content.append({"type": "tool_use", "id": call_id, "name": tc.function.name, "input": args})
    u = getattr(resp, "usage", None)
    return LLMResponse(text=text, tool_calls=calls, content=content,
                       input_tokens=getattr(u, "prompt_tokens", 0) or 0,
                       output_tokens=getattr(u, "completion_tokens", 0) or 0,
                       latency_s=latency, stop_reason=str(resp.choices[0].finish_reason or ""))


# ---------------------------------------------------------------- Ollama (native API)

@dataclass
class OllamaClient:
    """Local models through Ollama's own /api/chat endpoint.

    Uses the native API rather than the OpenAI-compatible one because only the
    native API lets us, per request, (1) switch thinking off and (2) set the
    context window. Without (1), thinking models spend the whole output budget
    reasoning and return an empty reply; without (2), Ollama silently cuts the
    long tau^2 policy and tool list.
    """
    model: str                    # "ollama:<name>", e.g. "ollama:qwen3:8b"; add "+think" to keep thinking on
    temperature: float = 0.0
    max_tokens: int = 1024
    num_ctx: int = 32768
    timeout_s: int = 600          # local models can be slow on long prompts
    max_retries: int = 3

    @property
    def model_name(self) -> str:
        return self.model.split(":", 1)[1].removesuffix("+think")

    @property
    def thinking(self) -> bool:
        return self.model.endswith("+think") or os.environ.get("OLLAMA_THINK") == "1"

    def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        import requests
        url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/") + "/api/chat"
        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": to_ollama_messages(system, messages),
            "stream": False,
            "think": self.thinking,                                 # off unless asked for
            # thinking needs room: its tokens come out of the same output budget as the reply
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx,
                        "num_predict": self.max_tokens * (6 if self.thinking else 1)},
        }
        if tools:
            body["tools"] = [to_openai_tool(t) for t in tools]     # same tool format as OpenAI
        for attempt in range(1, self.max_retries + 1):
            t0 = time.time()
            try:
                r = requests.post(url, json=body, timeout=self.timeout_s)
            except requests.ConnectionError as e:
                raise LLMError("cannot reach Ollama at localhost:11434; is `ollama serve` running?") from e
            except requests.Timeout as e:
                if attempt == self.max_retries:
                    raise LLMError(f"Ollama timed out after {self.timeout_s}s") from e
                continue
            if r.status_code == 400 and "think" in r.text and "think" in body:
                body.pop("think")            # model without a thinking mode: retry without the flag
                continue
            if r.status_code != 200:
                raise LLMError(f"Ollama HTTP {r.status_code}: {r.text[:300]}")
            return from_ollama_response(r.json(), time.time() - t0)
        raise LLMError("Ollama call failed")


def to_ollama_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Like to_openai_messages, but Ollama wants tool arguments as objects and
    tool results labelled with the tool's name."""
    out = to_openai_messages(system, messages)
    names: dict[str, str] = {}
    for m in out:
        for tc in m.get("tool_calls", []) or []:
            names[tc["id"]] = tc["function"]["name"]
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
        if m["role"] == "assistant" and m.get("content") is None:
            m["content"] = ""
        if m["role"] == "tool":
            m["tool_name"] = names.get(m.pop("tool_call_id"), "tool")
    return out


def from_ollama_response(data: dict[str, Any], latency: float) -> LLMResponse:
    msg = data.get("message") or {}
    text = THINK.sub("", msg.get("content") or "").strip()
    content: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_unparsed_arguments": args}
        call_id = tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"
        calls.append(ToolCall(call_id, fn.get("name", ""), args))
        content.append({"type": "tool_use", "id": call_id, "name": fn.get("name", ""), "input": args})
    return LLMResponse(text=text, tool_calls=calls, content=content,
                       input_tokens=data.get("prompt_eval_count", 0) or 0,
                       output_tokens=data.get("eval_count", 0) or 0,
                       latency_s=latency, stop_reason=str(data.get("done_reason", "")))


Policy = Callable[[str, list[dict[str, Any]], list[dict[str, Any]]], tuple[str, list[tuple[str, dict[str, Any]]]]]


@dataclass
class ScriptedClient:
    """Deterministic stand-in. `policy(system, messages, tools)` returns (text, [(tool, args), ...])."""
    model: str
    policy: Policy
    _n: int = 0

    def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        text, calls = self.policy(system, messages, tools or [])
        content: list[dict[str, Any]] = []
        tool_calls = []
        if text:
            content.append({"type": "text", "text": text})
        for name, args in calls:
            self._n += 1
            tc = ToolCall(f"toolu_s{self._n}", name, args)
            tool_calls.append(tc)
            content.append({"type": "tool_use", "id": tc.id, "name": name, "input": args})
        approx = sum(len(str(m.get("content", ""))) for m in messages) // 4
        return LLMResponse(text=text, tool_calls=tool_calls, content=content,
                           input_tokens=approx, output_tokens=len(text) // 4 + 10, stop_reason="scripted")


def make_client(model: str, temperature: float = 0.0, max_tokens: int = 1024) -> Any:
    if model.startswith("scripted"):
        from .agents.scripted import POLICIES
        name = model.split(":", 1)[1] if ":" in model else "careful"
        return ScriptedClient(model=model, policy=POLICIES[name])
    if model.startswith("ollama:"):
        return OllamaClient(model=model, temperature=temperature, max_tokens=max_tokens)
    if ":" in model and model.split(":", 1)[0] in OPENAI_COMPAT:
        return OpenAICompatClient(model=model, temperature=temperature, max_tokens=max_tokens)
    if model.startswith("gemini"):
        return GeminiClient(model=model, temperature=temperature, max_tokens=max_tokens)
    if model.startswith("claude"):
        return AnthropicClient(model=model, temperature=temperature, max_tokens=max_tokens)
    raise ValueError(f"unknown model {model!r}: expected ollama:<name>, gemini-*, claude-* or scripted:*")
