"""OpenAI-compatible (Ollama) message conversion, tested with fake responses."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.llm import (from_ollama_response, from_openai_response, make_client, to_ollama_messages,  # noqa: E402
                         to_openai_messages, to_openai_tool)


def fake_response(content=None, tool_calls=None):
    return NS(choices=[NS(message=NS(content=content, tool_calls=tool_calls), finish_reason="stop")],
              usage=NS(prompt_tokens=50, completion_tokens=7))


class OpenAIFormat(unittest.TestCase):
    def test_tool_call_round_trip(self):
        tc = NS(id="call_1", function=NS(name="cancel_pending_order", arguments='{"order_id": "#W1"}'))
        r = from_openai_response(fake_response(None, [tc]), 0.2)
        self.assertEqual(r.tool_calls[0].input, {"order_id": "#W1"})
        history = [{"role": "user", "content": "cancel please"},
                   {"role": "assistant", "content": r.content},
                   {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "ok"}]}]
        msgs = to_openai_messages("policy", history)
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "tool"])
        self.assertEqual(msgs[2]["tool_calls"][0]["function"]["name"], "cancel_pending_order")
        self.assertEqual(msgs[3]["tool_call_id"], "call_1")

    def test_think_tags_removed_and_bad_json_kept(self):
        r = from_openai_response(fake_response("<think>hmm</think>Done, it is cancelled."), 0.1)
        self.assertEqual(r.text, "Done, it is cancelled.")
        tc = NS(id=None, function=NS(name="x", arguments="{not json"))
        r = from_openai_response(fake_response(None, [tc]), 0.1)
        self.assertIn("_unparsed_arguments", r.tool_calls[0].input)

    def test_schema_and_routing(self):
        self.assertEqual(to_openai_tool({"name": "x", "input_schema": {"type": "object"}})["type"], "function")
        c = make_client("ollama:qwen3:14b")
        self.assertEqual((type(c).__name__, c.model_name), ("OllamaClient", "qwen3:14b"))
        self.assertEqual(type(make_client("groq:llama-3.3-70b")).__name__, "OpenAICompatClient")

    def test_ollama_native_round_trip(self):
        data = {"message": {"content": "", "thinking": "hmm",
                            "tool_calls": [{"function": {"name": "cancel_pending_order", "arguments": {"order_id": "#W1"}}}]},
                "prompt_eval_count": 40, "eval_count": 9, "done_reason": "stop"}
        r = from_ollama_response(data, 0.3)
        self.assertEqual((r.tool_calls[0].name, r.input_tokens, r.output_tokens), ("cancel_pending_order", 40, 9))
        history = [{"role": "user", "content": "cancel"}, {"role": "assistant", "content": r.content},
                   {"role": "user", "content": [{"type": "tool_result", "tool_use_id": r.tool_calls[0].id, "content": "ok"}]}]
        msgs = to_ollama_messages("policy", history)
        self.assertEqual(msgs[2]["tool_calls"][0]["function"]["arguments"], {"order_id": "#W1"})   # object, not string
        self.assertEqual(msgs[3]["tool_name"], "cancel_pending_order")
        self.assertNotIn("tool_call_id", msgs[3])


if __name__ == "__main__":
    unittest.main()
