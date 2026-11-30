"""Gemini message conversion, tested with fake response objects (no API key)."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.llm import from_gemini_response, make_client, to_gemini_contents, to_gemini_tool  # noqa: E402


class GeminiFormat(unittest.TestCase):
    def test_round_trip_tool_call(self):
        part = NS(thought=False, thought_signature=b"sig", text=None,
                  function_call=NS(id=None, name="cancel_pending_order", args={"order_id": "#W1"}))
        resp = NS(candidates=[NS(content=NS(parts=[part]), finish_reason="STOP")],
                  usage_metadata=NS(prompt_token_count=100, candidates_token_count=10, thoughts_token_count=5))
        r = from_gemini_response(resp, 0.1)
        self.assertEqual(r.tool_calls[0].name, "cancel_pending_order")
        self.assertEqual(r.output_tokens, 15)                      # thinking tokens count as output
        history = [{"role": "user", "content": "cancel my order"},
                   {"role": "assistant", "content": r.content},
                   {"role": "user", "content": [{"type": "tool_result", "tool_use_id": r.tool_calls[0].id,
                                                 "content": "done"}]}]
        g = to_gemini_contents(history)
        self.assertEqual([c["role"] for c in g], ["user", "model", "user"])
        self.assertEqual(g[1]["parts"][0]["thought_signature"], b"sig")   # sent back, as Gemini 3 requires
        self.assertEqual(g[2]["parts"][0]["function_response"]["name"], "cancel_pending_order")

    def test_text_reply_and_thoughts_skipped(self):
        parts = [NS(thought=True, text="thinking...", function_call=None, thought_signature=None),
                 NS(thought=False, text="Your order is cancelled.", function_call=None, thought_signature=None)]
        resp = NS(candidates=[NS(content=NS(parts=parts), finish_reason="STOP")], usage_metadata=None)
        r = from_gemini_response(resp, 0.1)
        self.assertEqual(r.text, "Your order is cancelled.")
        self.assertFalse(r.tool_calls)

    def test_tool_schema(self):
        t = to_gemini_tool({"name": "x", "description": "d", "input_schema": {"type": "object", "properties": {}}})
        self.assertIn("parameters_json_schema", t)

    def test_model_routing(self):
        self.assertEqual(type(make_client("gemini-2.5-flash")).__name__, "GeminiClient")
        self.assertEqual(type(make_client("claude-haiku-5-5")).__name__, "AnthropicClient")
        with self.assertRaises(ValueError):
            make_client("gpt-x")


if __name__ == "__main__":
    unittest.main()
