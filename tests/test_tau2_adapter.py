"""Adapter logic against a tiny fake tau2 package (tests/fake_tau2). The real
package is checked with scripts/check_tau2.py after installation."""
import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "fake_tau2"))

from harness.envs import tau2_adapter as A  # noqa: E402


class Tau2Adapter(unittest.TestCase):
    def setUp(self):
        self.tasks = A.all_retail_tasks()
        self.env = A.Tau2RetailEnv(self.tasks[0])

    def test_schemas_are_anthropic_format(self):
        s = self.env.tool_schemas()
        self.assertTrue(all({"name", "description", "input_schema"} <= set(t) for t in s))
        self.assertTrue(A.IRREVERSIBLE <= {t["name"] for t in s})

    def test_reward_uses_live_state(self):
        self.assertEqual(self.env.reward([]), 0.0)
        self.env.execute("cancel_pending_order", {"order_id": "#W1", "reason": "x"})
        self.assertEqual(self.env.reward([]), 1.0)

    def test_reissue_returns_error(self):
        self.env.execute("cancel_pending_order", {"order_id": "#W1", "reason": "x"})
        self.assertTrue(self.env.execute("cancel_pending_order", {"order_id": "#W1", "reason": "y"}).startswith("Error"))

    def test_deepcopy_is_independent(self):
        clone = copy.deepcopy(self.env)
        clone.execute("cancel_pending_order", {"order_id": "#W1", "reason": "x"})
        self.assertNotEqual(clone.env.get_db_hash(), self.env.env.get_db_hash())

    def test_task_filter(self):
        self.assertEqual([A.needs_irreversible_write(t) for t in self.tasks], [True, False])


if __name__ == "__main__":
    unittest.main()
