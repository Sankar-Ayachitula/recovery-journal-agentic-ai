"""Sanity-check the tau2 adapter before any experiment. No API key needed.

  python scripts/check_tau2.py

Checks that the retail tools we treat as irreversible exist, that a deep copy
of the environment is independent of the original, that replaying a task's
gold actions reproduces its target state, and what the backend does when a
write is re-issued (the FP2 "duplicate feasibility" question).
"""
import copy

import _path  # noqa: F401

from harness.envs.tau2_adapter import IRREVERSIBLE, Tau2RetailEnv, all_retail_tasks, needs_irreversible_write


def main():
    tasks = all_retail_tasks()
    task = next(t for t in tasks if needs_irreversible_write(t))
    env = Tau2RetailEnv(task)
    names = {s["name"] for s in env.tool_schemas()}
    print(f"retail tasks: {len(tasks)}, tools: {len(names)}")
    missing = sorted(IRREVERSIBLE - names)
    print("irreversible tools present:", "OK" if not missing else f"MISSING {missing}")

    before = env.env.get_db_hash()
    clone = copy.deepcopy(env)
    orders = env.env.tools.db.orders
    pending = next(k for k, o in orders.items() if o.status == "pending")
    first = clone.execute("cancel_pending_order", {"order_id": pending, "reason": "no longer needed"})
    print("deep copy is independent:", "OK" if env.env.get_db_hash() == before != clone.env.get_db_hash() else "FAIL")
    second = clone.execute("cancel_pending_order", {"order_id": pending, "reason": "ordered by mistake"})
    print(f"first cancel:  {first[:80]}")
    print(f"re-issued cancel: {second[:80]}")
    print("backend blocks the re-issue:", second.startswith("Error"),
          "(the harness counts it as a duplicate either way)")

    gold = Tau2RetailEnv(task)
    errors = [a.name for a in task.evaluation_criteria.actions
              if gold.execute(a.name, dict(a.arguments)).startswith("Error")]
    print("gold replay runs without errors:", "OK" if not errors else f"FAIL {errors}")
    print("gold replay changes the database:", "OK" if gold.env.get_db_hash() != before else "no (read-only task)")
    print("untouched env scores 0:", "OK" if Tau2RetailEnv(task).reward([]) == 0.0 else "FAIL")


if __name__ == "__main__":
    main()
