"""Write the frozen task list: tau2 retail tasks that need at least one irreversible write.

  python scripts/select_tau2_tasks.py --n 20 --seed 0
  python scripts/select_tau2_tasks.py --n 20 --seed 0 --max-writes 1   # simpler tasks, for smaller models

The selection is made once, before any crash runs, and committed to
data/tau2_retail_task_ids.txt so every run uses the same tasks.
"""
import argparse
import random
from pathlib import Path

import _path  # noqa: F401

from harness.envs.tau2_adapter import all_retail_tasks, count_irreversible_writes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-writes", type=int, default=None,
                   help="keep only tasks with at most this many irreversible writes")
    p.add_argument("--out", default="data/tau2_retail_task_ids.txt")
    a = p.parse_args()
    tasks = all_retail_tasks()
    def keep(t):
        n = count_irreversible_writes(t)
        return n >= 1 and (a.max_writes is None or n <= a.max_writes)
    eligible = sorted((str(t.id) for t in tasks if keep(t)), key=lambda x: (len(x), x))
    chosen = sorted(random.Random(a.seed).sample(eligible, min(a.n, len(eligible))), key=lambda x: (len(x), x))
    rule = ">= 1 irreversible write" + (f", <= {a.max_writes}" if a.max_writes else "")
    header = [f"# tau2 retail tasks with {rule}: {len(eligible)} of {len(tasks)}",
              f"# {len(chosen)} sampled with seed {a.seed}. The pilot uses the first 10 (limit_tasks: 10).",
              "# Frozen before any crash runs; do not edit by hand."]
    Path(a.out).write_text("\n".join(header + chosen) + "\n")
    print(f"{len(eligible)} eligible of {len(tasks)}; wrote {len(chosen)} IDs to {a.out}")


if __name__ == "__main__":
    main()
