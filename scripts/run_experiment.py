"""Run an experiment from a config file.

Examples
  python scripts/run_experiment.py --config configs/smoke_toy.yaml
  python scripts/run_experiment.py --config configs/pilot.yaml
  python scripts/run_experiment.py --config configs/pilot.yaml --conditions J0,J2 --branches committed --limit-tasks 2
  python scripts/run_experiment.py --config configs/pilot.yaml --out runs/pilot_20261120   # resume an interrupted run
  python scripts/run_experiment.py --config configs/gpu_full.yaml --shard 0/4 --out runs/gpu_full/shard0   # 1 of 4 parallel workers
"""
import argparse

import _path  # noqa: F401
from dotenv import load_dotenv

from harness.runner import load_config, run


def csv_list(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--conditions", help="comma list from J0,J2,J2V,COLD,NOCRASH")
    p.add_argument("--crash-points", help="comma list from C1,C2")
    p.add_argument("--branches", help="comma list from committed,never_arrived,in_flight")
    p.add_argument("--models", help="comma list of model IDs, or scripted:careful / scripted:naive")
    p.add_argument("--trials", type=int)
    p.add_argument("--limit-tasks", type=int)
    p.add_argument("--out", help="run directory (reuse to resume)")
    p.add_argument("--shard", help="i/n: run only every n-th (trial, task) pair starting at i (parallel workers)")
    a = p.parse_args()
    load_dotenv()
    cfg = load_config(a.config, {
        "conditions": csv_list(a.conditions), "crash_points": csv_list(a.crash_points),
        "branches": csv_list(a.branches), "models": csv_list(a.models),
        "trials": a.trials, "limit_tasks": a.limit_tasks,
    })
    run_dir = run(cfg, a.out, shard=a.shard)
    print(f"records: {run_dir / 'records.jsonl'}")


if __name__ == "__main__":
    main()
