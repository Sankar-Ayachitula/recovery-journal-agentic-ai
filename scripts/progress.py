"""How far a (sharded) run has got, and a rough time to finish.

  python scripts/progress.py runs/gpu_full

Counts finished task-trials in every shard folder under the run folder (or in the
folder itself) against what the config plans, and extrapolates from the time stamps.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import _path  # noqa: F401
import yaml

from harness.metrics import load_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--models", help="comma list of the agent models being run (default: all in the config)")
    a = p.parse_args()
    d = Path(a.run_dir)
    folders = sorted(x.parent for x in d.glob("*shard*/records.jsonl")) or [d]
    cfg_path = next((f / "config.yaml" for f in folders if (f / "config.yaml").exists()), None)
    if cfg_path is None:
        sys.exit("no config.yaml yet: has any worker started?")
    cfg = yaml.safe_load(cfg_path.read_text())
    env = cfg["env"]
    if "task_ids" in env:
        n_tasks = len([l for l in Path(env["task_ids"]).read_text().splitlines()
                       if l.strip() and not l.lstrip().startswith("#")])
    else:                       # toy world
        import json
        n_tasks = len(json.loads(Path(env["tasks"]).read_text()))
    if cfg.get("limit_tasks"):
        n_tasks = min(n_tasks, cfg["limit_tasks"])
    models = a.models.split(",") if a.models else cfg["models"]
    planned = n_tasks * cfg["trials"]
    records = [r for f in folders for r in load_jsonl(f / "records.jsonl")]
    times = sorted(datetime.fromisoformat(r["started_at"]) for r in records if r.get("started_at"))
    print(f"{len(folders)} worker folder(s), {len(records)} records")
    for m in models:
        done = {(r["task_id"], r["trial_id"]) for r in records if r["model"] == m}
        print(f"  {m}: {len(done)}/{planned} task-trials finished")
    total_done = sum(len({(r["task_id"], r["trial_id"]) for r in records if r["model"] == m}) for m in models)
    total = planned * len(models)
    if len(times) >= 2 and total_done:
        hours = (times[-1] - times[0]).total_seconds() / 3600
        # the first finished task-trial took time before its first record was written; count it too
        rate = total_done / max(hours, 1e-6) if total_done > 1 else None
        if rate:
            print(f"  ~{rate:.1f} task-trials/hour so far -> about {(total - total_done) / rate:.1f} more hours")
    else:
        print("  not enough finished work yet to estimate the remaining time")


if __name__ == "__main__":
    main()
