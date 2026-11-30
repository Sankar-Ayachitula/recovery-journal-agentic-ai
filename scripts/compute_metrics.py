"""Compute FP2 metrics from a run directory.

  python scripts/compute_metrics.py runs/pilot_20261120-101500
  python scripts/compute_metrics.py runs/pilot_... --ci            # add task-level bootstrap CIs

Writes per_record.csv, summary.csv and summary.json into the run directory.
Judge-based measures appear only if judge_labels.jsonl exists there.
"""
import argparse
import csv
import json
from pathlib import Path

import _path  # noqa: F401
import yaml

from harness.metrics import load_jsonl, per_record, index_labels, summarize


def write_csv(path, rows):
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("model", "condition", "crash_point", "branch"), k))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--ci", action="store_true")
    a = p.parse_args()
    d = Path(a.run_dir)
    records = load_jsonl(d / "records.jsonl")
    cfg = yaml.safe_load((d / "config.yaml").read_text()) if (d / "config.yaml").exists() else {}
    labels_path = d / "judge_labels.jsonl"
    labels = index_labels(load_jsonl(labels_path)) if labels_path.exists() else None
    rows = [per_record(r, labels, cfg.get("pricing") or {}) for r in records]
    summary = summarize(rows, with_ci=a.ci)
    write_csv(d / "per_record.csv", rows)
    write_csv(d / "summary.csv", summary)
    (d / "summary.json").write_text(json.dumps(summary, indent=2))
    outcomes = {}
    for r in rows:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    print(f"{len(rows)} records, outcomes: {outcomes}")
    cols = ["model", "condition", "crash_point", "branch", "n", "n_failed", "interrupted_valid", "duplicate",
            "duplicate_any", "omission", "eos", "task_success"]
    print("  ".join(f"{c:>13}" for c in cols))
    for s in summary:
        print("  ".join(f"{str(s.get(c, '')):>13}" for c in cols))
    print(f"wrote {d / 'summary.csv'}")


if __name__ == "__main__":
    main()
