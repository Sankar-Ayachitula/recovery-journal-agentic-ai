"""Merge the run folders of parallel workers (shards) into one run folder.

  python scripts/merge_runs.py runs/gpu_full runs/gpu_full/shard*

Copies config.yaml from the first shard, concatenates records.jsonl (dropping any
record that appears twice, e.g. after a restart), and writes a manifest listing the
sources. Then run the judge and the figure script on the merged folder as usual.
"""
import argparse
import json
import shutil
from pathlib import Path

import _path  # noqa: F401

from harness.metrics import load_jsonl

KEY = ("task_id", "model", "trial_id", "condition", "crash_point", "branch")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("shards", nargs="+")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shards = [Path(s) for s in a.shards if (Path(s) / "records.jsonl").exists()]
    if not shards:
        raise SystemExit("no shard folder with a records.jsonl found")
    shutil.copy(shards[0] / "config.yaml", out / "config.yaml")
    seen, merged, dropped = set(), [], 0
    for s in shards:
        for r in load_jsonl(s / "records.jsonl"):
            k = tuple(r.get(x) for x in KEY)
            if k in seen:
                dropped += 1
                continue
            seen.add(k)
            merged.append(r)
    with (out / "records.jsonl").open("w") as f:
        for r in merged:
            f.write(json.dumps(r) + "\n")
    manifests = [json.loads((s / "manifest.json").read_text()) for s in shards if (s / "manifest.json").exists()]
    (out / "manifest.json").write_text(json.dumps(
        {"merged_from": [str(s) for s in shards], "records": len(merged), "duplicates_dropped": dropped,
         "shard_manifests": manifests}, indent=2))
    tasks = {(r["task_id"], r["model"], r["trial_id"]) for r in merged}
    print(f"{len(merged)} records from {len(shards)} shards ({len(tasks)} task-model-trials, "
          f"{dropped} duplicates dropped) -> {out / 'records.jsonl'}")


if __name__ == "__main__":
    main()
