"""Numbers for the FP3 pilot section and the FP4 cost estimate.

  python scripts/pilot_report.py runs/pilot_... [--full-config configs/full.yaml]

Reports run counts and failures, primary metrics per condition and branch,
mean time and tokens per resumed episode, and extrapolates cost to the full grid.
All figures come from the stored records.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import _path  # noqa: F401
import yaml

from harness.metrics import load_jsonl, per_record, index_labels, summarize


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--full-config", default="configs/full.yaml")
    a = p.parse_args()
    d = Path(a.run_dir)
    recs = load_jsonl(d / "records.jsonl")
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    lab_path = d / "judge_labels.jsonl"
    labels = index_labels(load_jsonl(lab_path)) if lab_path.exists() else None
    rows = [per_record(r, labels, cfg.get("pricing") or {}) for r in recs]

    outcomes = defaultdict(int)
    for r in rows:
        outcomes[r["outcome"]] += 1
    tasks = sorted({r["task_id"] for r in recs})
    print(f"Tasks: {len(tasks)}   Records (resumed episodes): {len(recs)}   Outcomes: {dict(outcomes)}")

    print("\nPrimary metrics by condition / crash point / branch")
    cols = ["model", "condition", "crash_point", "branch", "n", "n_failed", "duplicate", "omission",
            "eos", "task_success", "verified_before_write", "any_false_confident", "appropriate_uncertainty"]
    print(" | ".join(cols))
    for s in summarize(rows):
        print(" | ".join(fmt(s.get(c)) for c in cols))

    # Cost per task-trial = one prefix + every resume. Prefix usage is shared, so count it once per group.
    groups = defaultdict(list)
    for r in recs:
        groups[(r["task_id"], r["model"], r["trial_id"])].append(r)
    prefix_tok = [g[0].get("prefix_usage", {}).get("input_tokens", 0) + g[0].get("prefix_usage", {}).get("output_tokens", 0)
                  for g in groups.values()]
    resume_tok = [((r.get("usage") or {}).get("post") or {}).get("input_tokens", 0)
                  + ((r.get("usage") or {}).get("post") or {}).get("output_tokens", 0) for r in recs if r.get("usage")]
    prefix_s = [g[0].get("prefix_seconds") for g in groups.values()]
    resume_s = [r.get("resume_seconds") for r in recs]
    usd = [row.get("cost_usd") for row in rows]
    print("\nPer episode")
    print(f"  mean prefix tokens (once per task-trial): {fmt(mean(prefix_tok), 0)}   mean prefix time: {fmt(mean(prefix_s), 2)} s")
    print(f"  mean resume tokens: {fmt(mean(resume_tok), 0)}   mean resume time: {fmt(mean(resume_s), 2)} s")
    print(f"  mean resume cost: {fmt(mean(usd), 4)} USD" + ("" if mean(usd) is not None else "  (fill `pricing` in the config)"))
    cust = [sum((r.get("customer_usage") or {}).get(k, 0) for k in ("input_tokens", "output_tokens")) for r in recs]
    if any(cust):
        print(f"  mean simulated-customer tokens per record (prefix + resume): {fmt(mean(cust), 0)}")
    total_tok = sum(prefix_tok) + sum(resume_tok)
    print(f"  total tokens this run: {total_tok}")

    if labels is not None:
        n_lab = sum(len(v) for v in labels.values())
        print(f"\nJudge labels: {n_lab} utterances (see judge_agreement.json for human agreement)")

    full = yaml.safe_load(Path(a.full_config).read_text())
    n_tasks_full = len([l for l in Path(full["env"]["task_ids"]).read_text().splitlines()
                        if l.strip() and not l.startswith("#")]) or 20
    cells_per_group = sum(3 if cp == "C2" else 1 for cp in full["crash_points"]) * \
        len([c for c in full["conditions"] if c != "NOCRASH"]) + ("NOCRASH" in full["conditions"])
    n_groups = n_tasks_full * full["trials"] * len(full["models"])
    est_tok = n_groups * mean(prefix_tok or [0]) + n_groups * cells_per_group * (mean(resume_tok) or 0)
    print(f"\nFP4 extrapolation ({a.full_config}): {n_groups} task-trial-model groups x {cells_per_group} resumes "
          f"= {n_groups * cells_per_group} records, ~{est_tok:,.0f} tokens"
          " (assumes pilot model mix; Sonnet episodes cost more per token)")
    (d / "pilot_report.json").write_text(json.dumps({"outcomes": outcomes, "n_tasks": len(tasks), "records": len(recs),
                                                     "mean_prefix_tokens": mean(prefix_tok), "mean_resume_tokens": mean(resume_tok),
                                                     "mean_prefix_seconds": mean(prefix_s), "mean_resume_seconds": mean(resume_s),
                                                     "mean_resume_usd": mean(usd), "fp4_records": n_groups * cells_per_group,
                                                     "fp4_tokens_estimate": est_tok}, indent=2))


if __name__ == "__main__":
    main()
