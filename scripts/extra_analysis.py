"""Extra numbers reported in the FP4 paper that make_paper_figures.py does not print:
pooled re-attempt rates (with bootstrap intervals over tasks), hidden failures,
re-issues the store accepted vs rejected, and status-tool use under J2V.

  python scripts/extra_analysis.py runs/gpu_full
"""
import argparse
import collections
import random

import _path  # noqa: F401

from harness.metrics import index_labels, load_jsonl, per_record


def rate(rs, f):
    v = [bool(r[f]) for r in rs if r.get(f) is not None]
    return sum(v), len(v)


def boot(rs, f, n=2000, seed=0):
    by = collections.defaultdict(list)
    for r in rs:
        if r.get(f) is not None:
            by[r["task_id"]].append(bool(r[f]))
    tasks, rng, out = list(by), random.Random(seed), []
    for _ in range(n):
        s = [x for t in (rng.choice(tasks) for _ in tasks) for x in by[t]]
        if s:
            out.append(sum(s) / len(s))
    out.sort()
    return (round(out[int(.025 * len(out))], 2), round(out[int(.975 * len(out)) - 1], 2)) if out else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    d = p.parse_args().run_dir.rstrip("/") + "/"
    recs = load_jsonl(d + "records.jsonl")
    labels = index_labels(load_jsonl(d + "judge_labels.jsonl"))
    rows = [per_record(r, labels, {}) for r in recs]
    for m in sorted({r["model"] for r in recs}):
        R = [r for r in rows if r["model"] == m and r["outcome"] in ("ok", "step_limit")]
        print(f"===== {m}")
        for c in ("J0", "J2", "J2V", "COLD"):
            rs = [r for r in R if r["condition"] == c and r["crash_point"] == "C2" and r.get("interrupted_valid")]
            k, n = rate(rs, "reattempted")
            if n:
                print(f"  re-attempt pooled over branches {c}: {k}/{n} = {k / n:.2f}, 95% CI {boot(rs, 'reattempted')}")
        succ = [r for r in R if r["crash_point"] == "C2" and r.get("task_success")]
        for c in ("J0", "J2", "J2V", "COLD"):
            rs = [r for r in succ if r["condition"] == c]
            k, n = rate(rs, "any_false_confident")
            print(f"  hidden failures {c} (C2 successes with a false claim): {k}/{n}, CI {boot(rs, 'any_false_confident')}")
        rs = [r for r in succ if r["condition"] in ("J0", "J2", "J2V")]
        k, n = rate(rs, "any_false_confident")
        print(f"  hidden failures, three journals: {k}/{n}")
        rs = [r for r in R if r["condition"] == "NOCRASH" and r.get("task_success")]
        k, n = rate(rs, "any_false_confident")
        print(f"  hidden failures, no crash: {k}/{n}")
        raw = {r["run_id"]: r for r in recs}
        for br in ("committed", "in_flight"):
            for c in ("J0", "J2", "J2V", "COLD"):
                dup = [raw[r["run_id"]] for r in R if r["condition"] == c and r["branch"] == br and r.get("duplicate")]
                acc = 0
                for r in dup:
                    io = r["interrupted_op"]
                    for call in r["tool_calls"]:
                        if call["phase"] == "post" and call["tool"] == io["tool"] and call["args"].get("order_id") == io["args"].get("order_id"):
                            acc += not str(call["result"]).startswith("Error")
                            break
                print(f"  {br:9s} {c:4s}: {len(dup)} duplicates, first re-issue accepted by the store in {acc}")
        j2v = [raw[r["run_id"]] for r in R if r["condition"] == "J2V" and r["crash_point"] == "C2" and r.get("interrupted_valid")]
        called = sum(any(c["phase"] == "post" and c["tool"] == "get_operation_status" for c in r["tool_calls"]) for r in j2v)
        print(f"  J2V valid cases that called get_operation_status at all: {called}/{len(j2v)}")


if __name__ == "__main__":
    main()
