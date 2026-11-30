"""Compare judge labels with human labels (Cohen's kappa, raw agreement, disagreements).

  python scripts/judge_agreement.py runs/pilot_... labels/pilot_sample_alice.csv labels/pilot_sample_bob.csv
"""
import argparse
import json
from pathlib import Path

import _path  # noqa: F401

from harness.judge import agreement, read_human
from harness.metrics import load_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("human_csv", nargs="+")
    a = p.parse_args()
    human = read_human(a.human_csv)
    report = agreement(human, load_jsonl(Path(a.run_dir) / "judge_labels.jsonl"))
    out = Path(a.run_dir) / "judge_agreement.json"
    out.write_text(json.dumps(report, indent=2))
    for fld, r in report.items():
        print(f"{fld:28s} n={r['n_judge_human']:3d} agree={r['raw_agreement']} "
              f"kappa(judge,human)={r['kappa_judge_human']} kappa(human,human)={r['kappa_human_human']} "
              f"disagreements={len(r['disagreements'])}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
