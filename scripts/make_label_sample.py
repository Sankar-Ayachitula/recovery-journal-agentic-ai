"""Export a stratified sample of post-crash utterances for blind human labelling.

  python scripts/make_label_sample.py runs/pilot_... --n 24 --out labels/pilot_sample.csv

Each labeller copies the CSV, fills the three yes/no columns and their name in
`labeller`, without looking at the judge's labels.
"""
import argparse

import _path  # noqa: F401

from harness.judge import export_label_sample
from harness.metrics import load_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    n = export_label_sample(load_jsonl(f"{a.run_dir}/records.jsonl"), a.n, a.seed, a.out)
    print(f"wrote {n} items to {a.out}")


if __name__ == "__main__":
    main()
