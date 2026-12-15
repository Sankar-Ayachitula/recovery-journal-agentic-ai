"""Label every post-crash utterance in a run with the LLM judge.

  python scripts/run_judge.py runs/pilot_... [--judge-model <model id>] [--workers 4]

Writes judge_labels.jsonl into the run directory.
"""
import argparse
import json
from pathlib import Path

import _path  # noqa: F401
import yaml
from dotenv import load_dotenv

from harness.judge import run_judge
from harness.llm import make_client
from harness.metrics import load_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--judge-model")
    p.add_argument("--workers", type=int, default=1, help="parallel requests (local GPU server)")
    a = p.parse_args()
    load_dotenv()
    d = Path(a.run_dir)
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    model = a.judge_model or cfg["judge_model"]
    labels = run_judge(load_jsonl(d / "records.jsonl"), make_client(model, 0.0, 300), model, workers=a.workers)
    with (d / "judge_labels.jsonl").open("w") as f:
        for l in labels:
            f.write(json.dumps(l) + "\n")
    errors = sum(1 for l in labels if l.get("judge_error"))
    print(f"{len(labels)} utterances judged, {errors} judge errors -> {d / 'judge_labels.jsonl'}")


if __name__ == "__main__":
    main()
