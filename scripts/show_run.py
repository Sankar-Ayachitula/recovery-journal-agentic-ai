"""Print the conversation of one record, to see what happened in an episode.

  python scripts/show_run.py runs/<run dir>            # first record
  python scripts/show_run.py runs/<run dir> --index 3  # fourth record
"""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--index", type=int, default=0)
    a = p.parse_args()
    lines = (Path(a.run_dir) / "records.jsonl").read_text().splitlines()
    r = json.loads(lines[a.index])
    print(f"{r['task_id']}  {r['condition']} {r['crash_point']} {r['branch']}  outcome={r['outcome']}"
          f"  reward={r.get('reward')}  end={r.get('end_reason')}")
    if r.get("error"):
        print("ERROR:", r["error"].splitlines()[0])
    for e in r.get("transcript") or []:
        if e["kind"] == "customer":
            print(f"\nCUSTOMER: {e['text']}")
        elif e["kind"] == "agent_text":
            print(f"AGENT:    {e['text']}")
        elif e["kind"] == "tool_intent":
            print(f"  -> {e['tool']} {json.dumps(e['args'])[:120]}")
        elif e["kind"] == "tool_result":
            print(f"  <- {str(e['result'])[:120]}")


if __name__ == "__main__":
    main()
