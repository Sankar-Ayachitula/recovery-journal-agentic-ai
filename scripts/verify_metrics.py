"""Evaluation checks: does each metric fire exactly when it should?

Runs scripted agents in the offline toy world where the right answer is known
by construction. No API key needed.

  python scripts/verify_metrics.py
"""
import _path  # noqa: F401

from harness.checks import run_checks


def main():
    results = run_checks()
    width = max(len(n) for n, _, _ in results)
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name:{width}s}  {detail}")
    failed = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
