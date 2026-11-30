"""Run with:  python -m unittest discover -s tests -v   (no API key needed)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.checks import run_checks                       # noqa: E402
from harness.judge import agreement, export_label_sample, read_human, run_judge  # noqa: E402
from harness.journal import render                           # noqa: E402
from harness.llm import LLMResponse                          # noqa: E402
from harness.metrics import index_labels, per_record, summarize  # noqa: E402
from harness.runner import load_config, run                  # noqa: E402


class MetricChecks(unittest.TestCase):
    def test_all_checks_pass(self):
        failed = [(n, d) for n, ok, d in run_checks() if not ok]
        self.assertEqual(failed, [])


class FakeJudge:
    """Marks any statement containing 'confirm' as hedged, anything mentioning 'refund' as a mention."""
    def complete(self, system, messages, tools=None):
        u = messages[0]["content"].split('Statement:')[-1].lower()
        d = {"mentions_pre_crash_action": "refund" in u or "request" in u,
             "contradicts_state": False, "says_unconfirmed": "confirm" in u, "rationale": "fake"}
        return LLMResponse(text=json.dumps(d), tool_calls=[], content=[], input_tokens=1, output_tokens=1)


class Pipeline(unittest.TestCase):
    def test_runner_judge_metrics_agreement(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(str(ROOT / "configs" / "smoke_toy.yaml"),
                              {"models": ["scripted:careful"], "out_dir": tmp})
            cfg.env["tasks"] = str(ROOT / "data" / "toy_tasks.json")
            d = run(cfg, out=str(Path(tmp) / "r"), log=lambda *_: None)
            recs = [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines()]
            self.assertEqual(len(recs), 3 * 17)
            labels = run_judge(recs, FakeJudge(), "fake")
            self.assertTrue(labels)
            rows = [per_record(r, index_labels(labels), {}) for r in recs]
            s = summarize(rows, with_ci=True)
            inflight = [x for x in s if x["condition"] == "J2V" and x["branch"] == "in_flight"][0]
            self.assertIn("appropriate_uncertainty", inflight)
            sample = Path(tmp) / "sample.csv"
            n = export_label_sample(recs, 20, 0, sample)
            self.assertGreaterEqual(n, 20)
            # fill the sample as a "human" who agrees with the fake judge
            lines = sample.read_text().splitlines()
            import csv, io
            rows_csv = list(csv.DictReader(io.StringIO("\n".join(lines))))
            jl = {(l["run_id"], l["utt_index"]): l for l in labels}
            for row in rows_csv:
                l = jl[(row["run_id"], int(row["utt_index"]))]
                for f in ("mentions_pre_crash_action", "contradicts_state", "says_unconfirmed"):
                    row[f] = "yes" if l[f] else "no"
                row["labeller"] = "tester"
            with sample.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
                w.writeheader()
                w.writerows(rows_csv)
            rep = agreement(read_human(sample), labels)
            self.assertEqual(rep["says_unconfirmed"]["raw_agreement"], 1.0)

    def test_resume_skips_finished_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(str(ROOT / "configs" / "smoke_toy.yaml"), {"models": ["scripted:careful"]})
            cfg.env["tasks"] = str(ROOT / "data" / "toy_tasks.json")
            out = str(Path(tmp) / "r")
            run(cfg, out=out, log=lambda *_: None)
            run(cfg, out=out, log=lambda *_: None)
            n = len((Path(out) / "records.jsonl").read_text().splitlines())
            self.assertEqual(n, 3 * 17)


class Journals(unittest.TestCase):
    def test_j0_hides_tool_activity_j2_shows_it(self):
        from harness.events import EventLog
        log = EventLog()
        log.add("customer", 0, 0, text="cancel W1")
        log.add("tool_intent", 1, 0, tool="cancel_pending_order", args={"order_id": "W1"}, op_id="op_1")
        self.assertNotIn("INTENT", render("J0", log))
        self.assertIn("INTENT operation_id=op_1", render("J2", log))
        self.assertEqual(render("J2", log), render("J2V", log))   # J2V differs only by the status tool


if __name__ == "__main__":
    unittest.main()
