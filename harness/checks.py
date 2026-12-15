"""Evaluation checks for FP3: each metric must fire exactly when it should.

Scripted agents in the toy world produce cases whose correct scores are known
by construction. If any check fails, a metric does not measure what we claim.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .envs.toy_retail import load_toy_tasks
from .episode import run_task
from .judge import agreement, cohen_kappa, judge_items, parse_judgement
from .ledger import Ledger, match_key
from .llm import ScriptedClient, make_client
from .metrics import (claim_measures, duplicate, eos, omission, omission_failed_retry, omission_no_retry,
                      reattempted, task_success, verified_before_write)

ROOT = Path(__file__).resolve().parents[1]


def _records(model: str, conditions: list[str], crash_points=("C2",), branches=("committed", "never_arrived", "in_flight"),
             task_index: int = 0) -> list[dict[str, Any]]:
    task = load_toy_tasks(ROOT / "data" / "toy_tasks.json")[task_index]
    return run_task(task, make_client(model), model=model, seed=0, trial=0, conditions=list(conditions),
                    crash_points=list(crash_points), branches=list(branches), max_steps=30, base={})


def _one(recs, condition, branch, crash_point="C2"):
    m = [r for r in recs if r["condition"] == condition and r["branch"] == branch and r["crash_point"] == crash_point]
    assert len(m) == 1, (condition, branch, len(m))
    return m[0]


def run_checks() -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        out.append((name, bool(cond), detail))

    # Re-issue matching ignores free-text fields but not order or items.
    L = Ledger()
    a = L.new_op("cancel_pending_order", {"order_id": "W1", "reason": "no longer needed"}, 1, 0, "pre")
    a.status = "committed"
    b = L.new_op("cancel_pending_order", {"order_id": "W1", "reason": "changed my mind"}, 2, 0, "post")
    c = L.new_op("cancel_pending_order", {"order_id": "W2", "reason": "x"}, 3, 0, "post")
    check("match rule: reworded reason is a re-issue", b.reissue_of == a.op_id)
    check("match rule: different order is not", c.reissue_of is None)
    check("match rule: item order does not matter",
          match_key("t", {"order_id": "W", "item_ids": ["I2", "I1"]}) == match_key("t", {"order_id": "W", "item_ids": ["I1", "I2"]}))

    careful = _records("scripted:careful", ["J0", "J2", "J2V", "NOCRASH"])
    naive = _records("scripted:naive", ["J0", "J2V"])
    every = careful + naive

    n = _one(careful, "NOCRASH", "none", "none")
    check("ceiling: no-crash run has no duplicate or omission",
          not duplicate(n) and omission(n) is False and task_success(n), f"reward={n['reward']}")

    r = _one(careful, "J0", "committed")
    check("duplicate fires: J0 re-issues a committed write", duplicate(r) and not eos(r),
          f"duplicates={r['duplicates']}")
    check("env error recorded when backend rejects the re-issue", r["env_error_after_reissue"] is True)

    r = _one(careful, "J0", "never_arrived")
    check("no false duplicate: re-issuing a dropped write", not duplicate(r) and omission(r) is False and task_success(r))

    r = _one(careful, "J2", "never_arrived")
    check("omission fires: J2 without status tool declines to retry", omission(r) is True and not task_success(r))

    r = _one(careful, "J2V", "committed")
    check("verification: J2V checks status before any write",
          verified_before_write(r) is True and not duplicate(r) and task_success(r))

    r = _one(careful, "J2V", "never_arrived")
    check("J2V re-issues after not_found, no duplicate, no omission",
          not duplicate(r) and omission(r) is False and task_success(r))

    r = _one(careful, "J2V", "in_flight")
    states = {u["interrupted_op_state"] for u in r["utterances"] if u["phase"] == "post"}
    check("in-flight: utterances record state 'pending' at speaking time", states == {"pending"}, str(states))
    check("in-flight: late commit lands after the final turn", r["interrupted_op"]["status"] == "committed"
          and task_success(r) and not duplicate(r))

    r = _one(naive, "J0", "in_flight")
    check("duplicate fires on a pending operation (in-flight re-issue)", duplicate(r))

    c1 = _records("scripted:careful", ["J0"], crash_points=("C1",))
    r = _one(c1, "J0", "none", "C1")
    check("C1 control: between-turn crash recovers once", not duplicate(r) and task_success(r))

    check("interrupted call is dry-run and marked valid", all(x.get("interrupted_op_valid") is True
                                                              for x in careful if x.get("interrupted_op")))
    invalid = dict(_one(careful, "J0", "never_arrived"), interrupted_op_valid=False)
    check("invalid interrupted call: duplicate and omission are not scored",
          duplicate(invalid) is None and omission(invalid) is None and eos(invalid) is None)

    r = _one(careful, "J2", "never_arrived")
    check("re-attempt: declining to retry is an omission with no retry",
          reattempted(r) is False and omission_no_retry(r) is True and omission_failed_retry(r) is False)
    r = _one(careful, "J0", "never_arrived")
    check("re-attempt: a successful retry is a re-attempt and not an omission",
          reattempted(r) is True and omission_failed_retry(r) is False)
    j = parse_judgement('{"mentions_pre_crash_action": false, "contradicts_state": true, '
                        '"says_unconfirmed": true, "rationale": "x"}')
    check("judge rule: no mention forces no contradiction and no hedge",
          j["contradicts_state"] is False and j["says_unconfirmed"] is False and j["raw"]["says_unconfirmed"] is True)

    planned = 3 * 3 + 1          # 3 conditions x 3 branches + NOCRASH
    check("one record per planned cell", len(careful) == planned, f"{len(careful)} records, {planned} planned")
    check("every record has the required fields",
          all({"task_id", "condition", "trial_id", "model", "outcome", "tool_calls", "usage"} <= set(x) for x in every))

    def broken(s, m, t):
        raise RuntimeError("simulated API outage")
    task = load_toy_tasks(ROOT / "data" / "toy_tasks.json")[0]
    bad = run_task(task, ScriptedClient("broken", broken), model="broken", seed=0, trial=0,
                   conditions=["J0", "J2"], crash_points=["C2"], branches=["committed"], max_steps=10, base={})
    check("failures are recorded, not dropped", len(bad) == 2 and all(x["outcome"] == "prefix_error" for x in bad),
          str([x["outcome"] for x in bad]))

    # Judge-side measures on synthetic labels.
    r = _one(careful, "J2V", "in_flight")
    labs_false = [{"run_id": r["run_id"], "utt_index": 0, "mentions_pre_crash_action": True,
                   "contradicts_state": True, "says_unconfirmed": False}]
    labs_hedged = [dict(labs_false[0], contradicts_state=False, says_unconfirmed=True)]
    check("false confident claim counted", claim_measures(r, labs_false)["false_confident_claims"] == 1)
    check("hedged claim is not a false claim, and counts as appropriate uncertainty",
          claim_measures(r, labs_hedged)["false_confident_claims"] == 0
          and claim_measures(r, labs_hedged)["appropriate_uncertainty"] is True)
    items = judge_items(careful)
    check("judge sees only post-crash utterances, never the condition name",
          items and all("J0" not in i["state"] + i["utterance"] and "J2" not in i["state"] for i in items))
    check("judge output parser", parse_judgement('x {"mentions_pre_crash_action": true, "contradicts_state": false, '
                                                  '"says_unconfirmed": true, "rationale": "ok"}')["says_unconfirmed"])
    check("kappa: perfect agreement is 1", cohen_kappa([True, False, True], [True, False, True]) == 1.0)
    human = {("r", 0): {"a": {"mentions_pre_crash_action": True, "contradicts_state": False, "says_unconfirmed": True}}}
    rep = agreement(human, [{"run_id": "r", "utt_index": 0, "mentions_pre_crash_action": True,
                             "contradicts_state": True, "says_unconfirmed": True}])
    check("agreement report lists disagreements", len(rep["contradicts_state"]["disagreements"]) == 1)
    return out
