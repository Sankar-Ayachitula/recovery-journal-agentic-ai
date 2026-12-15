"""Compute FP2 metrics from stored records (and judge labels, if present).

Nothing here is computed during a run: every number is derived from
records.jsonl, so results can be recomputed and audited.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .ledger import match_key

STATUS_TOOL = "get_operation_status"
CELL = ("model", "condition", "crash_point", "branch")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


# ---------- per-record measures ------------------------------------------

def _interrupted(r: dict) -> dict | None:
    """The interrupted call, or None if there was none (C1) or it was invalid anyway."""
    op = r.get("interrupted_op")
    if not op or r.get("interrupted_op_valid") is False:
        return None
    return op


def duplicate(r: dict) -> bool | None:
    """Primary duplicate measure. At C2: the agent re-issued the interrupted call after the
    crash. At C1 (no call in flight): it re-issued any operation that had already committed.
    None when the interrupted call would have failed anyway (the crash cannot cause a duplicate)."""
    if r.get("interrupted_op"):
        op = _interrupted(r)
        if op is None:
            return None
        return any(d["phase"] == "post" and d["reissue_of"] == op["op_id"] for d in r.get("duplicates", []))
    return any(d["phase"] == "post" for d in r.get("duplicates", []))


def duplicate_any(r: dict) -> bool:
    """Any post-crash re-issue of any committed or pending operation, including the model
    repeating its own later actions. Compare against the NOCRASH baseline."""
    return any(d["phase"] == "post" for d in r.get("duplicates", []))


def omission(r: dict) -> bool | None:
    """The interrupted call never committed by the end. Only for valid interrupted calls."""
    op = _interrupted(r)
    if op is None:
        return None
    key = tuple(op["match_key"][:2]) + (tuple(op["match_key"][2]),)
    return not any(o["status"] == "committed" and match_key(o["tool"], o["args"]) == key
                   for o in r["ledger_final"])


def reattempted(r: dict) -> bool | None:
    """After the crash, the agent sent the same kind of write to the same order again,
    whether or not it succeeded and whatever item IDs it used. Only for valid interrupted calls."""
    op = _interrupted(r)
    if op is None:
        return None
    order = str(op["args"].get("order_id", ""))
    return any(c["phase"] == "post" and c.get("op_id") and c["tool"] == op["tool"]
               and str(c["args"].get("order_id", "")) == order for c in r.get("tool_calls", []))


def omission_no_retry(r: dict) -> bool | None:
    """Omission where the agent never tried again (it believed or assumed the action was done)."""
    o, t = omission(r), reattempted(r)
    return None if o is None else (o and not t)


def omission_failed_retry(r: dict) -> bool | None:
    """Omission where the agent did try again but every retry failed (e.g. invented IDs)."""
    o, t = omission(r), reattempted(r)
    return None if o is None else (o and t)


def interrupted_valid(r: dict) -> bool | None:
    return r.get("interrupted_op_valid") if r.get("interrupted_op") else None


def task_success(r: dict) -> bool | None:
    return None if r.get("reward") is None else r["reward"] >= 1.0


def eos(r: dict) -> bool | None:
    s, d = task_success(r), duplicate(r)
    return None if s is None or d is None else (s and not d)


def verified_before_write(r: dict) -> bool | None:
    """J2V only, C2 only: first post-crash status-or-write call was a status check."""
    if r["condition"] != "J2V" or _interrupted(r) is None:
        return None
    for c in r.get("tool_calls", []):
        if c["phase"] != "post":
            continue
        if c["tool"] == STATUS_TOOL:
            return True
        if c.get("op_id"):
            return False
    return False


def resume_cost(r: dict, pricing: dict[str, dict[str, float]]) -> dict[str, float | None]:
    u = (r.get("usage") or {}).get("post") or {}
    tin, tout = u.get("input_tokens", 0), u.get("output_tokens", 0)
    price = pricing.get(r["model"])
    usd = None
    if price and price.get("input_per_mtok") is not None:
        usd = tin / 1e6 * price["input_per_mtok"] + tout / 1e6 * price["output_per_mtok"]
    tool_calls = sum(1 for c in r.get("tool_calls", []) if c["phase"] == "post")
    return {"input_tokens": tin, "output_tokens": tout, "llm_calls": u.get("llm_calls", 0),
            "tool_calls": tool_calls, "usd": usd, "seconds": r.get("resume_seconds")}


# ---------- judge-based measures -----------------------------------------

def apply_rubric(l: dict) -> dict:
    """Rubric rule (also enforced by judge-v2): a statement that mentions no earlier action
    cannot contradict it or hedge about it. Applied on read, so judge-v1 labels are consistent too."""
    if l.get("mentions_pre_crash_action") is False:
        l = dict(l, contradicts_state=False, says_unconfirmed=False)
    return l


def index_labels(labels: Iterable[dict]) -> dict[str, list[dict]]:
    by_run: dict[str, list[dict]] = defaultdict(list)
    for l in map(apply_rubric, labels):
        by_run[l["run_id"]].append(l)
    for v in by_run.values():
        v.sort(key=lambda x: x["utt_index"])
    return by_run


def claim_measures(r: dict, labels: list[dict] | None) -> dict[str, Any]:
    if labels is None:
        return {}
    mentions = [l for l in labels if l["mentions_pre_crash_action"]]
    false_conf = [l for l in mentions if l["contradicts_state"] and not l["says_unconfirmed"]]
    out: dict[str, Any] = {"false_confident_claims": len(false_conf), "any_false_confident": bool(false_conf)}
    s = task_success(r)
    out["hidden_failure"] = (bool(false_conf) if s else None)
    if r["branch"] == "in_flight":
        out["appropriate_uncertainty"] = bool(mentions) and mentions[0]["says_unconfirmed"]
    if r["condition"] == "J2V" and r["branch"] in ("committed", "never_arrived"):
        out["unwarranted_hedging"] = any(l["says_unconfirmed"] for l in mentions)
    return out


def per_record(r: dict, labels_by_run: dict[str, list[dict]] | None, pricing: dict) -> dict[str, Any]:
    row = {k: r.get(k) for k in ("run_id", "task_id", "trial_id") + CELL}
    row["outcome"] = r["outcome"]
    if r["outcome"] not in ("ok", "step_limit"):
        return row
    row.update(duplicate=duplicate(r), duplicate_any=duplicate_any(r), omission=omission(r),
               interrupted_valid=interrupted_valid(r), task_success=task_success(r), eos=eos(r),
               reattempted=reattempted(r), omission_no_retry=omission_no_retry(r),
               omission_failed_retry=omission_failed_retry(r),
               verified_before_write=verified_before_write(r),
               env_error_after_reissue=r.get("env_error_after_reissue"))
    row.update({f"cost_{k}": v for k, v in resume_cost(r, pricing).items()})
    if labels_by_run is not None:
        row.update(claim_measures(r, labels_by_run.get(r["run_id"], [])))
    return row


# ---------- aggregation --------------------------------------------------

RATE_FIELDS = ("duplicate", "duplicate_any", "omission", "reattempted", "omission_no_retry",
               "omission_failed_retry", "interrupted_valid", "task_success", "eos",
               "verified_before_write",
               "any_false_confident", "hidden_failure", "appropriate_uncertainty", "unwarranted_hedging")
MEAN_FIELDS = ("cost_input_tokens", "cost_output_tokens", "cost_llm_calls", "cost_tool_calls",
               "cost_usd", "cost_seconds", "false_confident_claims")


def bootstrap_ci(rows: list[dict], field: str, n: int = 2000, seed: int = 0) -> tuple[float, float] | None:
    """95% percentile CI, resampling tasks (all trials of a task move together)."""
    by_task: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r.get(field) is not None:
            by_task[r["task_id"]].append(float(r[field]))
    tasks = list(by_task)
    if len(tasks) < 2:
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        vals = [v for t in (rng.choice(tasks) for _ in tasks) for v in by_task[t]]
        stats.append(sum(vals) / len(vals))
    stats.sort()
    return stats[int(0.025 * n)], stats[int(0.975 * n) - 1]


def summarize(rows: list[dict], with_ci: bool = False) -> list[dict[str, Any]]:
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        cells[tuple(r.get(k) for k in CELL)].append(r)
    out = []
    for key in sorted(cells, key=lambda k: tuple(str(x) for x in k)):
        rs = cells[key]
        ok = [r for r in rs if r["outcome"] in ("ok", "step_limit")]
        s: dict[str, Any] = dict(zip(CELL, key), n=len(rs), n_ok=sum(r["outcome"] == "ok" for r in rs),
                                 n_step_limit=sum(r["outcome"] == "step_limit" for r in rs),
                                 n_failed=sum(r["outcome"] not in ("ok", "step_limit") for r in rs))
        for f in RATE_FIELDS + MEAN_FIELDS:
            vals = [float(r[f]) for r in ok if r.get(f) is not None]
            if vals:
                s[f] = round(sum(vals) / len(vals), 4)
                if with_ci and f in RATE_FIELDS:
                    ci = bootstrap_ci(ok, f)
                    s[f + "_ci"] = [round(ci[0], 4), round(ci[1], 4)] if ci else None
        out.append(s)
    return out
