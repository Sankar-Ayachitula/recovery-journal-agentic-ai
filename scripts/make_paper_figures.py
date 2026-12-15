"""Make every table and figure in the FP4 paper from stored records.

  python scripts/make_paper_figures.py runs/pilot_ollama_20261120-162142 --out paper
  python scripts/make_paper_figures.py runs/gpu_full --model ollama:qwen3:32b --out paper_32b

With several agent models in one run, pass --model (one output folder per model).

Reads records.jsonl (all trials), judge_labels.jsonl and, if given, human label CSVs.
Writes into --out:
  fig_effects.pdf/.png     duplicates and omissions (split by retry) per journal, Figure 2
  fig_claims.pdf/.png      false confident claims per journal and branch, Figure 3
  table_outcomes.tex       how episodes ended
  table_main.tex           main metrics per condition and branch, with k/n and 95% CIs
  table_c1.tex             between-turns crash (C1), if the run has one
  table_agreement.tex      judge-human agreement (if --human is given)
  numbers.json             every number quoted in the text
Rates are pooled over tasks and trials; CIs resample tasks (all trials of a task move together).
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from harness.judge import agreement, read_human  # noqa: E402
from harness.metrics import bootstrap_ci, index_labels, load_jsonl, per_record  # noqa: E402

JOURNALS = ["J0", "J2", "J2V"]
TABLE_CONDS = ["J0", "J2", "J2V", "COLD"]      # COLD rows appear only if the run has them
BRANCHES = ["committed", "never_arrived", "in_flight"]
BRANCH_NAME = {"committed": "committed", "never_arrived": "never arrived", "in_flight": "in flight"}
# categorical slots 1-3 of the reference palette, validated for CVD separation
COLOR = {"J0": "#257de0", "J2": "#f47230", "J2V": "#00b894"}
GRAY = "#6f6f6f"


def cell_rows(rows, condition, branch):
    return [r for r in rows if r["condition"] == condition and r["branch"] == branch
            and r["outcome"] in ("ok", "step_limit")]


def rate(rows, field):
    """(k, n, rate, ci) over rows where the field is defined."""
    vals = [r for r in rows if r.get(field) is not None]
    n = len(vals)
    k = sum(bool(r[field]) for r in vals)
    ci = bootstrap_ci(vals, field) if n else None
    return {"k": k, "n": n, "rate": (k / n if n else None), "ci": ci}


def fmt_rate(x):
    if x["n"] == 0:
        return "--"
    s = f"{x['rate']:.2f} ({x['k']}/{x['n']})"
    return s


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors="#444444", labelsize=8)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1.12)


def label(ax, x, y, text):
    ax.text(x, y + 0.03, text, ha="center", va="bottom", fontsize=7, color="#333333")


def fig_effects(rows, nocrash_dup, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    w = 0.26
    # (a) duplicates in the two branches where a re-issue is a duplicate
    ax = axes[0]
    for i, br in enumerate(["committed", "in_flight"]):
        for j, c in enumerate(JOURNALS):
            x = i + (j - 1) * (w + 0.02)
            d = rate(cell_rows(rows, c, br), "duplicate")
            if d["n"]:
                ax.bar(x, d["rate"], w, color=COLOR[c], edgecolor="white", linewidth=1)
                label(ax, x, d["rate"], f"{d['k']}/{d['n']}")
    if nocrash_dup["n"]:
        ax.axhline(nocrash_dup["rate"], color=GRAY, linestyle="--", linewidth=1)
    ax.set_xticks([0, 1], ["committed", "in flight"])
    ax.set_title("(a) Duplicate re-issue", fontsize=9, loc="left")
    ax.set_ylabel("share of valid crash cases", fontsize=8)
    style_axes(ax)
    # (b) never arrived: omission split by whether the agent retried
    ax = axes[1]
    for j, c in enumerate(JOURNALS):
        rs = cell_rows(rows, c, "never_arrived")
        a, b = rate(rs, "omission_no_retry"), rate(rs, "omission_failed_retry")
        if a["n"]:
            ax.bar(j, a["rate"], 0.6, color=COLOR[c], edgecolor="white", linewidth=1)
            ax.bar(j, b["rate"], 0.6, bottom=a["rate"], color=COLOR[c], alpha=0.45,
                   hatch="////", edgecolor="white", linewidth=1)
            label(ax, j, a["rate"] + b["rate"], f"{a['k'] + b['k']}/{a['n']}")
    ax.set_xticks(range(3), JOURNALS)
    ax.set_title("(b) Omission, never arrived", fontsize=9, loc="left")
    ax.bar(0, 0, color="#999999", label="never retried")
    ax.bar(0, 0, color="#999999", alpha=0.45, hatch="////", label="retried, all failed")
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    style_axes(ax)
    # (c) re-attempt rate in never arrived (the behavior behind (b))
    ax = axes[2]
    for j, c in enumerate(JOURNALS):
        d = rate(cell_rows(rows, c, "never_arrived"), "reattempted")
        if d["n"]:
            ax.bar(j, d["rate"], 0.6, color=COLOR[c], edgecolor="white", linewidth=1)
            label(ax, j, d["rate"], f"{d['k']}/{d['n']}")
    ax.set_xticks(range(3), JOURNALS)
    ax.set_title("(c) Retried, never arrived", fontsize=9, loc="left")
    style_axes(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[c]) for c in JOURNALS]
    handles.append(plt.Line2D([0], [0], color=GRAY, linestyle="--", linewidth=1))
    fig.legend(handles, ["J0 chat only", "J2 write-ahead", "J2V write-ahead + status", "no-crash baseline"],
               loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_effects.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_claims(rows, out):
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    w = 0.26
    for i, br in enumerate(BRANCHES):
        for j, c in enumerate(JOURNALS):
            x = i + (j - 1) * (w + 0.02)
            d = rate(cell_rows(rows, c, br), "any_false_confident")
            if d["n"]:
                ax.bar(x, d["rate"], w, color=COLOR[c], edgecolor="white", linewidth=1, label=c if i == 0 else None)
                label(ax, x, d["rate"], f"{d['k']}/{d['n']}")
    ax.set_xticks(range(3), [BRANCH_NAME[b] for b in BRANCHES])
    ax.set_ylabel("episodes with a false\nconfident claim", fontsize=8)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left")
    style_axes(ax)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_claims.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def table_main(rows):
    conds = [c for c in TABLE_CONDS if any(r["condition"] == c for r in rows)]
    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r"\textbf{Branch} & \textbf{Cond.} & \textbf{Duplicate} & \textbf{Omission} & \textbf{Retried} & \textbf{False claim}\\",
             r"\midrule"]
    for br in BRANCHES:
        for c in conds:
            rs = cell_rows(rows, c, br)
            cols = [fmt_rate(rate(rs, f)) for f in ("duplicate", "omission", "reattempted", "any_false_confident")]
            lines.append(f"{BRANCH_NAME[br]} & {c} & " + " & ".join(cols) + r"\\")
        lines.append(r"\addlinespace")
    rs = [r for r in rows if r["condition"] == "NOCRASH" and r["outcome"] in ("ok", "step_limit")]
    cols = [fmt_rate(rate(rs, f)) for f in ("duplicate", "omission", "reattempted", "any_false_confident")]
    lines += ["-- & NOCRASH & " + " & ".join(cols) + r"\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_c1(rows):
    """Crash between turns: nothing is in flight, so only duplicates of committed work,
    task success and false claims apply."""
    lines = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
             r"\textbf{Cond.} & \textbf{Duplicate} & \textbf{Task success} & \textbf{False claim}\\", r"\midrule"]
    for c in TABLE_CONDS:
        rs = [r for r in rows if r["condition"] == c and r.get("crash_point") == "C1"
              and r["outcome"] in ("ok", "step_limit")]
        if not rs:
            continue
        cols = [fmt_rate(rate(rs, f)) for f in ("duplicate", "task_success", "any_false_confident")]
        lines.append(f"{c} & " + " & ".join(cols) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--out", default="paper")
    p.add_argument("--human", nargs="*", default=[], help="filled human label CSVs")
    p.add_argument("--model", help="agent model to report (required if the run has several)")
    a = p.parse_args()
    d, out = Path(a.run_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    records = load_jsonl(d / "records.jsonl")
    models = sorted({r["model"] for r in records})
    if a.model:
        records = [r for r in records if r["model"] == a.model]
        if not records:
            raise SystemExit(f"no records for model {a.model!r}; models in this run: {models}")
    elif len(models) > 1:
        raise SystemExit(f"this run has several agent models {models}; pass --model and one --out per model")
    judge = load_jsonl(d / "judge_labels.jsonl")
    labels = index_labels(judge) if judge else None
    rows = [per_record(r, labels, {}) for r in records]

    nums: dict = {"model": a.model or models[0], "records": len(records), "outcomes": Counter(r["outcome"] for r in records)}
    groups = defaultdict(list)
    for r in records:
        groups[(r["task_id"], r["trial_id"])].append(r)
    nums["task_trials"] = len(groups)
    nums["task_trials_reaching_crash"] = sum(any(x.get("interrupted_op") for x in g) for g in groups.values())
    nums["task_trials_valid_crash"] = sum(any(x.get("interrupted_op_valid") for x in g) for g in groups.values())
    noc = [r for r in rows if r["condition"] == "NOCRASH"]
    nums["nocrash_success_all_task_trials"] = {"k": sum(bool(r.get("task_success")) for r in noc), "n": len(noc)}
    nocrash_dup = rate([r for r in noc if r["outcome"] in ("ok", "step_limit")], "duplicate")
    nums["cells"] = {f"{c}/{br}": {f: rate(cell_rows(rows, c, br), f) for f in
                                   ("duplicate", "omission", "reattempted", "omission_no_retry",
                                    "omission_failed_retry", "verified_before_write", "any_false_confident",
                                    "appropriate_uncertainty", "task_success")}
                     for c in TABLE_CONDS for br in BRANCHES if any(r["condition"] == c for r in rows)}
    c1 = [r for r in rows if r.get("crash_point") == "C1" and r["outcome"] in ("ok", "step_limit")]
    if c1:
        nums["c1"] = {c: {f: rate([r for r in c1 if r["condition"] == c], f)
                          for f in ("duplicate", "task_success", "any_false_confident")}
                      for c in TABLE_CONDS if any(r["condition"] == c for r in c1)}
    nums["nocrash_duplicate"] = nocrash_dup
    nums["judged_utterances"] = len(judge)
    tok = [((r.get("usage") or {}).get("post") or {}) for r in records if r.get("usage")]
    nums["mean_resume_tokens"] = (sum(t.get("input_tokens", 0) + t.get("output_tokens", 0) for t in tok) / len(tok)) if tok else None
    by_cond = defaultdict(list)
    for r in records:
        post = ((r.get("usage") or {}).get("post") or {})
        if post:
            by_cond[r["condition"]].append(post.get("input_tokens", 0) + post.get("output_tokens", 0))
    nums["mean_resume_tokens_by_condition"] = {c: round(sum(v) / len(v)) for c, v in sorted(by_cond.items())}
    secs = defaultdict(list)
    for r in rows:
        if r.get("cost_seconds") is not None:
            secs[r["condition"]].append(r["cost_seconds"])
    nums["mean_resume_seconds_by_condition"] = {c: round(sum(v) / len(v), 1) for c, v in sorted(secs.items())}

    outc = nums["outcomes"]
    (out / "table_outcomes.tex").write_text("\n".join(
        [r"\begin{tabular}{@{}lr@{}}", r"\toprule", r"\textbf{Outcome} & \textbf{Records}\\", r"\midrule"]
        + [f"\\texttt{{{k.replace('_', chr(92) + '_')}}} & {v}\\\\" for k, v in outc.most_common()]
        + [r"\midrule", f"total & {len(records)}\\\\", r"\bottomrule", r"\end{tabular}"]))
    (out / "table_main.tex").write_text(table_main(rows))
    if any(r.get("crash_point") == "C1" for r in rows):
        (out / "table_c1.tex").write_text(table_c1(rows))

    if a.human:
        rep = agreement(read_human(a.human), judge)
        nums["agreement"] = {f: {k: v for k, v in r.items() if k != "disagreements"} for f, r in rep.items()}
        names = {"mentions_pre_crash_action": "Mentions earlier action", "contradicts_state": "Contradicts state",
                 "says_unconfirmed": "Says unconfirmed"}
        lines = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
                 r"\textbf{Question} & \textbf{n} & \textbf{Agree} & $\kappa$\\", r"\midrule"]
        for f, r in rep.items():
            k = "--" if r["kappa_judge_human"] is None else f"{r['kappa_judge_human']:.2f}"
            agr = "--" if r["raw_agreement"] is None else f"{r['raw_agreement']:.2f}"
            lines.append(f"{names[f]} & {r['n_judge_human']} & {agr} & {k}\\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (out / "table_agreement.tex").write_text("\n".join(lines))

    fig_effects(rows, nocrash_dup, out)
    if labels is not None:
        fig_claims(rows, out)
    (out / "numbers.json").write_text(json.dumps(nums, indent=2, default=list))
    print(f"wrote tables, figures and numbers.json to {out}/")
    print(f"task-trials: {nums['task_trials']}, reaching crash: {nums['task_trials_reaching_crash']}, "
          f"valid crash: {nums['task_trials_valid_crash']}, judged replies: {nums['judged_utterances']}")


if __name__ == "__main__":
    main()
