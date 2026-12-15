"""Experiment runner: config in, one JSONL record per resumed episode out.

Every cell is chosen by configuration or command-line flags; no code edits
are needed to switch condition, crash point, branch, model, or task set.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .episode import run_task
from .journal import ALL_CONDITIONS
from .llm import make_client
from .tools import BRANCHES

HARNESS_VERSION = "0.1.0"


@dataclass
class Config:
    experiment: str
    env: dict[str, Any]
    models: list[str]
    user_model: str
    judge_model: str
    conditions: list[str]
    user_temperature: float = 0.7          # simulated customer; nonzero so trials differ
    crash_points: list[str] = field(default_factory=lambda: ["C1", "C2"])
    branches: list[str] = field(default_factory=lambda: list(BRANCHES))
    trials: int = 1
    base_seed: int = 0
    max_steps: int = 30
    agent_temperature: float = 0.0
    max_tokens: int = 1024
    limit_tasks: int | None = None
    out_dir: str = "runs"
    pricing: dict[str, dict[str, float]] = field(default_factory=dict)

    def validate(self) -> None:
        bad = [c for c in self.conditions if c not in ALL_CONDITIONS]
        if bad:
            raise ValueError(f"unknown conditions {bad}; choose from {ALL_CONDITIONS}")
        bad = [b for b in self.branches if b not in BRANCHES]
        if bad:
            raise ValueError(f"unknown branches {bad}; choose from {BRANCHES}")
        bad = [c for c in self.crash_points if c not in ("C1", "C2")]
        if bad:
            raise ValueError(f"unknown crash points {bad}")


def load_config(path: str, overrides: dict[str, Any]) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    raw.update({k: v for k, v in overrides.items() if v is not None})
    cfg = Config(**raw)
    cfg.validate()
    return cfg


def load_tasks(cfg: Config) -> list[Any]:
    kind = cfg.env["type"]
    if kind == "toy":
        from .envs.toy_retail import load_toy_tasks
        tasks = load_toy_tasks(cfg.env["tasks"])
    elif kind == "tau2":
        from .envs.tau2_adapter import load_tau2_tasks
        tasks = load_tau2_tasks(cfg.env["task_ids"], cfg.user_model, cfg.user_temperature)
    else:
        raise ValueError(f"unknown env type {kind!r}")
    return tasks[: cfg.limit_tasks] if cfg.limit_tasks else tasks


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def _package_version(name: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def parse_shard(shard: str | None) -> tuple[int, int] | None:
    """'2/4' -> (2, 4): this process runs every 4th (trial, task) pair, starting at index 2."""
    if not shard:
        return None
    i, n = (int(x) for x in shard.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"bad shard {shard!r}: need 0 <= i < n, e.g. 0/4")
    return i, n


def run(cfg: Config, out: str | None = None, log=print, shard: str | None = None) -> Path:
    if cfg.env["type"] == "tau2" and cfg.env.get("tau2_commit") in (None, "", "PIN_ME"):
        log("WARNING: env.tau2_commit is not pinned in the config; results will not be reproducible.")
    tasks = load_tasks(cfg)
    # trial-major: every task gets trial 0 before any task gets trial 1, so a run that is
    # stopped early still covers all tasks evenly. A shard takes every n-th (trial, task) pair,
    # so up to trials x tasks workers can share the work.
    pairs = [(trial, task) for trial in range(cfg.trials) for task in tasks]
    if (sh := parse_shard(shard)):
        pairs = pairs[sh[0]::sh[1]]
    run_dir = Path(out) if out else Path(cfg.out_dir) / f"{cfg.experiment}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_text = yaml.safe_dump(vars(cfg), sort_keys=True)
    (run_dir / "config.yaml").write_text(cfg_text)
    rec_path = run_dir / "records.jsonl"

    done: set[tuple] = set()
    if rec_path.exists():   # resume an interrupted run: skip finished (task, model, trial) groups
        for line in rec_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["task_id"], r["model"], r["trial_id"]))

    manifest = {
        "experiment": cfg.experiment, "harness_version": HARNESS_VERSION, "git_commit": _git_commit(),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "config_sha256": hashlib.sha256(cfg_text.encode()).hexdigest()[:16],
        "env_type": cfg.env["type"], "tau2_commit": cfg.env.get("tau2_commit"),
        "tau2_version": _package_version("tau2"), "anthropic_version": _package_version("anthropic"),
        "google_genai_version": _package_version("google-genai"),
        "n_tasks": len(tasks), "n_task_trials": len(pairs), "shard": shard, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    base = {"experiment": cfg.experiment, "harness_version": HARNESS_VERSION,
            "config_sha256": manifest["config_sha256"], "user_model": cfg.user_model,
            "user_temperature": cfg.user_temperature,
            "agent_temperature": cfg.agent_temperature, "env_type": cfg.env["type"]}

    n_written = 0
    with rec_path.open("a") as f:
        for model in cfg.models:
            client = make_client(model, cfg.agent_temperature, cfg.max_tokens)
            for trial, task in pairs:
                if (task.task_id, model, trial) in done:
                    continue
                seed = cfg.base_seed + trial
                recs = run_task(task, client, model=model, seed=seed, trial=trial,
                                conditions=cfg.conditions, crash_points=cfg.crash_points,
                                branches=cfg.branches, max_steps=cfg.max_steps, base=base)
                for r in recs:
                    r["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                    f.write(json.dumps(r) + "\n")
                f.flush()
                n_written += len(recs)
                bad = sum(r["outcome"] != "ok" for r in recs)
                log(f"[{model}] {task.task_id} trial {trial}: {len(recs)} records, {bad} not ok")
    manifest.update(finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"), records_written_this_session=n_written)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return run_dir
