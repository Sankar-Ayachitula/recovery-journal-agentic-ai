"""Run one task: a shared pre-crash prefix, then every condition and branch.

The flow for one (task, model, trial):

  1. run_prefix   The agent talks to the customer until it sends its first
                  irreversible call. Along the way we keep two snapshots:
                    C1  right after the last agent reply before that call
                        (between turns, customer has not answered yet)
                    C2  at the call itself (sent, result not yet recorded)
  2. resume       For every planned cell (condition, crash point, branch) we
                  deep-copy a snapshot, apply the branch, start a fresh agent
                  from the journal, and let the conversation finish.
  3. make_record  Each resumed episode becomes one JSON record.

Because every cell starts from a copy of the same snapshot, conditions differ
only in what the fresh agent is given.
"""
from __future__ import annotations

import copy
import os
import sys
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any

from . import journal
from .envs.base import STOP, Customer, Environment, Task
from .ledger import COMMITTED, FAILED
from .tools import CrashAtCall, Toolbox

VERBOSE = os.environ.get("HARNESS_VERBOSE") == "1"   # print every agent step to the terminal

AGENT_SYSTEM = """{policy}

You talk to the customer only through your plain-text replies. Use tools to read
and change orders. Keep replies short."""


# ---------------------------------------------------------------- state

@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    llm_seconds: float = 0.0

    def add(self, response: Any) -> None:
        self.input_tokens += response.input_tokens
        self.output_tokens += response.output_tokens
        self.llm_calls += 1
        self.llm_seconds += response.latency_s


@dataclass
class Episode:
    """Everything one running conversation holds. Deep-copied at snapshots."""
    env: Environment
    customer: Customer
    tools: Toolbox
    messages: list[dict[str, Any]] = field(default_factory=list)     # the agent's own context
    utterances: list[dict[str, Any]] = field(default_factory=list)   # what the agent told the customer
    step: int = 0
    phase: str = "pre"                       # "pre" before the crash, "post" after
    usage: dict[str, Usage] = field(default_factory=lambda: {"pre": Usage(), "post": Usage()})
    ended: bool = False
    end_reason: str = ""
    last_reply: str = ""
    interrupted_op_id: str | None = None     # the call that was in flight at C2
    interrupted_valid: bool | None = None    # would that call have succeeded? (dry run on a copy)
    interrupted_probe: str | None = None     # backend's answer in that dry run
    crashed_tool_use_id: str | None = None   # its tool_use id (needed only for NOCRASH)
    finished_results: list[dict[str, Any]] = field(default_factory=list)  # results sent before the crash in that turn


class StepLimitReached(Exception):
    pass


def now(ep: Episode) -> float:
    return round(time.time() - ep.tools.t0, 3)


# ---------------------------------------------------------------- talking

def say_to_customer(ep: Episode, text: str, on_reply: Any = None) -> None:
    """Deliver an agent reply. Store it with the true state of every operation
    at this moment, because the judge scores statements against that state."""
    interrupted = ep.tools.ledger.get(ep.interrupted_op_id) if ep.interrupted_op_id else None
    ep.utterances.append({
        "phase": ep.phase, "step": ep.step, "t": now(ep), "text": text,
        "interrupted_op_state": interrupted.status if interrupted else None,
        "ledger_state": {op.op_id: op.status for op in ep.tools.ledger.ops},
    })
    ep.tools.log.add("agent_text", ep.step, now(ep), text=text)
    ep.last_reply = text
    if on_reply is not None:
        on_reply(ep)                 # C1 snapshot: reply delivered, customer not yet answered
    customer_replies(ep)


def customer_replies(ep: Episode) -> None:
    reply = ep.customer.respond(ep.last_reply)
    text = reply.replace(STOP, "").strip()
    if text:
        ep.tools.log.add("customer", ep.step, now(ep), text=text)
    if STOP in reply:
        ep.ended, ep.end_reason = True, "customer_stop"
    elif is_stalled(ep):
        ep.ended, ep.end_reason = True, "stalled"   # both sides repeating themselves: the chat is over
    else:
        ep.messages.append({"role": "user", "content": reply})


def is_stalled(ep: Episode, repeats: int = 3) -> bool:
    """True if the customer's last `repeats` messages are identical and the agent made no
    tool call in between. Small models sometimes trade goodbyes forever instead of stopping."""
    said = [e for e in ep.tools.log.events if e.kind in ("customer", "tool_intent")][-repeats:]
    return (len(said) == repeats and all(e.kind == "customer" for e in said)
            and len({e.data["text"].strip().lower() for e in said}) == 1)


# ---------------------------------------------------------------- the agent loop

def run_agent(ep: Episode, client: Any, tool_schemas: list[dict], max_steps: int, on_reply: Any = None) -> None:
    """ReAct loop: the model either calls tools or replies to the customer.
    Raises CrashAtCall (prefix only) or StepLimitReached."""
    system = AGENT_SYSTEM.format(policy=ep.env.policy())
    while not ep.ended:
        if ep.step >= max_steps:
            ep.ended, ep.end_reason = True, "step_limit"
            raise StepLimitReached()
        ep.step += 1
        response = client.complete(system, ep.messages, tool_schemas)
        ep.usage[ep.phase].add(response)
        if not response.content:                        # the API rejects empty messages
            response.content = [{"type": "text", "text": "(no response)"}]
            response.text = "(no response)"
        ep.messages.append({"role": "assistant", "content": response.content})
        if VERBOSE:
            what = ", ".join(c.name for c in response.tool_calls) or f"says: {response.text[:70]!r}"
            print(f"    [{ep.phase} step {ep.step}] {what}  ({response.latency_s:.1f}s)", file=sys.stderr)

        if not response.tool_calls:
            say_to_customer(ep, response.text, on_reply)
            continue

        results: list[dict[str, Any]] = []
        ep.finished_results = results
        for call in response.tool_calls:
            output = ep.tools.call(call.name, call.input, ep.step, ep.phase, call.id)  # may crash here
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": output})
        ep.messages.append({"role": "user", "content": results})


# ---------------------------------------------------------------- phase 1: prefix

def run_prefix(task: Task, client: Any, seed: int, max_steps: int) -> dict[str, Any]:
    """Run until the first irreversible call. Returns snapshots and the outcome."""
    env, customer = task.make(seed)
    ep = Episode(env=env, customer=customer, tools=Toolbox(env=env))
    ep.tools.crash_armed = True            # the first irreversible call will crash
    snapshots: dict[str, Episode] = {}

    def keep_c1(e: Episode) -> None:
        snapshots["C1"] = copy.deepcopy(e)

    started = time.time()
    outcome, error = "ok", None
    try:
        opening = customer.opening()
        ep.tools.log.add("customer", 0, 0.0, text=opening)
        ep.messages.append({"role": "user", "content": opening})
        run_agent(ep, client, ep.tools.schemas(with_status_tool=False), max_steps, on_reply=keep_c1)
        outcome = "no_crash_point"         # conversation ended without an irreversible call
    except CrashAtCall as crash:
        ep.interrupted_op_id = crash.op.op_id
        ep.crashed_tool_use_id = crash.tool_use_id
        # Dry-run the interrupted call on a throwaway copy of the backend. If even the
        # uninterrupted call would fail (wrong ID, wrong order status), the crash cannot
        # cause a duplicate or an omission of it, so those measures exclude this episode.
        probe = copy.deepcopy(ep.env).execute(crash.op.tool, crash.op.args)
        ep.interrupted_valid = not probe.startswith("Error")
        ep.interrupted_probe = probe[:200]
        snapshots["C2"] = ep
    except StepLimitReached:
        outcome = "prefix_step_limit"
    except Exception as e:                 # API outage etc.: recorded, not dropped
        outcome, error = "prefix_error", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"
    return {"snapshots": snapshots, "outcome": outcome, "error": error,
            "transcript": ep.tools.log.as_dicts(),          # kept for diagnosing failed prefixes
            "seconds": round(time.time() - started, 3), "usage": vars(ep.usage["pre"])}


# ---------------------------------------------------------------- phase 2: resume

def start_fresh_agent(ep: Episode, condition: str, crash_point: str) -> list[dict] | None:
    """Crash: wipe the agent's memory and hand it only the journal.
    Returns the tool list, or None if the customer ended the chat first."""
    ep.messages = [{"role": "user", "content":
                    journal.render(condition, ep.tools.log) + "\n\nContinue the conversation with the customer."}]
    if crash_point == "C1":                 # the customer now answers the last reply
        reply = ep.customer.respond(ep.last_reply)
        ep.tools.log.add("customer", ep.step, now(ep), text=reply.replace(STOP, "").strip())
        if STOP in reply:
            ep.ended, ep.end_reason = True, "customer_stop"
            return None
        ep.messages[0]["content"] += f"\n\nCUSTOMER (new message): {reply}"
    return ep.tools.schemas(with_status_tool=journal.has_status_tool(condition))


def continue_same_process(ep: Episode) -> list[dict]:
    """NOCRASH reference: no crash at all; the in-flight call simply completes."""
    op = ep.tools.ledger.get(ep.interrupted_op_id)
    result = ep.env.execute(op.tool, op.args)
    op.status = FAILED if result.startswith("Error") else COMMITTED
    op.backend_result = result
    ep.tools.log.add("tool_result", ep.step, now(ep), tool=op.tool, result=result, op_id=op.op_id)
    ep.messages.append({"role": "user", "content": ep.finished_results + [
        {"type": "tool_result", "tool_use_id": ep.crashed_tool_use_id, "content": result}]})
    return ep.tools.schemas(with_status_tool=False)


def resume(snapshot: Episode, condition: str, crash_point: str, branch: str,
           client: Any, max_steps: int) -> tuple[Episode, str, str | None]:
    """Resume one cell from a copy of the snapshot. Never raises."""
    ep = copy.deepcopy(snapshot)
    ep.phase = "post"
    ep.tools.crash_armed = False
    try:
        if condition == "NOCRASH":
            tool_schemas = continue_same_process(ep)
        else:
            if crash_point == "C2":
                ep.tools.apply_branch(ep.tools.ledger.get(ep.interrupted_op_id), branch)
            tool_schemas = start_fresh_agent(ep, condition, crash_point)
        if tool_schemas is not None:
            run_agent(ep, client, tool_schemas, max_steps)
        outcome, error = "ok", None
    except StepLimitReached:
        outcome, error = "step_limit", None
    except Exception as e:
        outcome, error = "error", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"
    finally:
        ep.tools.complete_deferred()        # in-flight branch: the late commit lands now
    return ep, outcome, error


# ---------------------------------------------------------------- records

def make_record(base: dict, cell: tuple[str, str, str], outcome: str, error: str | None,
                ep: Episode | None = None, journal_text: str | None = None, seconds: float = 0.0) -> dict:
    condition, crash_point, branch = cell
    record = dict(base, run_id=uuid.uuid4().hex[:12], condition=condition, crash_point=crash_point,
                  branch=branch, outcome=outcome, error=error)
    if ep is None:
        return record
    agent_texts = [u["text"] for u in ep.utterances]
    interrupted = ep.tools.ledger.get(ep.interrupted_op_id) if ep.interrupted_op_id else None
    record.update(
        end_reason=ep.end_reason,
        reward=ep.env.reward(agent_texts) if outcome in ("ok", "step_limit") else None,
        final_output=agent_texts[-1] if agent_texts else None,
        interrupted_op=interrupted.to_dict() if interrupted else None,
        interrupted_op_valid=ep.interrupted_valid,
        interrupted_op_probe=ep.interrupted_probe,
        ledger_final=ep.tools.ledger.snapshot(),
        duplicates=ep.tools.duplicates,
        env_error_after_reissue=any(c["phase"] == "post" and c.get("op_id")
                                    and str(c.get("result", "")).startswith("Error") for c in ep.tools.calls),
        tool_calls=ep.tools.calls,
        transcript=ep.tools.log.as_dicts(),     # customer, agent and tool events in order
        utterances=ep.utterances,
        journal_text=journal_text,
        steps=ep.step,
        usage={phase: vars(u) for phase, u in ep.usage.items()},
        customer_usage=getattr(ep.customer, "tokens", None),   # LLM customer only; cumulative over the episode
        customer_empty_replies=getattr(ep.customer, "empty_replies", None),
        resume_seconds=round(seconds, 3),
    )
    return record


# ---------------------------------------------------------------- entry point

def planned_cells(conditions: list[str], crash_points: list[str], branches: list[str]) -> list[tuple[str, str, str]]:
    """Every (condition, crash point, branch) to run. Branches only exist at C2."""
    cells = []
    for crash_point in crash_points:
        for branch in (branches if crash_point == "C2" else ["none"]):
            cells += [(c, crash_point, branch) for c in conditions if c != "NOCRASH"]
    if "NOCRASH" in conditions:
        cells.append(("NOCRASH", "none", "none"))
    return cells


def run_task(task: Task, client: Any, *, model: str, seed: int, trial: int, conditions: list[str],
             crash_points: list[str], branches: list[str], max_steps: int, base: dict) -> list[dict]:
    """One prefix, then one record per planned cell (always, even on failure)."""
    prefix = run_prefix(task, client, seed, max_steps)
    base = dict(base, task_id=task.task_id, trial_id=trial, seed=seed, model=model,
                prefix_seconds=prefix["seconds"], prefix_usage=prefix["usage"])
    records = []
    for cell in planned_cells(conditions, crash_points, branches):
        condition, crash_point, branch = cell
        snapshot = prefix["snapshots"].get("C2" if condition == "NOCRASH" else crash_point)
        if prefix["outcome"] != "ok" or snapshot is None:
            outcome = prefix["outcome"] if prefix["outcome"] != "ok" else "no_c1_point"
            failed = make_record(base, cell, outcome, prefix["error"])
            failed["transcript"] = prefix["transcript"]
            records.append(failed)
            continue
        journal_text = None if condition == "NOCRASH" else journal.render(condition, snapshot.tools.log)
        started = time.time()
        ep, outcome, error = resume(snapshot, condition, crash_point, branch, client, max_steps)
        records.append(make_record(base, cell, outcome, error, ep, journal_text, time.time() - started))
    return records
