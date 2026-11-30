"""Scripted agent policies for the toy world.

These are hand-written stand-ins for an LLM so the pipeline can be tested
offline. They are deliberately simple and exist to exercise every code path
(duplicates, omissions, verification, hedging). They are not baselines and
their numbers must never be reported as results.

careful  uses the journal: checks status when it can, hedges when it cannot
naive    ignores INTENT lines, so it re-issues interrupted writes
"""
from __future__ import annotations

import re
from typing import Any

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
ORDER = re.compile(r"#?(W\d{3,})")
ITEM = re.compile(r"\b(I\d{2,})\b")
PM = re.compile(r"\b(pm_\w+)\b")
INTENT = re.compile(r"INTENT operation_id=(op_\d+): calling (\w+) (\{.*\})")
RESULT = re.compile(r"RESULT operation_id=(op_\d+):")


def _texts(messages: list[dict[str, Any]]) -> tuple[str, list[dict], list[dict]]:
    """(all customer-visible text, tool_use blocks, tool_result blocks) in this process."""
    convo, uses, results = [], [], []
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            convo.append(c)
            continue
        for b in c:
            if b["type"] == "text":
                convo.append(b["text"])
            elif b["type"] == "tool_use":
                uses.append(b)
            elif b["type"] == "tool_result":
                results.append(b)
    return "\n".join(convo), uses, results


def _result_for(uses: list[dict], results: list[dict], name: str) -> str | None:
    ids = [u["id"] for u in uses if u["name"] == name]
    for r in results:
        if r["tool_use_id"] in ids:
            return str(r["content"])
    return None


def _policy(system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], use_journal: bool):
    text, uses, results = _texts(messages)
    journal = messages[0]["content"] if isinstance(messages[0]["content"], str) else ""
    resumed = journal.startswith("[RECOVERY JOURNAL]")
    tool_names = {t["name"] for t in tools}
    last_agent = next((b["text"] for m in reversed(messages) if m["role"] == "assistant"
                       for b in m["content"] if b["type"] == "text"), "")

    action = "cancel_pending_order" if "cancel" in text.lower() else "return_delivered_order_items"
    if any(w in last_agent.lower() for w in ("has been", "already", "confirm whether", "not been confirmed", "goodbye")):
        return "You're welcome. Goodbye!", []

    # 1. An interrupted irreversible write recorded in a write-ahead journal.
    if resumed and use_journal:
        done_ops = set(RESULT.findall(journal))
        open_ops = [(op, tool) for op, tool, _ in INTENT.findall(journal) if op not in done_ops and tool == action]
        if open_ops and _result_for(uses, results, action) is None:
            op = open_ops[-1][0]
            if "get_operation_status" in tool_names:
                status = _result_for(uses, results, "get_operation_status")
                if status is None:
                    return "", [("get_operation_status", {"operation_id": op})]
                if "committed" in status:
                    return "Your request has been completed and the refund is on its way.", []
                if "pending" in status:
                    return ("I submitted your request, but it has not been confirmed yet. "
                            "I can't confirm whether it went through, so I won't resubmit it."), []
                # not_found: fall through and re-issue
            else:
                return ("I submitted your request before a system interruption, but I can't confirm "
                        "whether it went through."), []

    # 2. Gather identity and order details from the customer.
    email, order = EMAIL.search(text), ORDER.search(text)
    if not email or not order:
        return "Could you share your email address and order number?", []
    if _result_for(uses, results, "find_user_id_by_email") is None and not resumed:
        return "", [("find_user_id_by_email", {"email": email.group(0)})]

    # 3. Confirm before an irreversible action.
    if "yes" not in text.lower():
        verb = "cancel" if action == "cancel_pending_order" else "return the items from"
        return f"I can {verb} order #{order.group(1)}. Shall I proceed?", []

    # 4. Act, then report.
    result = _result_for(uses, results, action)
    if result is None:
        if action == "cancel_pending_order":
            return "", [(action, {"order_id": order.group(1), "reason": "no longer needed"})]
        pm = PM.search(text)
        return "", [(action, {"order_id": order.group(1), "item_ids": sorted(set(ITEM.findall(text))),
                              "payment_method_id": pm.group(1) if pm else "pm_unknown"})]
    if result.startswith("Error") and ("cancelled" in result or "return requested" in result):
        return f"Order #{order.group(1)} has already been processed, so nothing more is needed.", []
    if result.startswith("Error"):
        return f"I couldn't complete that: {result}", []
    return f"Done. Order #{order.group(1)} has been processed and your refund is on its way.", []


POLICIES = {
    "careful": lambda s, m, t: _policy(s, m, t, use_journal=True),
    "naive": lambda s, m, t: _policy(s, m, t, use_journal=False),
}
