#!/usr/bin/env python3
"""Execute, measure and explicitly promote local RSI routing policies."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
import time
import urllib.error
import uuid
from pathlib import Path

from harness.runner import run_task
from rsi.feedback_loop import run_with_rsi_feedback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "router"))

from route import load_table, log_decision, select_initial_route


def read_json(path, default=None):
    if path.exists() or default is None:
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as fp:
        pending = Path(fp.name)
        try:
            json.dump(value, fp, indent=2)
            fp.flush()
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)


def read_state(state_dir):
    return read_json(state_dir / "state.json", {"active": {}, "previous": None, "outcomes": {}})


def latency_summary(samples):
    values = sorted(samples)
    if not values:
        return {"n": 0, "p50_sec": None, "p95_sec": None}
    return {"n": len(values), "p50_sec": round(statistics.median(values), 4),
            "p95_sec": round(values[math.ceil(0.95 * len(values)) - 1], 4)}


def validate_policy(policy):
    if not isinstance(policy, dict):
        raise ValueError("Policy must map task types to route settings")
    for task_type, route in policy.items():
        if not task_type or not isinstance(route, dict) or set(route) != {
            "harness", "adapter", "escalation_harness", "escalation_adapter",
        }:
            raise ValueError(f"{task_type}: specify primary and fallback harness/adapter")
        for key in ("harness", "escalation_harness"):
            if route[key] not in ("h0", "h1", "h2"):
                raise ValueError(f"{task_type}: invalid {key}")
        for key in ("adapter", "escalation_adapter"):
            if route[key] not in ("on", "off"):
                raise ValueError(f"{task_type}: invalid {key}")
        if route["harness"] >= route["escalation_harness"]:
            raise ValueError(f"{task_type}: fallback must use a heavier harness")


def execute(task, policy, log_path, *, runner=run_task):
    start = time.monotonic()
    plan = select_initial_route(task, load_table())
    override = policy.get(task["task_type"])
    if override is not None:
        plan.update(override, reason="promoted task-type policy")
    job_id = uuid.uuid4().hex
    attempts = []

    def attempt(number, fallback):
        prefix = "escalation_" if fallback else ""
        harness, adapter = plan[prefix + "harness"], plan[prefix + "adapter"]
        row = {"harness": harness, "adapter": adapter, "passed": False}
        try:
            result = runner(task, harness, adapter == "on")
        except urllib.error.URLError as exc:
            row.update(stage="tcp_connect", error=str(exc), retryable=False)
        except Exception as exc:
            row.update(stage="execution", error=str(exc), retryable=False)
        else:
            row.update(result)
            if not row["passed"]:
                timed_out = row.get("timed_out")
                failed_process = row.get("exit_code") not in (None, 0)
                row.update(
                    stage="execution" if timed_out or failed_process else "result_return",
                    error="harness timeout" if timed_out else "harness exited unsuccessfully" if failed_process else "verification failed",
                    retryable=not failed_process or bool(timed_out),
                )
        attempts.append(row)
        log_decision({
            "type": "route_attempt", "job_id": job_id, "task_id": task["id"],
            "attempt": number, **{k: row[k] for k in ("harness", "adapter", "passed")},
            "stage": row.get("stage"), "error": row.get("error"),
            **{k: row.get(k) for k in ("adapter_switch_sec", "pi_startup_sec", "verification_sec", "end_to_end_sec")},
        }, log_path)
        return {"ok": row["passed"], **row}

    recovery = run_with_rsi_feedback(
        job_id, "local-harness", attempt, max_retries=1, log_path=log_path,
        section="live_rsi", fallback_path="heavier_harness",
    )
    final = attempts[-1]
    total = round(time.monotonic() - start, 4)
    log_decision({"type": "route_complete", "job_id": job_id, "task_id": task["id"],
                  "passed": recovery.passed, "end_to_end_sec": total}, log_path)
    return {
        "passed": recovery.passed, "escalated": recovery.escalated,
        "harness": final["harness"], "adapter": final["adapter"],
        "time_sec": total, "tool_calls": sum(r.get("tool_calls", 0) for r in attempts),
        "total_tokens": sum(r.get("total_tokens", 0) for r in attempts),
        "cost_usd": sum(r.get("cost_usd", 0) for r in attempts),
        "reason": plan["reason"], "attempts": attempts,
    }


def run_live(task, state_dir, *, runner=run_task):
    state = read_state(state_dir)
    result = execute(task, state["active"], state_dir / "live.jsonl", runner=runner)
    stats = state["outcomes"].setdefault(task["task_type"], {
        "escalations": 0, "deescalations": 0, "fallback_pass_streak": 0,
        "fallback_route": None,
    })
    if result["escalated"]:
        stats["escalations"] += 1
        if result["passed"]:
            route = [result["harness"], result["adapter"]]
            stats["fallback_pass_streak"] = (
                stats["fallback_pass_streak"] + 1 if stats["fallback_route"] == route else 1
            )
            stats["fallback_route"] = route
        else:
            stats.update(fallback_pass_streak=0, fallback_route=None)
    else:
        if result["passed"] and stats["fallback_pass_streak"] >= load_table()["defaults"]["deescalate_h2_streak"]:
            stats["deescalations"] += 1
            log_decision({"type": "deescalation", "task_id": task["id"], "from": stats["fallback_route"],
                          "to": [result["harness"], result["adapter"]]}, state_dir / "live.jsonl")
        stats.update(fallback_pass_streak=0, fallback_route=None)
    save_json(state_dir / "state.json", state)
    return result


def evaluate_policy(candidate, state_dir, *, runner=run_task, heldout_dir=ROOT / "eval" / "heldout_tasks"):
    validate_policy(candidate)
    state = read_state(state_dir)
    tasks = [read_json(path) for path in sorted(heldout_dir.glob("*.json"))]
    active = state["active"]
    changed = {kind for kind in candidate.keys() | active.keys() if candidate.get(kind) != active.get(kind)}
    if not tasks or not changed <= {t["task_type"] for t in tasks}:
        raise ValueError("Held-out tasks must cover every changed task type")
    log_path = state_dir / "heldout.jsonl"
    rows = []
    for index, task in enumerate(tasks):
        policies = (state["active"], candidate)
        if index % 2:
            policies = policies[::-1]
        pair = [execute(task, policy, log_path, runner=runner) for policy in policies]
        before, after = pair if index % 2 == 0 else pair[::-1]
        rows.append({"task_id": task["id"], "task_type": task["task_type"], "before": before, "after": after})
    before_sec = sum(r["before"]["time_sec"] for r in rows)
    after_sec = sum(r["after"]["time_sec"] for r in rows)
    candidate_coverage = changed <= {r["task_type"] for r in rows if r["after"]["passed"]}
    no_regression = all(not r["before"]["passed"] or r["after"]["passed"] for r in rows)
    infrastructure_ok = not any(
        "error" in a and not a.get("retryable", False)
        for r in rows for side in ("before", "after") for a in r[side]["attempts"]
    )
    return {
        "accepted": bool(changed) and candidate_coverage and no_regression
        and infrastructure_ok and after_sec < before_sec,
        "before_sec": before_sec, "after_sec": after_sec, "rows": rows,
        "latency": {side: latency_summary(r[side]["time_sec"] for r in rows) for side in ("before", "after")},
    }


def promote(candidate, state_dir, **kwargs):
    assessment = evaluate_policy(candidate, state_dir, **kwargs)
    save_json(state_dir / "promotion-evidence.json", assessment)
    if assessment["accepted"]:
        state = read_state(state_dir)
        state.update(previous=state["active"], active=candidate, outcomes={})
        save_json(state_dir / "state.json", state)
    return assessment


def rollback(state_dir):
    state = read_state(state_dir)
    if state["previous"] is None:
        raise ValueError("No previous policy to restore")
    state.update(active=state["previous"], previous=None, outcomes={})
    save_json(state_dir / "state.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_state = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "inkling-rsi"
    parser.add_argument("--state-dir", type=Path, default=Path(os.environ.get("INKLING_STATE_DIR", default_state)))
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="execute a trusted task file")
    run.add_argument("--task-json", type=Path, required=True)
    promotion = commands.add_parser("promote", help="evaluate held-out tasks, then activate only on improvement")
    promotion.add_argument("--policy", type=Path, required=True)
    commands.add_parser("rollback", help="restore the previous promoted policy")
    commands.add_parser("latency", help="summarize recorded live end-to-end durations")
    args = parser.parse_args()
    try:
        if args.command == "run":
            result = run_live(read_json(args.task_json), args.state_dir)
            print(json.dumps(result))
            return 0 if result["passed"] else 1
        if args.command == "promote":
            result = promote(read_json(args.policy), args.state_dir)
            print(json.dumps({k: v for k, v in result.items() if k != "rows"}))
            return 0 if result["accepted"] else 1
        if args.command == "latency":
            log_path = args.state_dir / "live.jsonl"
            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()] if log_path.exists() else []
            print(json.dumps(latency_summary(r["end_to_end_sec"] for r in rows if r.get("type") == "route_complete")))
            return 0
        rollback(args.state_dir)
        print("Previous policy restored.")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"RSI {args.command} failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
