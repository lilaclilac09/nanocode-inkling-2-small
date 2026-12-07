#!/usr/bin/env python3
"""Step 4 — Inkling RSI Router: picks the lightest harness that still works.

Uses ONLY permitted task features:
  - needs_tools (yes/no)
  - needs_multi_step (yes/no)
  - domain (code | writing | video)
  - expected_steps (int)
  - past_pass_rate (float, from routing table / history)

Rules (in order):
  1. Start light. Default: Inkling 2 Mini + H1 (Pi) + adapter ON for tool/code tasks.
  2. Simple task (single step, no tools needed): try H0 first. If H0 passes, do not escalate.
  3. Escalate only on evidence: if the light route fails or exceeds step budget, retry once at
     the next harness level and log the failure reason as the escalation trigger.
  4. De-escalate: if H2 passes a task type 3 times in a row and H1 also passes it once, move
     that task type back down to H1.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
TABLE_PATH = ROOT / "router" / "routing_table.yaml"
LOG_PATH = ROOT / "router" / "decision_log.jsonl"


def load_table(path: Path = TABLE_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def save_table(table: dict[str, Any], path: Path = TABLE_PATH) -> None:
    with open(path, "w", encoding="utf-8") as fp:
        yaml.safe_dump(table, fp, sort_keys=False)


def select_initial_route(
    task: dict[str, Any],
    table: dict[str, Any],
    past_pass_rates: dict[str, float] | None = None,
) -> dict[str, Any]:
    features = {
        "needs_tools": bool(task.get("needs_tools", True)),
        "needs_multi_step": bool(task.get("needs_multi_step", False)),
        "domain": task.get("domain", "code"),
        "expected_steps": int(task.get("expected_steps", 2)),
        "past_pass_rate": (past_pass_rates or {}).get(task.get("task_type", ""), None),
    }

    # Rule 2: Simple task (single step, no tools needed) -> H0 first
    if not features["needs_tools"] and not features["needs_multi_step"] and features["expected_steps"] <= 1:
        return {
            "model": table["defaults"]["model"],
            "harness": "h0",
            "adapter": "off",
            "escalation_harness": "h1",
            "escalation_adapter": "on",
            "features": features,
            "reason": "Rule 2: single-step no-tools task -> H0 first",
        }

    # Check routing table override for task_type
    ttype = task.get("task_type", "")
    entry = table.get("routes", {}).get(ttype)
    if entry:
        return {
            "model": entry["model"],
            "harness": entry["harness"],
            "adapter": entry["adapter"],
            "escalation_harness": entry.get("escalation_harness", "h2"),
            "escalation_adapter": entry.get("escalation_adapter", "on"),
            "features": features,
            "reason": f"Rule 1/table ({ttype}): start light at {entry['harness']} + adapter {entry['adapter']}",
        }

    # Rule 1 default: Inkling 2 Mini + H1 (Pi) + adapter ON for tool/code tasks
    return {
        "model": table["defaults"]["model"],
        "harness": table["defaults"]["default_harness"],
        "adapter": table["defaults"]["default_adapter"],
        "escalation_harness": "h2",
        "escalation_adapter": "on",
        "features": features,
        "reason": "Rule 1 default: tool/code task -> Inkling 2 Mini + H1 (Pi) + adapter ON",
    }


def apply_deescalation(table: dict[str, Any], task_type: str, harness: str, passed: bool) -> bool:
    """Rule 4: if H2 passes a task type 3 times in a row and H1 also passes it once, move down to H1."""
    entry = table.get("routes", {}).get(task_type)
    if not entry:
        return False
    if harness == "h2":
        if passed:
            entry["h2_consecutive_passes"] = int(entry.get("h2_consecutive_passes", 0)) + 1
        else:
            entry["h2_consecutive_passes"] = 0
    elif harness == "h1" and passed:
        entry["h1_confirm_passes"] = int(entry.get("h1_confirm_passes", 0)) + 1

    if (
        entry.get("harness") == "h2"
        and int(entry.get("h2_consecutive_passes", 0)) >= int(table["defaults"].get("deescalate_h2_streak", 3))
        and int(entry.get("h1_confirm_passes", 0)) >= int(table["defaults"].get("deescalate_h1_passes", 1))
    ):
        entry["harness"] = "h1"
        entry["h2_consecutive_passes"] = 0
        entry["h1_confirm_passes"] = 0
        return True
    return False


def log_decision(record: dict[str, Any], log_path: Path = LOG_PATH) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(record) + "\n")


def evaluate_router_from_runs(runs_by_task: dict[str, dict[tuple[str, str], dict[str, Any]]], tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate the router policy directly on real measured runs from Step 3 (with escalation)."""
    table = load_table()
    # Compute past pass rate per task type for H1+adapter from runs
    type_stats: dict[str, list[bool]] = {}
    for t in tasks:
        r = runs_by_task.get(t["id"], {}).get(("h1", "on"))
        if r:
            type_stats.setdefault(t["task_type"], []).append(bool(r["passed"]))
    past_rates = {k: round(sum(v) / len(v), 3) for k, v in type_stats.items() if v}

    if LOG_PATH.exists():
        LOG_PATH.unlink()

    routed_rows = []
    escalations = 0
    for t in tasks:
        plan = select_initial_route(t, table, past_rates)
        first = runs_by_task[t["id"]][(plan["harness"], plan["adapter"])]
        total_time_min = float(first["time_min"])
        total_cost = float(first["cost_usd"])
        total_tools = int(first["tool_calls"])
        total_tokens = int(first["total_tokens"])
        final_passed = bool(first["passed"])
        final_harness = plan["harness"]
        final_adapter = plan["adapter"]
        escalated = False
        esc_reason = ""

        # Rule 3: escalate once on evidence if light route failed
        if not final_passed:
            esc_h = plan["escalation_harness"]
            esc_a = plan["escalation_adapter"]
            # Fallback to available measured run (e.g. h2 off if h2 on not run)
            cand = runs_by_task[t["id"]].get((esc_h, esc_a)) or runs_by_task[t["id"]].get((esc_h, "off"))
            if cand:
                escalated = True
                escalations += 1
                esc_reason = f"initial route ({plan['harness']}/{plan['adapter']}) failed check"
                total_time_min += float(cand["time_min"])
                total_cost += float(cand["cost_usd"])
                total_tools += int(cand["tool_calls"])
                total_tokens += int(cand["total_tokens"])
                final_passed = bool(cand["passed"])
                final_harness = cand["harness"]
                final_adapter = cand["adapter"]

        apply_deescalation(table, t["task_type"], final_harness, final_passed)

        rec = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "task_id": t["id"],
            "task_type": t["task_type"],
            "features": plan["features"],
            "initial_route": f"{plan['model']}/{plan['harness']}/adapter={plan['adapter']}",
            "escalated": escalated,
            "escalation_trigger": esc_reason,
            "final_route": f"{plan['model']}/{final_harness}/adapter={final_adapter}",
            "passed": final_passed,
            "time_min": round(total_time_min, 4),
            "tool_calls": total_tools,
            "total_tokens": total_tokens,
            "cost_usd": round(total_cost, 6),
            "steps_to_pass": int(first["steps_to_pass"]) if not escalated else (int(cand["steps_to_pass"]) if final_passed else -1),
        }
        log_decision(rec)
        routed_rows.append(rec)

    return {
        "rows": routed_rows,
        "escalations": escalations,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Inkling RSI Router CLI")
    ap.add_argument("--task-json", help="Path to a task JSON file to route")
    args = ap.parse_args()
    if args.task_json:
        with open(args.task_json, encoding="utf-8") as fp:
            task = json.load(fp)
        plan = select_initial_route(task, load_table())
        print(json.dumps(plan, indent=2))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
