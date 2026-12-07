#!/usr/bin/env python3
"""Harness Leaderboard v0.1.16 Router (with --money-save mode).

HOW A HARNESS WORKS (in plain words):
- A harness is the loop around the model. The model alone only writes text.
- Step 1: you give it a task.
- Step 2: the model picks a tool (read a file, run a command, edit code).
- Step 3: the harness runs that tool for real and feeds the result back.
- Step 4: the model picks the next tool. Repeat until it answers without a tool,
  or hits a limit.
- Around the loop: sensors (compile check, behaviour check, style check),
  caps (max steps, max time, max cost), memory (what it remembers), and this router.

All scores and costs below come strictly from Harness Leaderboard v0.1.16
(All models, All efforts, 112K trials, $37,489 total). No scores or costs are invented.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Any

# Verified Harness Leaderboard v0.1.16 data (macro %, Terminal-Bench %, DeepSWE %, $/trial, $/solve)
LEADERBOARD_V0_1_16: dict[str, dict[str, float]] = {
    "Copilot CLI": {"macro": 53.2, "terminal_bench": 63.6, "deepswe": 42.7, "cost_per_trial": 0.40, "cost_per_solve": 0.82},
    "OpenCode": {"macro": 52.9, "terminal_bench": 60.3, "deepswe": 45.5, "cost_per_trial": 0.36, "cost_per_solve": 0.76},
    "Kimi Code": {"macro": 52.3, "terminal_bench": 60.5, "deepswe": 44.1, "cost_per_trial": 0.43, "cost_per_solve": 0.91},
    "mini-swe-agent": {"macro": 51.9, "terminal_bench": 61.2, "deepswe": 42.6, "cost_per_trial": 0.41, "cost_per_solve": 0.92},
    "Grok Build": {"macro": 51.7, "terminal_bench": 58.0, "deepswe": 45.4, "cost_per_trial": 0.46, "cost_per_solve": 1.07},
    "DeepSeek Harness": {"macro": 51.3, "terminal_bench": 56.2, "deepswe": 46.4, "cost_per_trial": 0.39, "cost_per_solve": 0.89},
    "Pi": {"macro": 51.1, "terminal_bench": 59.5, "deepswe": 42.8, "cost_per_trial": 0.37, "cost_per_solve": 0.79},
    "ZCode": {"macro": 51.0, "terminal_bench": 58.8, "deepswe": 43.2, "cost_per_trial": 0.39, "cost_per_solve": 0.90},
    "Claude Code": {"macro": 50.7, "terminal_bench": 58.1, "deepswe": 43.3, "cost_per_trial": 0.44, "cost_per_solve": 1.04},
    "Cline": {"macro": 50.4, "terminal_bench": 61.0, "deepswe": 39.9, "cost_per_trial": 0.33, "cost_per_solve": 0.76},
    "Hermes Agent": {"macro": 49.9, "terminal_bench": 56.2, "deepswe": 43.7, "cost_per_trial": 0.42, "cost_per_solve": 0.93},
    "Codex": {"macro": 49.9, "terminal_bench": 61.9, "deepswe": 37.8, "cost_per_trial": 0.36, "cost_per_solve": 0.77},
    "OpenHands SDK": {"macro": 48.0, "terminal_bench": 58.4, "deepswe": 37.7, "cost_per_trial": 0.26, "cost_per_solve": 0.67},
    "oh-my-pi": {"macro": 47.7, "terminal_bench": 54.0, "deepswe": 41.3, "cost_per_trial": 0.53, "cost_per_solve": 1.29},
    "Antigravity CLI": {"macro": 46.8, "terminal_bench": 51.9, "deepswe": 41.8, "cost_per_trial": 0.61, "cost_per_solve": 3.75},
    "OpenClaw": {"macro": 46.4, "terminal_bench": 52.4, "deepswe": 40.4, "cost_per_trial": 0.26, "cost_per_solve": 0.78},
    "Reasonix": {"macro": 46.0, "terminal_bench": 57.4, "deepswe": 34.6, "cost_per_trial": 0.37, "cost_per_solve": 1.00},
    "Qwen Code": {"macro": 44.6, "terminal_bench": 54.2, "deepswe": 35.1, "cost_per_trial": 0.36, "cost_per_solve": 0.90},
    "fx": {"macro": 43.4, "terminal_bench": 51.8, "deepswe": 35.0, "cost_per_trial": 0.40, "cost_per_solve": 1.11},
    "Mistral Vibe": {"macro": 41.2, "terminal_bench": 48.9, "deepswe": 33.5, "cost_per_trial": 0.24, "cost_per_solve": 0.69},
}

MONEY_SAVE_FORBIDDEN = {"Antigravity CLI", "oh-my-pi", "Grok Build", "Claude Code"}
MONEY_SAVE_MAX_ATTEMPTS = 3
MONEY_SAVE_MAX_COST_USD = 1.00

DEFAULT_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "router_decisions.jsonl")


def _log_decision(record: dict[str, Any], log_path: str | None) -> None:
    if not log_path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(record) + "\n")


def _is_inkling(model: str) -> bool:
    return "inkling" in (model or "").strip().lower()


def _norm_task_type(task_type: str) -> str:
    return (task_type or "").strip().lower()


def _is_terminal_task(task_type: str) -> bool:
    t = _norm_task_type(task_type)
    return any(k in t for k in ("terminal-bench", "terminal_bench", "terminal", "shell", "bash", "cli"))


def _is_deepswe_task(task_type: str) -> bool:
    t = _norm_task_type(task_type)
    return any(k in t for k in ("deepswe", "deep_swe", "real repo", "real_repo", "repo"))


def route(
    model: str,
    task_type: str,
    budget: str = "balanced",
    *,
    mode: str = "standard",
    pi_adapter_available: bool = False,
    prior_failures: dict[str, int] | None = None,
    spent_usd: float = 0.0,
    attempts_used: int = 0,
    allow_slightly_more: bool = False,
    log_path: str | None = DEFAULT_LOG_PATH,
    result: str = "routed",
) -> dict[str, Any]:
    """Pick the best harness for {model, task_type, budget} using Harness Leaderboard v0.1.16.

    Returns {harness, reason, fallback, cost_per_solve, cost_per_trial, mode, ...}
    and logs every routing decision.
    """
    prior_failures = prior_failures or {}
    norm_mode = (mode or "standard").strip().lower()
    norm_budget = (budget or "balanced").strip().lower()

    if norm_mode == "money-save":
        return _route_money_save(
            model=model,
            task_type=task_type,
            budget=norm_budget,
            pi_adapter_available=pi_adapter_available,
            prior_failures=prior_failures,
            spent_usd=spent_usd,
            attempts_used=attempts_used,
            allow_slightly_more=allow_slightly_more,
            log_path=log_path,
            result=result,
        )

    # STANDARD MODE — exact rules 1-5 in order:
    fallback: list[str] = []
    if _is_inkling(model):
        if pi_adapter_available:
            harness = "Pi + adapter"
            cost_key = "Pi"
            reason = (
                "Rule 1: Inkling model with Pi adapter available -> Pi + adapter "
                "(Pi is best for Inkling at 24.5% macro, ahead of Copilot CLI 23.1% and OpenCode 21.3%)."
            )
        else:
            harness = "Pi"
            cost_key = "Pi"
            reason = (
                "Rule 1: Inkling model -> Pi "
                "(Pi is best for Inkling at 24.5% macro, ahead of Copilot CLI 23.1% and OpenCode 21.3%)."
            )
    elif _is_terminal_task(task_type):
        harness = "Copilot CLI"
        cost_key = "Copilot CLI"
        reason = "Rule 2: Terminal-Bench / shell / terminal work -> Copilot CLI (63.6% Terminal-Bench, #1)."
    elif _is_deepswe_task(task_type):
        harness = "DeepSeek Harness"
        cost_key = "DeepSeek Harness"
        fallback = ["OpenCode"]
        reason = "Rule 3: DeepSWE / real repo work -> DeepSeek Harness (46.4% DeepSWE, #1), fallback OpenCode (45.5%)."
    elif norm_budget in ("low", "cheap", "cost", "minimal"):
        harness = "OpenHands SDK"
        cost_key = "OpenHands SDK"
        fallback = ["OpenClaw", "Cline"]
        reason = (
            "Rule 4: Cost matters most -> OpenHands SDK ($0.67/solve, cheapest on board), "
            "fallback OpenClaw ($0.78/solve) or Cline ($0.76/solve)."
        )
    else:
        harness = "Copilot CLI"
        cost_key = "Copilot CLI"
        reason = "Rule 5: Highest score matters most -> Copilot CLI (53.2% macro, #1)."

    stats = LEADERBOARD_V0_1_16[cost_key]
    decision = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "standard",
        "model": model,
        "task_type": task_type,
        "budget": norm_budget,
        "harness": harness,
        "fallback": fallback,
        "reason": reason,
        "cost_per_trial": stats["cost_per_trial"],
        "cost_per_solve": stats["cost_per_solve"],
        "result": result,
    }
    _log_decision(decision, log_path)
    return decision


def _route_money_save(
    *,
    model: str,
    task_type: str,
    budget: str,
    pi_adapter_available: bool,
    prior_failures: dict[str, int],
    spent_usd: float,
    attempts_used: int,
    allow_slightly_more: bool,
    log_path: str | None,
    result: str,
) -> dict[str, Any]:
    """MONEY-SAVE MODE — exact rules 1-6 in order."""
    # Rule 6: Cap every run: max 3 attempts, max $1.00 per task, stop and report if hit.
    if attempts_used >= MONEY_SAVE_MAX_ATTEMPTS or spent_usd >= MONEY_SAVE_MAX_COST_USD:
        reason = (
            f"Rule 6 cap reached (attempts_used={attempts_used}/{MONEY_SAVE_MAX_ATTEMPTS}, "
            f"spent_usd=${spent_usd:.2f}/${MONEY_SAVE_MAX_COST_USD:.2f}): stop and report."
        )
        decision = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": "money-save",
            "model": model,
            "task_type": task_type,
            "budget": budget,
            "harness": None,
            "fallback": [],
            "reason": reason,
            "cost_per_trial": 0.0,
            "cost_per_solve": 0.0,
            "attempts_used": attempts_used,
            "spent_usd": round(spent_usd, 4),
            "cap_hit": True,
            "result": "cap_reached",
        }
        _log_decision(decision, log_path)
        return decision

    fallback: list[str] = []
    openhands_fails = prior_failures.get("OpenHands SDK", 0)

    # Rule 4: Inkling -> Pi ($0.79/solve, 24.5% macro, best for Inkling and still cheap)
    if _is_inkling(model):
        harness = "Pi + adapter" if pi_adapter_available else "Pi"
        cost_key = "Pi"
        reason = (
            "Money-save Rule 4: Inkling model -> Pi ($0.79/solve, 24.5% macro, best for Inkling and still cheap)."
        )
    # Rule 2: If OpenHands SDK failed twice on the same task, switch to OpenClaw ($0.78, $0.26/trial)
    elif openhands_fails >= 2:
        harness = "OpenClaw"
        cost_key = "OpenClaw"
        reason = (
            "Money-save Rule 2: OpenHands SDK failed twice on this task -> switch to OpenClaw "
            "($0.78/solve, same $0.26/trial)."
        )
    # Rule 3: Real repo task and can spend a little more -> OpenCode ($0.76/solve, 52.9% macro)
    elif _is_deepswe_task(task_type) and (allow_slightly_more or budget in ("medium", "balanced")):
        harness = "OpenCode"
        cost_key = "OpenCode"
        fallback = ["OpenHands SDK"]
        reason = (
            "Money-save Rule 3: Real repo task with small extra budget -> OpenCode "
            "($0.76/solve, 52.9% macro, cheaper than Copilot CLI $0.82/solve)."
        )
    # Rule 1: Default -> OpenHands SDK ($0.67/solve, cheapest on the board)
    else:
        harness = "OpenHands SDK"
        cost_key = "OpenHands SDK"
        fallback = ["OpenClaw"]
        reason = (
            "Money-save Rule 1: Default -> OpenHands SDK ($0.67/solve, $0.26/trial, cheapest per solve on board)."
        )

    assert cost_key not in MONEY_SAVE_FORBIDDEN, f"Money-save Rule 5 violated: {cost_key}"
    stats = LEADERBOARD_V0_1_16[cost_key]

    decision = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "money-save",
        "model": model,
        "task_type": task_type,
        "budget": budget,
        "harness": harness,
        "fallback": fallback,
        "reason": reason,
        "cost_per_trial": stats["cost_per_trial"],
        "cost_per_solve": stats["cost_per_solve"],
        "attempts_used": attempts_used,
        "spent_usd": round(spent_usd, 4),
        "cap_hit": False,
        "result": result,
    }
    _log_decision(decision, log_path)
    return decision


def main() -> None:
    ap = argparse.ArgumentParser(description="Harness Leaderboard v0.1.16 Router")
    ap.add_argument("--model", required=True, help="Model name (e.g. Inkling-2-Mini, DeepSeek V4 Pro)")
    ap.add_argument("--task-type", required=True, help="Task type (e.g. terminal-bench, deepswe, general)")
    ap.add_argument("--budget", default="balanced", help="Budget preference: low, balanced, unlimited")
    ap.add_argument("--money-save", action="store_true", help="Enable money-save mode (rules 1-6)")
    ap.add_argument("--pi-adapter", action="store_true", help="Indicate Pi adapter is available for Inkling")
    ap.add_argument("--openhands-failures", type=int, default=0, help="Prior OpenHands SDK failures on this task")
    ap.add_argument("--attempts-used", type=int, default=0, help="Attempts already used on this task")
    ap.add_argument("--spent-usd", type=float, default=0.0, help="USD already spent on this task")
    ap.add_argument("--log-path", default=DEFAULT_LOG_PATH, help="JSONL log file for routing decisions")
    args = ap.parse_args()

    out = route(
        model=args.model,
        task_type=args.task_type,
        budget=args.budget,
        mode="money-save" if args.money_save else "standard",
        pi_adapter_available=args.pi_adapter,
        prior_failures={"OpenHands SDK": args.openhands_failures},
        attempts_used=args.attempts_used,
        spent_usd=args.spent_usd,
        log_path=args.log_path,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
