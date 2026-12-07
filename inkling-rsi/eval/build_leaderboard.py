#!/usr/bin/env python3
"""Step 7 — Script-generated Leaderboard from real CSVs (never hand-typed).

Ranking rule (stated at top of leaderboard):
  1. Pass rate (higher is better)
  2. Steps to correct answer (fewer is better; passing runs only)
  3. Median time in minutes (lower is better)
  4. Median cost in USD (lower is better)

A route that is fast but fails never ranks above a route that passes.
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def aggregate_group(rows: list[dict[str, str]]) -> dict[str, Any]:
    total = len(rows)
    passed_rows = [r for r in rows if r.get("passed", "").lower() in ("true", "yes", "1")]
    pass_rate = round(100.0 * len(passed_rows) / total, 1) if total else 0.0
    steps = [float(r["steps_to_pass"]) for r in passed_rows if float(r.get("steps_to_pass", -1)) > 0]
    med_steps = round(statistics.median(steps), 2) if steps else 999.0
    times = [float(r["time_min"]) for r in rows if r.get("time_min")]
    med_time = round(statistics.median(times), 4) if times else 999.0
    costs = [float(r["cost_usd"]) for r in rows if r.get("cost_usd")]
    med_cost = round(statistics.median(costs), 6) if costs else 0.0
    tools = [float(r["tool_calls"]) for r in rows if r.get("tool_calls")]
    med_tools = round(statistics.median(tools), 2) if tools else 0.0
    return {
        "runs": total,
        "passed": len(passed_rows),
        "pass_rate_pct": pass_rate,
        "median_steps": med_steps if steps else -1,
        "sort_steps": med_steps,
        "median_time_min": med_time,
        "median_tool_calls": med_tools,
        "median_cost_usd": med_cost,
    }


def rank_key(row: dict[str, Any]) -> tuple[float, float, float, float]:
    return (
        -float(row["pass_rate_pct"]),
        float(row["sort_steps"]),
        float(row["median_time_min"]),
        float(row["median_cost_usd"]),
    )


def main() -> None:
    harness_rows = load_csv(ROOT / "results" / "harness_vs_no_harness.csv")
    router_rows = load_csv(ROOT / "results" / "router_runs.csv")
    lora_rows = load_csv(ROOT / "results" / "lora_eval.csv")

    lb_rows: list[dict[str, Any]] = []

    # 1. Harnesses & Adapter (per model)
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in harness_rows:
        grouped[(r["model"], r["harness"], r["adapter"])].append(r)

    for (model, harness, adapter), grp in grouped.items():
        agg = aggregate_group(grp)
        lb_rows.append(
            {
                "category": "harness_adapter",
                "route": f"{model} / {harness} / adapter={adapter}",
                "model": model,
                "harness": harness,
                "adapter_or_patch": adapter,
                **agg,
            }
        )

    # 2. Routed system head-to-head
    if router_rows:
        agg = aggregate_group(router_rows)
        lb_rows.append(
            {
                "category": "routed_system",
                "route": "Inkling-2-Mini / ROUTER (lightest+escalate)",
                "model": "Inkling-2-Mini",
                "harness": "routed",
                "adapter_or_patch": "dynamic",
                **agg,
            }
        )

    # Sort harness/router entries
    lb_rows.sort(key=rank_key)

    # 3. LoRA patches (per brief_type)
    lora_grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in lora_rows:
        lora_grouped[(r["brief_type"], r["patch"])].append(r)
    lora_lb: list[dict[str, Any]] = []
    for (btype, patch), grp in lora_grouped.items():
        total = len(grp)
        passed = sum(1 for r in grp if r["passed"] == "yes")
        pr = round(100.0 * passed / total, 1) if total else 0.0
        med_lat = round(statistics.median(float(r["latency_sec"]) for r in grp) / 60.0, 5)
        med_style = round(statistics.median(float(r["style_match"]) for r in grp), 1)
        med_qual = round(statistics.median(float(r["quality"]) for r in grp), 1)
        lora_lb.append(
            {
                "category": f"lora_{btype}",
                "route": f"video:{btype} | {patch}",
                "model": "Inkling-video",
                "harness": "local-cut",
                "adapter_or_patch": patch,
                "runs": total,
                "passed": passed,
                "pass_rate_pct": pr,
                "median_steps": 1 if passed else -1,
                "sort_steps": 1.0 if passed else 999.0,
                "median_time_min": med_lat,
                "median_tool_calls": 0.0,
                "median_cost_usd": 0.0,
                "style_match": med_style,
                "quality": med_qual,
                "status": grp[0]["status"],
            }
        )
    lora_lb.sort(key=lambda x: (x["category"], *rank_key(x)))

    all_csv_rows = lb_rows + lora_lb
    csv_path = ROOT / "results" / "leaderboard.csv"
    fields = [
        "rank", "category", "route", "model", "harness", "adapter_or_patch",
        "runs", "passed", "pass_rate_pct", "median_steps", "median_time_min",
        "median_tool_calls", "median_cost_usd",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        for idx, r in enumerate(all_csv_rows, 1):
            row = {"rank": idx, **{k: r[k] for k in fields if k != "rank"}}
            w.writerow(row)

    # Human-readable Markdown
    md = [
        "# Leaderboard (Script-Generated from CSVs)",
        "",
        "**Ranking rule:** Pass rate first (higher is better), then median steps to correct answer (fewer is better), then median time (lower is better), then median cost (lower is better). A route that is fast but fails never ranks above a route that passes.",
        "",
        "## Harnesses, Adapter, and Routed System",
        "",
        "| Rank | Route | Runs | Passed | Pass Rate % | Median Steps | Median Time (min) | Median Tool Calls | Median Cost ($) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, r in enumerate(lb_rows, 1):
        steps_s = str(r["median_steps"]) if r["median_steps"] != -1 else "—"
        md.append(
            f"| {idx} | {r['route']} | {r['runs']} | {r['passed']} | {r['pass_rate_pct']}% | "
            f"{steps_s} | {r['median_time_min']} | {r['median_tool_calls']} | ${r['median_cost_usd']:.4f} |"
        )
    md.extend(
        [
            "",
            "## Models Status (Cross-Model)",
            "",
            "| Model | Status | Notes |",
            "|---|---|---|",
            "| Inkling 2 Mini | MEASURED | Official IQ4_NL GGUF + real `harness-hub/Inkling-2-Mini-pi-adapted` F16 LoRA on local CPU `llama.cpp` |",
            "| Inkling 2 Small | BLOCKED | 594 GB BF16 / 178 GB smallest GGUF exceeds VM 31 GB RAM & 104 GB disk |",
            "| Reference Upper-Bound Model | BLOCKED | No API key or pre-installed large model available; downloading new large model disallowed |",
            "",
            "## Video LoRA Patches (per brief type)",
            "",
            "| Brief Type | Patch | Status | Runs | Passed | Pass Rate % | Style Match (0–5) | Quality (0–5) | Median Time (min) | Cost ($) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in lora_lb:
        btype = r["category"].replace("lora_", "")
        md.append(
            f"| {btype} | {r['adapter_or_patch']} | {r['status']} | {r['runs']} | {r['passed']} | "
            f"{r['pass_rate_pct']}% | {r['style_match']} | {r['quality']} | {r['median_time_min']} | ${r['median_cost_usd']:.4f} |"
        )
    md.append("")
    md_path = ROOT / "results" / "leaderboard.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Generated {md_path} and {csv_path} ({len(all_csv_rows)} rows)")


if __name__ == "__main__":
    main()
