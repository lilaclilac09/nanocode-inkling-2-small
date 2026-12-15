"""CLI entry point for the nanocodex + Inkling 2 Mini harness evaluation system.

Usage:
    python3 -m harness_eval acceptance
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .acceptance import DEFAULT_HARNESS_YAML, DEFAULT_RESULTS_DIR, run_acceptance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m harness_eval",
        description="Harness evaluation & RRSI acceptance for nanocodex + Inkling 2 Mini adapter.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    acc = sub.add_parser("acceptance", help="Run all acceptance gates and write JSON + Markdown reports.")
    acc.add_argument("--harness", type=Path, default=DEFAULT_HARNESS_YAML)
    acc.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)

    args = parser.parse_args(argv)

    if args.command == "acceptance":
        report = run_acceptance(harness_path=args.harness, results_dir=args.results_dir)
        print(json.dumps({
            "all_passed": report["all_passed"],
            "gate1_broken_sensors": report["gate1_broken_sensors"]["passed"],
            "gate2_injected_drift_rho": report["gate2_injected_drift_rho"]["passed"],
            "gate3_ordered_benchmarks": report["gate3_ordered_benchmarks"]["passed"],
            "gate4_rrsi_and_editor": report["gate4_rrsi_and_editor"]["passed"],
            "gate5_visible_vs_hidden": report["gate5_visible_vs_hidden"]["passed"],
            "json_report_path": report["json_report_path"],
            "markdown_report_path": report["markdown_report_path"],
        }, indent=2))
        print()
        print(report["gate5_visible_vs_hidden"]["markdown_table"])
        return 0 if report["all_passed"] else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
