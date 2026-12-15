"""Layer 2: Sealed hidden task set and visible-vs-hidden overfitting gap report.

Follows RSI-Exam (arXiv:2612.12838) discipline:
  - Hidden tasks are sealed and verified disjoint from visible tasks.
  - Hidden evaluation runs ONLY at acceptance (`acceptance_mode=True`).
  - Hidden reports are marked `feedback_allowed=False` and NEVER feed back into
    the development or offline RSI loop.
  - Acceptance report shows visible score, hidden score, overfitting gap
    (`visible_score - hidden_score`), costs, and failure counts side by side.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .runner import (
    EvalSuiteReport,
    FixedModelSpec,
    HarnessConfig,
    TaskExecutor,
    assert_same_fixed_model,
    evaluate_suite,
)

DEFAULT_SEALED_HIDDEN_PATH = Path(__file__).resolve().parent / "sealed_hidden_tasks.json"


def compute_tasks_seal(tasks: list[dict[str, Any]]) -> str:
    canonical = json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_sealed_hidden_tasks(
    path: Path = DEFAULT_SEALED_HIDDEN_PATH,
    *,
    acceptance_mode: bool = False,
) -> list[dict[str, Any]]:
    """Load the sealed hidden task set. Refuses to load unless `acceptance_mode=True`."""
    if not acceptance_mode:
        raise PermissionError(
            "Hidden tasks are sealed during development and may only be loaded at acceptance "
            "(pass acceptance_mode=True)."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    tasks = raw["tasks"]
    expected_seal = raw.get("seal_sha256")
    actual_seal = compute_tasks_seal(tasks)
    if expected_seal != actual_seal:
        raise ValueError(
            f"Sealed hidden task integrity check failed: expected {expected_seal}, got {actual_seal}."
        )
    return tasks


def verify_disjoint(
    visible_tasks: list[dict[str, Any]],
    hidden_tasks: list[dict[str, Any]],
) -> None:
    """Verify visible and hidden task sets share zero IDs and zero prompts."""
    vis_ids = {t["id"] for t in visible_tasks}
    hid_ids = {t["id"] for t in hidden_tasks}
    overlap_ids = sorted(vis_ids & hid_ids)
    if overlap_ids:
        raise ValueError(f"Visible and hidden task IDs overlap: {overlap_ids}")

    vis_prompts = {t["prompt"].strip() for t in visible_tasks}
    hid_prompts = {t["prompt"].strip() for t in hidden_tasks}
    overlap_prompts = vis_prompts & hid_prompts
    if overlap_prompts:
        raise ValueError(f"Visible and hidden task prompts overlap ({len(overlap_prompts)} duplicate(s)).")


def evaluate_hidden_suite(
    harness: HarnessConfig,
    model_spec: FixedModelSpec,
    executor: TaskExecutor,
    *,
    acceptance_mode: bool = False,
    sealed_path: Path = DEFAULT_SEALED_HIDDEN_PATH,
    visible_tasks: list[dict[str, Any]] | None = None,
) -> EvalSuiteReport:
    """Run the sealed hidden task set once at acceptance. Never feeds back into dev/RSI."""
    hidden_tasks = load_sealed_hidden_tasks(sealed_path, acceptance_mode=acceptance_mode)
    if visible_tasks is not None:
        verify_disjoint(visible_tasks, hidden_tasks)
    return evaluate_suite(
        hidden_tasks,
        harness,
        model_spec,
        executor,
        split="hidden",
        feedback_allowed=False,
    )


@dataclass(frozen=True)
class VisibleVsHiddenComparison:
    harness_id: str
    harness_fingerprint: str
    model_fingerprint: str
    visible_tasks: int
    visible_passed: int
    visible_failed: int
    visible_score: float
    visible_cost_usd: float
    visible_tokens: int
    visible_cost_per_solve_usd: float | None
    visible_max_rho: float
    visible_drift_alarms: int
    hidden_tasks: int
    hidden_passed: int
    hidden_failed: int
    hidden_score: float
    hidden_cost_usd: float
    hidden_tokens: int
    hidden_cost_per_solve_usd: float | None
    hidden_max_rho: float
    hidden_drift_alarms: int
    overfitting_gap: float
    overfitting_gap_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown_table(self) -> str:
        def fmt_cps(val: float | None) -> str:
            return f"${val:.6f}" if val is not None else "N/A (0 solves)"

        lines = [
            "| Metric | Visible (Dev) | Hidden (Sealed Acceptance) | Gap / Delta |",
            "|---|---:|---:|---:|",
            f"| Score | {self.visible_score * 100:.1f}% ({self.visible_passed}/{self.visible_tasks}) "
            f"| {self.hidden_score * 100:.1f}% ({self.hidden_passed}/{self.hidden_tasks}) "
            f"| {self.overfitting_gap_pct:+.1f} pp (overfitting gap) |",
            f"| Failures counted | {self.visible_failed} | {self.hidden_failed} | {self.hidden_failed - self.visible_failed:+d} |",
            f"| Total cost (USD) | ${self.visible_cost_usd:.6f} | ${self.hidden_cost_usd:.6f} | ${self.hidden_cost_usd - self.visible_cost_usd:+.6f} |",
            f"| Cost / solve (USD) | {fmt_cps(self.visible_cost_per_solve_usd)} | {fmt_cps(self.hidden_cost_per_solve_usd)} | — |",
            f"| Total tokens | {self.visible_tokens} | {self.hidden_tokens} | {self.hidden_tokens - self.visible_tokens:+d} |",
            f"| Max state-drift rho | {self.visible_max_rho:.4f} | {self.hidden_max_rho:.4f} | {self.hidden_max_rho - self.visible_max_rho:+.4f} |",
            f"| Drift alarms (rho >= 1) | {self.visible_drift_alarms} | {self.hidden_drift_alarms} | {self.hidden_drift_alarms - self.visible_drift_alarms:+d} |",
        ]
        return "\n".join(lines)


def compare_visible_vs_hidden(
    visible_report: EvalSuiteReport,
    hidden_report: EvalSuiteReport,
) -> VisibleVsHiddenComparison:
    """Compare visible vs sealed hidden acceptance reports on the same fixed model & harness."""
    if visible_report.split != "visible":
        raise ValueError(f"Expected visible_report.split == 'visible', got {visible_report.split!r}")
    if hidden_report.split != "hidden":
        raise ValueError(f"Expected hidden_report.split == 'hidden', got {hidden_report.split!r}")
    assert_same_fixed_model(visible_report, hidden_report)
    if visible_report.harness_fingerprint != hidden_report.harness_fingerprint:
        raise ValueError(
            "Harness mismatch between visible and hidden reports "
            f"({visible_report.harness_fingerprint} != {hidden_report.harness_fingerprint})."
        )

    gap = round(visible_report.score - hidden_report.score, 4)
    return VisibleVsHiddenComparison(
        harness_id=visible_report.harness_id,
        harness_fingerprint=visible_report.harness_fingerprint,
        model_fingerprint=visible_report.model_spec.fingerprint(),
        visible_tasks=visible_report.tasks_total,
        visible_passed=visible_report.tasks_passed,
        visible_failed=visible_report.tasks_failed,
        visible_score=visible_report.score,
        visible_cost_usd=visible_report.total_cost_usd,
        visible_tokens=visible_report.total_tokens,
        visible_cost_per_solve_usd=visible_report.cost_per_solve_usd,
        visible_max_rho=visible_report.max_rho,
        visible_drift_alarms=visible_report.drift_alarms,
        hidden_tasks=hidden_report.tasks_total,
        hidden_passed=hidden_report.tasks_passed,
        hidden_failed=hidden_report.tasks_failed,
        hidden_score=hidden_report.score,
        hidden_cost_usd=hidden_report.total_cost_usd,
        hidden_tokens=hidden_report.total_tokens,
        hidden_cost_per_solve_usd=hidden_report.cost_per_solve_usd,
        hidden_max_rho=hidden_report.max_rho,
        hidden_drift_alarms=hidden_report.drift_alarms,
        overfitting_gap=gap,
        overfitting_gap_pct=round(gap * 100.0, 2),
    )
