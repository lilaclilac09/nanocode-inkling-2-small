"""Layer 3: Before/after harness self-change gate with automatic rollback.

Implements the editor-vs-target separation from "Waiting for Godel"
(arXiv:2612.06167):
  - Every harness self-change snapshots the baseline harness file first and
    measures baseline performance on the exact same fixed task set & fixed model.
  - The candidate harness change is applied and evaluated by the independent
    Layer 1 evaluator (the harness NEVER grades its own homework).
  - If there is no measured improvement (no-op, tie, task regression, or new
    drift alarm), the baseline harness snapshot is AUTOMATICALLY restored on
    disk and verified by SHA-256.
  - Measured improvements are NOT auto-promoted; they emit a promotion record
    awaiting explicit human approval.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from .runner import (
    EvalSuiteReport,
    FixedModelSpec,
    HarnessConfig,
    TaskExecutor,
    assert_same_fixed_model,
    evaluate_suite,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as fp:
        pending = Path(fp.name)
        try:
            fp.write(data)
            fp.flush()
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)


@dataclass(frozen=True)
class BeforeAfterResult:
    decision: str  # "rolled_back" | "candidate_ready_for_human_approval"
    improved: bool
    rolled_back: bool
    reason: str
    target_path: str
    baseline_sha256: str
    candidate_sha256: str
    final_file_sha256: str
    changed_fields: list[str]
    model_fingerprint: str
    before_score: float
    after_score: float
    score_delta: float
    before_cost_usd: float
    after_cost_usd: float
    cost_delta_usd: float
    before_tokens: int
    after_tokens: int
    before_failures: int
    after_failures: int
    before_drift_alarms: int
    after_drift_alarms: int
    regressed_task_ids: list[str]
    gained_task_ids: list[str]
    before_report: dict[str, Any]
    after_report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def diff_harness_configs(before: HarnessConfig, after: HarnessConfig) -> list[str]:
    b = before.to_yaml_dict()
    a = after.to_yaml_dict()
    keys = sorted(set(b) | set(a))
    return [k for k in keys if b.get(k) != a.get(k)]


def evaluate_harness_self_change(
    harness_path: Path,
    candidate_yaml_dict: dict[str, Any],
    tasks: list[dict[str, Any]],
    model_spec: FixedModelSpec,
    executor: TaskExecutor,
    *,
    allow_cost_only_improvement: bool = True,
) -> BeforeAfterResult:
    """Snapshot baseline, run before, apply candidate, run after, auto-rollback if no improvement.

    Independent evaluation is always performed by `evaluate_suite` (never by the harness).
    """
    baseline_bytes = harness_path.read_bytes()
    baseline_sha = _sha256_bytes(baseline_bytes)
    baseline_cfg = HarnessConfig.from_yaml(harness_path)

    # 1. Baseline measurement on the fixed visible task set
    before_report: EvalSuiteReport = evaluate_suite(
        tasks,
        baseline_cfg,
        model_spec,
        executor,
        split="visible",
        feedback_allowed=True,
    )

    # 2. Apply candidate harness config and re-run on the EXACT same tasks & model
    candidate_text = yaml.safe_dump(candidate_yaml_dict, sort_keys=False)
    candidate_bytes = candidate_text.encode("utf-8")
    candidate_sha = _sha256_bytes(candidate_bytes)

    _atomic_write_bytes(harness_path, candidate_bytes)
    try:
        candidate_cfg = HarnessConfig.from_yaml(harness_path)
        after_report: EvalSuiteReport = evaluate_suite(
            tasks,
            candidate_cfg,
            model_spec,
            executor,
            split="visible",
            feedback_allowed=True,
        )
    except Exception:
        # Never leave a broken candidate on disk
        _atomic_write_bytes(harness_path, baseline_bytes)
        raise

    assert_same_fixed_model(before_report, after_report)
    changed_fields = diff_harness_configs(baseline_cfg, candidate_cfg)

    before_by_id = {r.task_id: r.passed for r in before_report.task_results}
    after_by_id = {r.task_id: r.passed for r in after_report.task_results}
    regressed = sorted(tid for tid, ok in before_by_id.items() if ok and not after_by_id.get(tid, False))
    gained = sorted(tid for tid, ok in after_by_id.items() if ok and not before_by_id.get(tid, False))

    score_delta = round(after_report.score - before_report.score, 4)
    cost_delta = round(after_report.total_cost_usd - before_report.total_cost_usd, 6)

    # 3. Improvement check (strict: no-op or tie NEVER passes)
    improved = False
    if not changed_fields:
        reason = "No-op harness self-change (0 config fields changed); automatic rollback."
    elif regressed:
        reason = f"Task regression on {regressed}; automatic rollback."
    elif after_report.drift_alarms > before_report.drift_alarms:
        reason = (
            f"State-drift alarms increased ({before_report.drift_alarms} -> "
            f"{after_report.drift_alarms}); automatic rollback."
        )
    elif score_delta > 0:
        improved = True
        reason = (
            f"Measured score improvement {before_report.score:.4f} -> {after_report.score:.4f} "
            f"(+{score_delta:.4f}, gained={gained}, regressions=0, cost_delta=${cost_delta:+.6f}); "
            "awaiting human approval for promotion."
        )
    elif (
        allow_cost_only_improvement
        and score_delta == 0
        and after_report.tasks_passed > 0
        and cost_delta < 0
    ):
        improved = True
        reason = (
            f"Equal score ({after_report.score:.4f}, regressions=0) with measured cost reduction "
            f"${before_report.total_cost_usd:.6f} -> ${after_report.total_cost_usd:.6f} "
            f"(${cost_delta:+.6f}); awaiting human approval for promotion."
        )
    else:
        reason = (
            f"No measured improvement (score_delta={score_delta:+.4f}, "
            f"cost_delta=${cost_delta:+.6f}); automatic rollback."
        )

    # 4. Automatic rollback whenever not improved
    if not improved:
        _atomic_write_bytes(harness_path, baseline_bytes)
        final_sha = _sha256_bytes(harness_path.read_bytes())
        assert final_sha == baseline_sha, "Rollback integrity verification failed."
        decision = "rolled_back"
        rolled_back = True
    else:
        final_sha = _sha256_bytes(harness_path.read_bytes())
        decision = "candidate_ready_for_human_approval"
        rolled_back = False

    return BeforeAfterResult(
        decision=decision,
        improved=improved,
        rolled_back=rolled_back,
        reason=reason,
        target_path=str(harness_path),
        baseline_sha256=baseline_sha,
        candidate_sha256=candidate_sha,
        final_file_sha256=final_sha,
        changed_fields=changed_fields,
        model_fingerprint=model_spec.fingerprint(),
        before_score=before_report.score,
        after_score=after_report.score,
        score_delta=score_delta,
        before_cost_usd=before_report.total_cost_usd,
        after_cost_usd=after_report.total_cost_usd,
        cost_delta_usd=cost_delta,
        before_tokens=before_report.total_tokens,
        after_tokens=after_report.total_tokens,
        before_failures=before_report.tasks_failed,
        after_failures=after_report.tasks_failed,
        before_drift_alarms=before_report.drift_alarms,
        after_drift_alarms=after_report.drift_alarms,
        regressed_task_ids=regressed,
        gained_task_ids=gained,
        before_report=before_report.to_dict(),
        after_report=after_report.to_dict(),
    )
