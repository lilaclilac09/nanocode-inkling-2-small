"""Offline-only RSI loop for harness improvement.

Strict pipeline:
    failure log -> classify -> one change -> re-run -> human approval for promotion

Hard invariants:
  - Offline only: NO live self-modification in the public path.
  - Hidden-split guard: refuses any report with `split != "visible"` or
    `feedback_allowed == False` so hidden scores NEVER feed back into the loop.
  - One-change rule: each offline proposal modifies EXACTLY ONE harness field.
  - Before/after gate: every candidate is verified by `evaluate_harness_self_change`
    and automatically rolled back if there is no measured improvement.
  - Human approval gate: even verified improvements stay `pending_human_approval`
    until an explicit human approver calls `approve_and_promote()`.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from .before_after import BeforeAfterResult, diff_harness_configs, evaluate_harness_self_change
from .runner import EvalSuiteReport, FixedModelSpec, HarnessConfig, TaskExecutor

# Mapping from failure category -> single targeted harness parameter adjustment
_SINGLE_CHANGE_RULES: dict[str, tuple[str, Any, str]] = {
    "state_drift_rho": (
        "checkpoint_waiting_state",
        True,
        "Enable per-loop waiting-state checkpointing to keep rho < 1.0.",
    ),
    "sensor_compile": (
        "system_prompt",
        None,  # computed dynamically by appending compile-check instruction
        "Append explicit syntax/compile check instruction before finishing.",
    ),
    "sensor_behaviour": (
        "max_turns",
        None,  # computed dynamically (+2 turns)
        "Increase max_turns by 2 to allow verification and bug repair.",
    ),
    "sensor_style": (
        "system_prompt",
        None,  # computed dynamically by appending style instruction
        "Append explicit style-compliance instruction (line length <= 100, no unused imports).",
    ),
    "timeout": (
        "timeout_secs",
        None,  # computed dynamically (+60s)
        "Increase timeout_secs by 60s for multi-step tool tasks.",
    ),
    "execution_error": (
        "preload_context",
        True,
        "Enable preload_context so the harness sees workspace paths up front.",
    ),
}


@dataclass(frozen=True)
class FailureClassification:
    total_failures: int
    counts_by_category: dict[str, int]
    top_category: str | None
    affected_task_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HarnessChangeProposal:
    proposal_id: str
    created_at_unix: int
    top_failure_category: str
    changed_field: str
    old_value: Any
    new_value: Any
    rationale: str
    candidate_yaml: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OfflineRsiCycleResult:
    status: str  # "no_failures" | "rolled_back" | "pending_human_approval"
    failure_log_path: str
    classification: FailureClassification
    proposal: HarnessChangeProposal | None
    before_after: BeforeAfterResult | None
    approval_record_path: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "failure_log_path": self.failure_log_path,
            "classification": self.classification.to_dict(),
            "proposal": self.proposal.to_dict() if self.proposal else None,
            "before_after": self.before_after.to_dict() if self.before_after else None,
            "approval_record_path": self.approval_record_path,
        }


def log_visible_failures(report: EvalSuiteReport, log_path: Path) -> int:
    """Step 1: Append visible-split failures to the offline failure log.

    Refuses hidden reports so hidden scores NEVER feed back into the RSI loop.
    """
    if report.split != "visible" or not report.feedback_allowed:
        raise PermissionError(
            "Hidden evaluation results cannot feed back into the RSI failure log "
            f"(split={report.split!r}, feedback_allowed={report.feedback_allowed})."
        )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    ts = int(time.time())
    with open(log_path, "a", encoding="utf-8") as fp:
        for r in report.task_results:
            if r.passed:
                continue
            failed_sensors = [
                {"name": s.name, "metrics": s.metrics, "fix": s.fix}
                for s in r.sensors
                if not s.passed
            ]
            entry = {
                "timestamp_unix": ts,
                "split": report.split,
                "harness_id": report.harness_id,
                "harness_fingerprint": report.harness_fingerprint,
                "model_fingerprint": report.model_spec.fingerprint(),
                "task_id": r.task_id,
                "task_type": r.task_type,
                "failure_category": r.failure_category or "unknown",
                "max_rho": r.drift.max_rho,
                "drift_alarm": r.drift.alarm,
                "failed_sensors": failed_sensors,
                "cost_usd": r.cost_usd,
                "total_tokens": r.total_tokens,
            }
            fp.write(json.dumps(entry, sort_keys=False) + "\n")
            written += 1
    return written


def classify_failure_log(log_path: Path) -> FailureClassification:
    """Step 2: Classify logged visible failures by root-cause category."""
    if not log_path.exists():
        return FailureClassification(
            total_failures=0,
            counts_by_category={},
            top_category=None,
            affected_task_ids=[],
        )
    counts: dict[str, int] = {}
    task_ids: list[str] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("split") != "visible":
            raise PermissionError("Refusing to classify non-visible failure log entry.")
        cat = str(row.get("failure_category", "unknown"))
        counts[cat] = counts.get(cat, 0) + 1
        tid = str(row.get("task_id", ""))
        if tid and tid not in task_ids:
            task_ids.append(tid)

    total = sum(counts.values())
    top = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0] if counts else None
    return FailureClassification(
        total_failures=total,
        counts_by_category=counts,
        top_category=top,
        affected_task_ids=task_ids,
    )


def propose_one_change(
    baseline: HarnessConfig,
    classification: FailureClassification,
    *,
    override_field: str | None = None,
    override_value: Any = None,
    override_rationale: str | None = None,
) -> HarnessChangeProposal:
    """Step 3: Propose EXACTLY ONE atomic harness field change for the top failure category."""
    if classification.top_category is None and override_field is None:
        raise ValueError("Cannot propose a harness change when there are 0 classified failures.")

    cat = classification.top_category or "manual"
    candidate = baseline.to_yaml_dict()

    if override_field is not None:
        field_name = override_field
        old_val = candidate.get(field_name)
        new_val = override_value
        rationale = override_rationale or f"Manual single-field change to {field_name}."
    else:
        rule_field, rule_val, rationale = _SINGLE_CHANGE_RULES.get(
            cat,
            ("max_turns", None, "Increase max_turns by 2 to address uncategorized failures."),
        )
        field_name = rule_field
        old_val = candidate.get(field_name)
        if field_name == "system_prompt":
            suffix = (
                " Always run python3 -m py_compile on edited files before finishing."
                if cat == "sensor_compile"
                else " Keep all Python lines <= 100 chars with no trailing whitespace or unused imports."
            )
            base_prompt = str(old_val or "").strip()
            new_val = base_prompt if suffix.strip() in base_prompt else f"{base_prompt}{suffix}".strip()
        elif field_name == "max_turns":
            new_val = int(old_val or 10) + 2
        elif field_name == "timeout_secs":
            new_val = int(old_val or 120) + 60
        else:
            new_val = rule_val

    candidate[field_name] = new_val

    # Enforce strict one-change rule (or explicit no-op when testing rollback)
    candidate_cfg = HarnessConfig(
        harness_id=str(candidate["id"]),
        name=str(candidate["name"]),
        tools=str(candidate["tools"]),
        no_tools=bool(candidate["no_tools"]),
        thinking=str(candidate["thinking"]),
        preload_context=bool(candidate["preload_context"]),
        max_turns=int(candidate["max_turns"]),
        timeout_secs=int(candidate["timeout_secs"]),
        system_prompt=str(candidate["system_prompt"]),
        read_tolerance=float(candidate["read_tolerance"]),
        max_line_length=int(candidate["max_line_length"]),
        checkpoint_waiting_state=bool(candidate["checkpoint_waiting_state"]),
    )
    changed = diff_harness_configs(baseline, candidate_cfg)
    if len(changed) > 1:
        raise ValueError(f"Offline RSI enforces ONE change per cycle; got {len(changed)}: {changed}")

    ts = int(time.time())
    return HarnessChangeProposal(
        proposal_id=f"rsi-{baseline.harness_id}-{field_name}-{ts}",
        created_at_unix=ts,
        top_failure_category=cat,
        changed_field=field_name,
        old_value=old_val,
        new_value=new_val,
        rationale=rationale,
        candidate_yaml=candidate,
    )


def run_offline_rsi_cycle(
    visible_report: EvalSuiteReport,
    harness_path: Path,
    visible_tasks: list[dict[str, Any]],
    model_spec: FixedModelSpec,
    executor: TaskExecutor,
    *,
    work_dir: Path,
    override_field: str | None = None,
    override_value: Any = None,
    override_rationale: str | None = None,
) -> OfflineRsiCycleResult:
    """Run one complete offline RSI cycle:
    failure log -> classify -> one change -> re-run (before/after + auto-rollback) -> human approval record.

    Never promotes automatically; even verified improvements wait for `approve_and_promote()`.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    failure_log_path = work_dir / "failure_log.jsonl"

    log_visible_failures(visible_report, failure_log_path)
    classification = classify_failure_log(failure_log_path)

    if classification.total_failures == 0 and override_field is None:
        return OfflineRsiCycleResult(
            status="no_failures",
            failure_log_path=str(failure_log_path),
            classification=classification,
            proposal=None,
            before_after=None,
            approval_record_path=None,
        )

    baseline_cfg = HarnessConfig.from_yaml(harness_path)
    proposal = propose_one_change(
        baseline_cfg,
        classification,
        override_field=override_field,
        override_value=override_value,
        override_rationale=override_rationale,
    )

    # Run before/after gate on a staging copy so the production harness file is NEVER
    # promoted without explicit human approval.
    staging_path = work_dir / f"staging_{harness_path.name}"
    staging_path.write_bytes(harness_path.read_bytes())

    ba = evaluate_harness_self_change(
        staging_path,
        proposal.candidate_yaml,
        visible_tasks,
        model_spec,
        executor,
    )

    if ba.rolled_back:
        return OfflineRsiCycleResult(
            status="rolled_back",
            failure_log_path=str(failure_log_path),
            classification=classification,
            proposal=proposal,
            before_after=ba,
            approval_record_path=None,
        )

    # Verified improvement: write a pending human approval ticket (do NOT touch production harness_path)
    approval_path = work_dir / f"{proposal.proposal_id}_approval.json"
    ticket = {
        "proposal_id": proposal.proposal_id,
        "status": "pending_human_approval",
        "approved": False,
        "approver": None,
        "target_harness_path": str(harness_path),
        "staging_harness_path": str(staging_path),
        "proposal": proposal.to_dict(),
        "before_after_summary": {
            "before_score": ba.before_score,
            "after_score": ba.after_score,
            "score_delta": ba.score_delta,
            "before_cost_usd": ba.before_cost_usd,
            "after_cost_usd": ba.after_cost_usd,
            "cost_delta_usd": ba.cost_delta_usd,
            "gained_task_ids": ba.gained_task_ids,
            "regressed_task_ids": ba.regressed_task_ids,
        },
    }
    approval_path.write_text(json.dumps(ticket, indent=2) + "\n", encoding="utf-8")

    return OfflineRsiCycleResult(
        status="pending_human_approval",
        failure_log_path=str(failure_log_path),
        classification=classification,
        proposal=proposal,
        before_after=ba,
        approval_record_path=str(approval_path),
    )


def approve_and_promote(
    approval_record_path: Path,
    *,
    approver: str,
    approved: bool,
) -> dict[str, Any]:
    """Step 5: Explicit human approval gate for promoting a verified offline harness change."""
    if not approver or not approver.strip():
        raise ValueError("Explicit human approver identifier is required.")

    ticket = json.loads(approval_record_path.read_text(encoding="utf-8"))
    if ticket.get("status") != "pending_human_approval":
        raise ValueError(f"Ticket is not pending approval (status={ticket.get('status')!r}).")

    ticket["approver"] = approver.strip()
    ticket["reviewed_at_unix"] = int(time.time())

    if not approved:
        ticket["approved"] = False
        ticket["status"] = "rejected_by_human"
        approval_record_path.write_text(json.dumps(ticket, indent=2) + "\n", encoding="utf-8")
        return ticket

    target_path = Path(ticket["target_harness_path"])
    candidate_yaml = ticket["proposal"]["candidate_yaml"]
    target_path.write_text(yaml.safe_dump(candidate_yaml, sort_keys=False), encoding="utf-8")

    ticket["approved"] = True
    ticket["status"] = "promoted_with_human_approval"
    approval_record_path.write_text(json.dumps(ticket, indent=2) + "\n", encoding="utf-8")
    return ticket
