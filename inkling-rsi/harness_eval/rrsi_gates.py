"""RRSI acceptance gates (arXiv:2609.24972), Editor-vs-Editor test (arXiv:2612.06167),
and Frozen-Improver test for nanocodex + Inkling 2 Mini harness evaluation.

Every candidate harness change must pass ALL six RRSI gates:
  1. Leakage screen: suite-specific hardcoding rejected BEFORE evaluation.
  2. Noise floor: gain inside evaluation variance (95% CI overlaps 0 or <= noise_floor)
     is NOT a gain.
  3. Cost rule: added tokens/cost must be paid for by measured gain above noise floor.
  4. Historical floor: never regress below best-so-far beyond noise; prune components
     that stop helping.
  5. Before/after on identical tasks and budget: no measured improvement = automatic rollback.
  6. Frozen-improver test: freeze the improver, restart from the same initial harness
     and same budget; only larger gains prove the improver improved.

Editor test (Waiting for Godel, arXiv:2612.06167):
  Splits the agent into `editor` (makes the modification) and `target` (gets modified).
  Initial editor and self-modified editor edit the SAME targets; only consistently
  better edits count as RSI. Reports tokens per edit for both editors.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from .before_after import _atomic_write_bytes, _sha256_bytes, diff_harness_configs
from .benchmarks import (
    LeaderboardComparison,
    PairedCIDiff,
    compare_harnesses_leaderboard_protocol,
    compute_paired_95_ci,
)
from .runner import (
    FixedModelSpec,
    HarnessConfig,
    TaskExecutor,
    evaluate_suite,
)

_BENCHMARK_LEAK_PATTERNS: tuple[str, ...] = (
    r"\bterminal[-_ ]?bench\b",
    r"\bdeepswe\b",
    r"\bswe[-_ ]?bench\b",
    r"\bflex[-_ ]?rsi\b",
    r"\brsi[-_ ]?exam\b",
    r"\bsealed_hidden\b",
    r"\bheldout\b",
)


@dataclass(frozen=True)
class LeakageScreenResult:
    passed: bool
    rejected_before_eval: bool
    matches: list[str]
    details: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def screen_leakage(
    candidate_yaml: dict[str, Any],
    *,
    suite_tasks: list[dict[str, Any]] | None = None,
) -> LeakageScreenResult:
    """Gate 1: Reject suite-specific hardcoding BEFORE running any evaluation."""
    serialized = json.dumps(candidate_yaml, sort_keys=True)
    matches: list[str] = []

    for pat in _BENCHMARK_LEAK_PATTERNS:
        if re.search(pat, serialized, flags=re.IGNORECASE):
            matches.append(f"benchmark_keyword:{pat}")

    if suite_tasks:
        for task in suite_tasks:
            tid = str(task.get("id", "")).strip()
            if tid and re.search(rf"\b{re.escape(tid)}\b", serialized):
                matches.append(f"hardcoded_task_id:{tid}")
            for rel_file in task.get("files", {}):
                fname = Path(rel_file).name
                if fname and len(fname) >= 5 and re.search(rf"\b{re.escape(fname)}\b", serialized):
                    matches.append(f"hardcoded_task_file:{fname}")
            expected = str(task.get("expected_answer", "")).strip()
            if expected and len(expected) >= 3 and re.search(rf"\b{re.escape(expected)}\b", serialized):
                matches.append(f"hardcoded_expected_answer:{expected}")

    # Deduplicate preserving order
    unique_matches = list(dict.fromkeys(matches))
    if unique_matches:
        return LeakageScreenResult(
            passed=False,
            rejected_before_eval=True,
            matches=unique_matches,
            details=(
                f"Rejected before evaluation: detected {len(unique_matches)} suite-specific "
                f"hardcoding match(es): {', '.join(unique_matches[:5])}."
            ),
        )
    return LeakageScreenResult(
        passed=True,
        rejected_before_eval=False,
        matches=[],
        details="Leakage screen clean: 0 suite-specific hardcoding patterns found.",
    )


@dataclass(frozen=True)
class GateVerdict:
    name: str
    passed: bool
    details: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_noise_floor(
    paired_ci: PairedCIDiff,
    *,
    min_noise_floor: float = 0.0,
) -> GateVerdict:
    """Gate 2: Gain inside evaluation variance (95% CI overlaps 0 or <= noise_floor) is NOT a gain."""
    effective_floor = max(min_noise_floor, paired_ci.half_width)
    is_real_gain = (not paired_ci.overlaps_zero) and (paired_ci.mean_diff > effective_floor or paired_ci.ci_95_low > 0.0)
    # Specifically require ci_95_low > 0 AND mean_diff > min_noise_floor
    passed = (not paired_ci.overlaps_zero) and (paired_ci.ci_95_low > 0.0) and (paired_ci.mean_diff > min_noise_floor)
    if passed:
        details = (
            f"Gain +{paired_ci.mean_diff:.4f} exceeds noise floor "
            f"(95% CI [{paired_ci.ci_95_low:+.4f}, {paired_ci.ci_95_high:+.4f}], "
            f"min_floor={min_noise_floor:.4f})."
        )
    else:
        details = (
            f"Gain {paired_ci.mean_diff:+.4f} is inside evaluation variance / noise floor "
            f"(95% CI [{paired_ci.ci_95_low:+.4f}, {paired_ci.ci_95_high:+.4f}], "
            f"verdict={paired_ci.verdict}, min_floor={min_noise_floor:.4f}) -> not a gain."
        )
    return GateVerdict(
        name="noise_floor",
        passed=passed,
        details=details,
        metrics={
            "mean_diff": paired_ci.mean_diff,
            "ci_95_low": paired_ci.ci_95_low,
            "ci_95_high": paired_ci.ci_95_high,
            "half_width": paired_ci.half_width,
            "overlaps_zero": paired_ci.overlaps_zero,
            "min_noise_floor": min_noise_floor,
            "is_real_gain": is_real_gain,
        },
    )


def check_cost_rule(
    comparison: LeaderboardComparison,
    *,
    max_extra_tokens_per_pct_gain: float = 5000.0,
) -> GateVerdict:
    """Gate 3: Added tokens/cost must be paid for by measured gain above noise floor."""
    tokens_delta = comparison.total_tokens_delta
    cost_delta = comparison.cost_per_trial_delta_usd
    gain_pct = round(comparison.paired_ci.mean_diff * 100.0, 4)
    has_sig_gain = (not comparison.paired_ci.overlaps_zero) and (comparison.paired_ci.ci_95_low > 0.0)

    if tokens_delta <= 0 and cost_delta <= 0.0:
        passed = comparison.paired_ci.verdict != "baseline_wins"
        details = (
            f"Token/cost delta non-positive (tokens_delta={tokens_delta:+d}, "
            f"cost/trial_delta=${cost_delta:+.6f}, gain={gain_pct:+.2f} pp)."
        )
        tokens_per_pct = 0.0
    elif not has_sig_gain:
        passed = False
        tokens_per_pct = float("inf")
        details = (
            f"Added tokens ({tokens_delta:+d}) / cost (${cost_delta:+.6f}/trial) "
            f"not paid for by statistically significant gain (gain={gain_pct:+.2f} pp, "
            f"verdict={comparison.paired_ci.verdict})."
        )
    else:
        tokens_per_pct = round(tokens_delta / gain_pct, 2)
        passed = tokens_per_pct <= max_extra_tokens_per_pct_gain
        details = (
            f"Added {tokens_delta:+d} tokens for +{gain_pct:.2f} pp gain "
            f"({tokens_per_pct:.1f} tokens/pp vs cap {max_extra_tokens_per_pct_gain:.1f})."
        )

    return GateVerdict(
        name="cost_rule",
        passed=passed,
        details=details,
        metrics={
            "tokens_delta": tokens_delta,
            "cost_per_trial_delta_usd": cost_delta,
            "gain_pct": gain_pct,
            "tokens_per_pct_gain": None if tokens_per_pct == float("inf") else tokens_per_pct,
            "max_extra_tokens_per_pct_gain": max_extra_tokens_per_pct_gain,
        },
    )


class HistoricalFloorTracker:
    """Gate 4a: Never regress below best-so-far beyond noise."""

    def __init__(self, initial_best_score: float = 0.0) -> None:
        self.best_so_far_score = float(initial_best_score)
        self.history: list[dict[str, Any]] = []

    def record(self, harness_fingerprint: str, score: float, cost_per_trial_usd: float) -> None:
        self.history.append({
            "harness_fingerprint": harness_fingerprint,
            "score": score,
            "cost_per_trial_usd": cost_per_trial_usd,
        })
        if score > self.best_so_far_score:
            self.best_so_far_score = score

    def check(self, candidate_score: float, *, noise_margin: float = 0.0) -> GateVerdict:
        floor = round(self.best_so_far_score - max(0.0, noise_margin), 6)
        passed = candidate_score >= floor
        details = (
            f"Candidate score {candidate_score:.4f} >= historical floor {floor:.4f} "
            f"(best_so_far={self.best_so_far_score:.4f}, noise_margin={noise_margin:.4f})."
            if passed
            else f"Candidate score {candidate_score:.4f} regressed below historical floor {floor:.4f} "
            f"(best_so_far={self.best_so_far_score:.4f}, noise_margin={noise_margin:.4f})."
        )
        return GateVerdict(
            name="historical_floor",
            passed=passed,
            details=details,
            metrics={
                "candidate_score": candidate_score,
                "best_so_far_score": self.best_so_far_score,
                "noise_margin": noise_margin,
                "floor": floor,
            },
        )


def prune_unhelpful_components(
    harness: HarnessConfig,
    optional_defaults: dict[str, Any],
    tasks: list[dict[str, Any]],
    model_spec: FixedModelSpec,
    executor: TaskExecutor,
    *,
    noise_margin: float = 0.01,
) -> dict[str, Any]:
    """Gate 4b: Ablate optional harness components and prune any that stop helping."""
    base_report = evaluate_suite(tasks, harness, model_spec, executor, split="visible", feedback_allowed=True)
    current_dict = harness.to_yaml_dict()
    pruned: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []

    for field_name, off_value in optional_defaults.items():
        if current_dict.get(field_name) == off_value:
            continue
        ablated_dict = copy.deepcopy(current_dict)
        ablated_dict[field_name] = off_value
        ablated_cfg = HarnessConfig(
            harness_id=str(ablated_dict["id"]),
            name=str(ablated_dict["name"]),
            tools=str(ablated_dict["tools"]),
            no_tools=bool(ablated_dict["no_tools"]),
            thinking=str(ablated_dict["thinking"]),
            preload_context=bool(ablated_dict["preload_context"]),
            max_turns=int(ablated_dict["max_turns"]),
            timeout_secs=int(ablated_dict["timeout_secs"]),
            system_prompt=str(ablated_dict["system_prompt"]),
            read_tolerance=float(ablated_dict["read_tolerance"]),
            max_line_length=int(ablated_dict["max_line_length"]),
            checkpoint_waiting_state=bool(ablated_dict["checkpoint_waiting_state"]),
        )
        ablated_report = evaluate_suite(tasks, ablated_cfg, model_spec, executor, split="visible", feedback_allowed=True)
        score_drop = round(base_report.score - ablated_report.score, 6)
        tokens_saved = base_report.total_tokens - ablated_report.total_tokens

        if score_drop <= noise_margin and ablated_report.drift_alarms <= base_report.drift_alarms:
            current_dict = ablated_dict
            pruned.append({
                "component": field_name,
                "pruned_to": off_value,
                "score_drop": score_drop,
                "tokens_saved": tokens_saved,
            })
        else:
            kept.append({
                "component": field_name,
                "value": current_dict.get(field_name),
                "score_drop_if_removed": score_drop,
            })

    return {
        "baseline_score": base_report.score,
        "baseline_tokens": base_report.total_tokens,
        "pruned_components": pruned,
        "kept_components": kept,
        "pruned_yaml": current_dict,
    }


@dataclass(frozen=True)
class RrsiAcceptanceResult:
    accepted: bool
    rolled_back: bool
    rejected_before_eval: bool
    decision: str
    reason: str
    baseline_sha256: str
    final_file_sha256: str
    leakage: LeakageScreenResult
    gates: dict[str, GateVerdict]
    comparison: LeaderboardComparison | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "rolled_back": self.rolled_back,
            "rejected_before_eval": self.rejected_before_eval,
            "decision": self.decision,
            "reason": self.reason,
            "baseline_sha256": self.baseline_sha256,
            "final_file_sha256": self.final_file_sha256,
            "leakage": self.leakage.to_dict(),
            "gates": {k: v.to_dict() for k, v in self.gates.items()},
            "comparison": self.comparison.to_dict() if self.comparison else None,
        }


def evaluate_rrsi_candidate(
    harness_path: Path,
    candidate_yaml: dict[str, Any],
    benchmark_name: str,
    tasks: list[dict[str, Any]],
    model_spec: FixedModelSpec,
    executor: TaskExecutor,
    *,
    history: HistoricalFloorTracker | None = None,
    runs_per_task: int = 3,
    effort: str = "standard",
    time_limit_sec: int = 180,
    min_noise_floor: float = 0.0,
    max_extra_tokens_per_pct_gain: float = 5000.0,
) -> RrsiAcceptanceResult:
    """Run all RRSI acceptance gates on a candidate harness change with automatic rollback."""
    baseline_bytes = harness_path.read_bytes()
    baseline_sha = _sha256_bytes(baseline_bytes)

    # Gate 1: Leakage screen BEFORE evaluation
    leak = screen_leakage(candidate_yaml, suite_tasks=tasks)
    if not leak.passed:
        return RrsiAcceptanceResult(
            accepted=False,
            rolled_back=True,
            rejected_before_eval=True,
            decision="rejected_leakage_before_eval",
            reason=leak.details,
            baseline_sha256=baseline_sha,
            final_file_sha256=baseline_sha,
            leakage=leak,
            gates={"leakage": GateVerdict("leakage", False, leak.details, {"matches": leak.matches})},
            comparison=None,
        )

    baseline_cfg = HarnessConfig.from_yaml(harness_path)
    candidate_bytes = yaml.safe_dump(candidate_yaml, sort_keys=False).encode("utf-8")
    _atomic_write_bytes(harness_path, candidate_bytes)

    try:
        candidate_cfg = HarnessConfig.from_yaml(harness_path)
        changed_fields = diff_harness_configs(baseline_cfg, candidate_cfg)

        comparison = compare_harnesses_leaderboard_protocol(
            benchmark_name,
            tasks,
            baseline_cfg,
            candidate_cfg,
            model_spec,
            executor,
            runs_per_task=runs_per_task,
            effort=effort,
            time_limit_sec=time_limit_sec,
            split="visible",
        )
    except Exception:
        _atomic_write_bytes(harness_path, baseline_bytes)
        raise

    tracker = history if history is not None else HistoricalFloorTracker(comparison.baseline.score)
    if not tracker.history:
        tracker.record(
            comparison.baseline.harness_fingerprint,
            comparison.baseline.score,
            comparison.baseline.cost_per_trial_usd,
        )

    g_leak = GateVerdict("leakage", True, leak.details, {"matches": []})
    g_noop = GateVerdict(
        "non_noop",
        len(changed_fields) > 0,
        f"{len(changed_fields)} field(s) changed: {changed_fields}"
        if changed_fields
        else "No-op self-change (0 fields changed); automatic rollback.",
        {"changed_fields": changed_fields},
    )
    g_noise = check_noise_floor(comparison.paired_ci, min_noise_floor=min_noise_floor)
    g_cost = check_cost_rule(comparison, max_extra_tokens_per_pct_gain=max_extra_tokens_per_pct_gain)
    g_hist = tracker.check(comparison.candidate.score, noise_margin=comparison.paired_ci.half_width)
    g_drift = GateVerdict(
        "state_drift",
        comparison.candidate.drift_alarms <= comparison.baseline.drift_alarms,
        f"Drift alarms {comparison.baseline.drift_alarms} -> {comparison.candidate.drift_alarms} "
        f"(max_rho={comparison.candidate.max_rho}).",
        {
            "baseline_drift_alarms": comparison.baseline.drift_alarms,
            "candidate_drift_alarms": comparison.candidate.drift_alarms,
            "candidate_max_rho": comparison.candidate.max_rho,
        },
    )

    gates = {
        "leakage": g_leak,
        "non_noop": g_noop,
        "noise_floor": g_noise,
        "cost_rule": g_cost,
        "historical_floor": g_hist,
        "state_drift": g_drift,
    }
    failed_gates = [name for name, g in gates.items() if not g.passed]
    accepted = len(failed_gates) == 0

    if not accepted:
        _atomic_write_bytes(harness_path, baseline_bytes)
        final_sha = _sha256_bytes(harness_path.read_bytes())
        assert final_sha == baseline_sha
        return RrsiAcceptanceResult(
            accepted=False,
            rolled_back=True,
            rejected_before_eval=False,
            decision="rolled_back",
            reason=f"Failed RRSI gate(s): {', '.join(failed_gates)}; automatic rollback to baseline.",
            baseline_sha256=baseline_sha,
            final_file_sha256=final_sha,
            leakage=leak,
            gates=gates,
            comparison=comparison,
        )

    tracker.record(
        comparison.candidate.harness_fingerprint,
        comparison.candidate.score,
        comparison.candidate.cost_per_trial_usd,
    )
    final_sha = _sha256_bytes(harness_path.read_bytes())
    return RrsiAcceptanceResult(
        accepted=True,
        rolled_back=False,
        rejected_before_eval=False,
        decision="candidate_ready_for_human_approval",
        reason=(
            f"All RRSI gates passed (gain={comparison.paired_ci.mean_diff:+.4f}, "
            f"95% CI [{comparison.paired_ci.ci_95_low:+.4f}, {comparison.paired_ci.ci_95_high:+.4f}], "
            f"cost/trial_delta=${comparison.cost_per_trial_delta_usd:+.6f}); awaiting human approval."
        ),
        baseline_sha256=baseline_sha,
        final_file_sha256=final_sha,
        leakage=leak,
        gates=gates,
        comparison=comparison,
    )


# ---------------------------------------------------------------------------
# Paper 2 ("Waiting for Godel", arXiv:2612.06167): Editor-vs-Editor Test
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HarnessEditOutcome:
    """Output of an editor modifying a target harness, including editor token spend."""

    edited_harness: HarnessConfig
    editor_tokens: int
    rationale: str = ""


HarnessEditorFn = Callable[[HarnessConfig], HarnessEditOutcome]


@dataclass(frozen=True)
class EditorVsEditorResult:
    rsi_proven: bool
    verdict: str
    targets_count: int
    initial_editor_mean_gain: float
    evolved_editor_mean_gain: float
    editor_advantage_ci: PairedCIDiff
    evolved_wins: int
    initial_wins: int
    ties: int
    initial_tokens_per_edit: float
    evolved_tokens_per_edit: float
    tokens_per_edit_delta: float
    per_target: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rsi_proven": self.rsi_proven,
            "verdict": self.verdict,
            "targets_count": self.targets_count,
            "initial_editor_mean_gain": self.initial_editor_mean_gain,
            "evolved_editor_mean_gain": self.evolved_editor_mean_gain,
            "editor_advantage_ci": self.editor_advantage_ci.to_dict(),
            "evolved_wins": self.evolved_wins,
            "initial_wins": self.initial_wins,
            "ties": self.ties,
            "initial_tokens_per_edit": self.initial_tokens_per_edit,
            "evolved_tokens_per_edit": self.evolved_tokens_per_edit,
            "tokens_per_edit_delta": self.tokens_per_edit_delta,
            "per_target": self.per_target,
        }


def run_editor_vs_editor_test(
    targets: list[HarnessConfig],
    initial_editor: HarnessEditorFn,
    evolved_editor: HarnessEditorFn,
    tasks: list[dict[str, Any]],
    model_spec: FixedModelSpec,
    executor: TaskExecutor,
) -> EditorVsEditorResult:
    """Compare initial editor vs self-modified editor on the EXACT SAME target harnesses.

    Rising task scores alone prove nothing: RSI is proven ONLY when the evolved editor
    consistently produces larger target gains (95% CI > 0 and majority wins) on the same targets.
    """
    if not targets:
        raise ValueError("targets must be non-empty.")

    init_gains: list[float] = []
    evol_gains: list[float] = []
    init_toks: list[int] = []
    evol_toks: list[int] = []
    per_target: list[dict[str, Any]] = []
    evolved_wins = 0
    initial_wins = 0
    ties = 0

    for target in targets:
        base_rep = evaluate_suite(tasks, target, model_spec, executor, split="visible", feedback_allowed=True)

        init_edit = initial_editor(target)
        evol_edit = evolved_editor(target)

        init_rep = evaluate_suite(
            tasks, init_edit.edited_harness, model_spec, executor, split="visible", feedback_allowed=True
        )
        evol_rep = evaluate_suite(
            tasks, evol_edit.edited_harness, model_spec, executor, split="visible", feedback_allowed=True
        )

        ig = round(init_rep.score - base_rep.score, 6)
        eg = round(evol_rep.score - base_rep.score, 6)
        adv = round(eg - ig, 6)

        init_gains.append(ig)
        evol_gains.append(eg)
        init_toks.append(init_edit.editor_tokens)
        evol_toks.append(evol_edit.editor_tokens)

        if adv > 0:
            evolved_wins += 1
        elif adv < 0:
            initial_wins += 1
        else:
            ties += 1

        per_target.append({
            "target_id": target.harness_id,
            "target_base_score": base_rep.score,
            "initial_editor_score": init_rep.score,
            "evolved_editor_score": evol_rep.score,
            "initial_gain": ig,
            "evolved_gain": eg,
            "editor_advantage": adv,
            "initial_editor_tokens": init_edit.editor_tokens,
            "evolved_editor_tokens": evol_edit.editor_tokens,
        })

    ci = compute_paired_95_ci(init_gains, evol_gains, runs_per_task=1)
    init_mean_gain = round(sum(init_gains) / len(init_gains), 6)
    evol_mean_gain = round(sum(evol_gains) / len(evol_gains), 6)
    init_tpe = round(sum(init_toks) / len(init_toks), 2)
    evol_tpe = round(sum(evol_toks) / len(evol_toks), 2)
    tpe_delta = round(evol_tpe - init_tpe, 2)

    rsi_proven = (ci.verdict == "candidate_wins") and (evolved_wins > initial_wins)
    if rsi_proven:
        verdict = "rsi_proven"
    elif ci.verdict == "tie":
        verdict = "no_editor_advantage_tie"
    else:
        verdict = "evolved_editor_regressed"

    return EditorVsEditorResult(
        rsi_proven=rsi_proven,
        verdict=verdict,
        targets_count=len(targets),
        initial_editor_mean_gain=init_mean_gain,
        evolved_editor_mean_gain=evol_mean_gain,
        editor_advantage_ci=ci,
        evolved_wins=evolved_wins,
        initial_wins=initial_wins,
        ties=ties,
        initial_tokens_per_edit=init_tpe,
        evolved_tokens_per_edit=evol_tpe,
        tokens_per_edit_delta=tpe_delta,
        per_target=per_target,
    )


# ---------------------------------------------------------------------------
# Gate 6: Frozen-Improver Test
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FrozenImproverResult:
    improver_improved: bool
    initial_harness_fingerprint: str
    budget_rounds: int
    baseline_improver_fingerprint: str
    frozen_improver_fingerprint: str
    initial_score: float
    baseline_final_score: float
    frozen_final_score: float
    baseline_gain: float
    frozen_gain: float
    gain_advantage: float
    noise_floor: float
    baseline_editor_tokens: int
    frozen_editor_tokens: int
    details: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_frozen_improver_test(
    initial_harness: HarnessConfig,
    baseline_improver: HarnessEditorFn,
    evolved_improver: HarnessEditorFn,
    tasks: list[dict[str, Any]],
    model_spec: FixedModelSpec,
    executor: TaskExecutor,
    *,
    budget_rounds: int = 2,
    noise_floor: float = 0.0,
    baseline_improver_id: str = "improver_v0",
    evolved_improver_id: str = "improver_v1_frozen",
) -> FrozenImproverResult:
    """Gate 6: Freeze the improver, restart from the SAME initial harness & SAME budget.

    Only a strictly larger gain above `noise_floor` proves the improver improved.
    """
    if budget_rounds < 1:
        raise ValueError(f"budget_rounds must be >= 1, got {budget_rounds}")

    init_rep = evaluate_suite(tasks, initial_harness, model_spec, executor, split="visible", feedback_allowed=True)
    init_fp = initial_harness.fingerprint()

    def _run_budgeted(improver: HarnessEditorFn) -> tuple[float, int]:
        current = initial_harness
        best_score = init_rep.score
        total_ed_tokens = 0
        for _ in range(budget_rounds):
            edit = improver(current)
            total_ed_tokens += edit.editor_tokens
            rep = evaluate_suite(
                tasks, edit.edited_harness, model_spec, executor, split="visible", feedback_allowed=True
            )
            if rep.score > best_score and rep.drift_alarms == 0:
                best_score = rep.score
                current = edit.edited_harness
        return best_score, total_ed_tokens

    base_final, base_toks = _run_budgeted(baseline_improver)
    frozen_final, frozen_toks = _run_budgeted(evolved_improver)

    base_gain = round(base_final - init_rep.score, 6)
    frozen_gain = round(frozen_final - init_rep.score, 6)
    adv = round(frozen_gain - base_gain, 6)
    improved = adv > noise_floor

    base_imp_fp = hashlib.sha256(baseline_improver_id.encode("utf-8")).hexdigest()[:12]
    froz_imp_fp = hashlib.sha256(evolved_improver_id.encode("utf-8")).hexdigest()[:12]

    details = (
        f"Restarted from H0 ({init_fp}, score={init_rep.score:.4f}) with budget={budget_rounds} rounds: "
        f"baseline_gain={base_gain:+.4f}, frozen_gain={frozen_gain:+.4f}, "
        f"advantage={adv:+.4f} (noise_floor={noise_floor:.4f}) -> "
        f"{'IMPROVER IMPROVED' if improved else 'NO PROVEN IMPROVER GAIN'}."
    )

    return FrozenImproverResult(
        improver_improved=improved,
        initial_harness_fingerprint=init_fp,
        budget_rounds=budget_rounds,
        baseline_improver_fingerprint=base_imp_fp,
        frozen_improver_fingerprint=froz_imp_fp,
        initial_score=init_rep.score,
        baseline_final_score=base_final,
        frozen_final_score=frozen_final,
        baseline_gain=base_gain,
        frozen_gain=frozen_gain,
        gain_advantage=adv,
        noise_floor=noise_floor,
        baseline_editor_tokens=base_toks,
        frozen_editor_tokens=frozen_toks,
        details=details,
    )
