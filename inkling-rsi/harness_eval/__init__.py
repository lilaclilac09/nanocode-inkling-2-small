"""Three-layer + RRSI harness evaluation for nanocodex + Inkling 2 Mini adapter.

Measures the HARNESS while keeping the model fixed:
  - Sensors (every run, fixed order): compile, behaviour, style + per-loop state-drift rho.
  - Benchmarks (in order):
      1. Terminal-Bench 2.1 + DeepSWE v1.1 subset (3 runs/task, 95% CI, overlap=tie)
      2. SWE-bench Pro public split (SWE-bench Verified explicitly blocked)
      3. Flex-RSI splits (dev labelled, validation withheld, test one-shot)
  - RRSI acceptance gates: leakage screen, noise floor, cost rule, historical floor
    + component pruning, before/after auto-rollback, frozen-improver test.
  - Paper 2 Editor-vs-Editor test: initial vs self-modified editor on identical targets,
    reporting editor advantage and tokens per edit.
  - Offline RSI loop: failure log -> classify -> one change -> re-run -> human approval.
"""

from .before_after import BeforeAfterResult, diff_harness_configs, evaluate_harness_self_change
from .benchmarks import (
    BENCHMARK_ORDER,
    BLOCKED_BENCHMARKS,
    FlexRsiSplits,
    LeaderboardComparison,
    MultiRunSummary,
    PairedCIDiff,
    build_swe_bench_pro_public_subset,
    compare_harnesses_leaderboard_protocol,
    compute_paired_95_ci,
    run_multi_trial_benchmark,
    validate_benchmark_name,
)
from .hidden import (
    DEFAULT_SEALED_HIDDEN_PATH,
    VisibleVsHiddenComparison,
    compare_visible_vs_hidden,
    compute_tasks_seal,
    evaluate_hidden_suite,
    load_sealed_hidden_tasks,
    verify_disjoint,
)
from .rrsi_gates import (
    EditorVsEditorResult,
    FrozenImproverResult,
    GateVerdict,
    HarnessEditOutcome,
    HistoricalFloorTracker,
    LeakageScreenResult,
    RrsiAcceptanceResult,
    check_cost_rule,
    check_noise_floor,
    evaluate_rrsi_candidate,
    prune_unhelpful_components,
    run_editor_vs_editor_test,
    run_frozen_improver_test,
    screen_leakage,
)
from .rsi_offline import (
    FailureClassification,
    HarnessChangeProposal,
    OfflineRsiCycleResult,
    approve_and_promote,
    classify_failure_log,
    log_visible_failures,
    propose_one_change,
    run_offline_rsi_cycle,
)
from .runner import (
    EvalSuiteReport,
    FixedModelSpec,
    HarnessConfig,
    TaskEvalResult,
    TaskExecutionOutcome,
    assert_same_fixed_model,
    evaluate_suite,
    evaluate_task,
    load_tasks_from_dir,
)
from .sensors import (
    SENSOR_ORDER,
    DriftLoopSample,
    SensorResult,
    StateDriftResult,
    StateDriftSensor,
    compute_rho,
    run_sensors,
)

__all__ = [
    "SENSOR_ORDER",
    "BENCHMARK_ORDER",
    "BLOCKED_BENCHMARKS",
    "DEFAULT_SEALED_HIDDEN_PATH",
    "DriftLoopSample",
    "SensorResult",
    "StateDriftResult",
    "StateDriftSensor",
    "compute_rho",
    "run_sensors",
    "FixedModelSpec",
    "HarnessConfig",
    "TaskExecutionOutcome",
    "TaskEvalResult",
    "EvalSuiteReport",
    "evaluate_task",
    "evaluate_suite",
    "load_tasks_from_dir",
    "assert_same_fixed_model",
    "VisibleVsHiddenComparison",
    "compute_tasks_seal",
    "load_sealed_hidden_tasks",
    "verify_disjoint",
    "evaluate_hidden_suite",
    "compare_visible_vs_hidden",
    "BeforeAfterResult",
    "diff_harness_configs",
    "evaluate_harness_self_change",
    "PairedCIDiff",
    "MultiRunSummary",
    "LeaderboardComparison",
    "FlexRsiSplits",
    "validate_benchmark_name",
    "compute_paired_95_ci",
    "run_multi_trial_benchmark",
    "compare_harnesses_leaderboard_protocol",
    "build_swe_bench_pro_public_subset",
    "LeakageScreenResult",
    "GateVerdict",
    "HistoricalFloorTracker",
    "RrsiAcceptanceResult",
    "HarnessEditOutcome",
    "EditorVsEditorResult",
    "FrozenImproverResult",
    "screen_leakage",
    "check_noise_floor",
    "check_cost_rule",
    "prune_unhelpful_components",
    "evaluate_rrsi_candidate",
    "run_editor_vs_editor_test",
    "run_frozen_improver_test",
    "FailureClassification",
    "HarnessChangeProposal",
    "OfflineRsiCycleResult",
    "log_visible_failures",
    "classify_failure_log",
    "propose_one_change",
    "run_offline_rsi_cycle",
    "approve_and_promote",
]
