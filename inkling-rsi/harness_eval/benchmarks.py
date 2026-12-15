"""Ordered benchmark protocols and Flex-RSI splits for harness evaluation.

Benchmarks (strictly in order):
  1. Terminal-Bench 2.1 + DeepSWE v1.1 subset (Harness Leaderboard protocol):
     same model, effort, tasks, time limit; only the harness changes;
     3 runs per task; 95% CI on the paired difference (overlap with 0 = tie);
     score and cost per trial reported together, failures counted.
  2. SWE-bench Pro public split as second ruler.
     SWE-bench Verified is explicitly BLOCKED (contaminated, deprecated by OpenAI).
  3. Flex-RSI splits for the RSI loop:
     - dev: labelled, visible during development
     - validation: withheld during dev, decides keep/discard
     - test: withheld and run ONCE at the end (one-shot guard; never feeds back)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from .hidden import verify_disjoint
from .runner import (
    EvalSuiteReport,
    FixedModelSpec,
    HarnessConfig,
    TaskEvalResult,
    TaskExecutor,
    evaluate_suite,
    evaluate_task,
)

BENCHMARK_ORDER: tuple[str, str, str] = (
    "terminal_bench_2_1_deepswe_1_1",
    "swe_bench_pro_public",
    "flex_rsi",
)

BLOCKED_BENCHMARKS: frozenset[str] = frozenset({
    "swe-bench-verified",
    "swe_bench_verified",
    "swebench-verified",
    "swebench_verified",
    "swe-bench verified",
})

# Two-sided 95% Student-t critical values by degrees of freedom (df = n - 1).
_T_CRIT_95: dict[int, float] = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    25: 2.060,
    29: 2.045,
}


def _t_critical_95(df: int) -> float:
    if df <= 0:
        return 1.96
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df >= 30:
        return 1.96
    # Nearest lower df key for conservative CI
    lower = max(k for k in _T_CRIT_95 if k < df)
    return _T_CRIT_95[lower]


def validate_benchmark_name(name: str) -> str:
    """Reject contaminated/deprecated benchmarks (specifically SWE-bench Verified)."""
    norm = name.strip().lower()
    if norm in BLOCKED_BENCHMARKS or ("swe" in norm and "verified" in norm):
        raise ValueError(
            f"Benchmark {name!r} is forbidden: SWE-bench Verified is contaminated and "
            "deprecated by OpenAI. Use 'swe_bench_pro_public' instead."
        )
    return norm


@dataclass(frozen=True)
class PairedCIDiff:
    n_tasks: int
    runs_per_task: int
    mean_diff: float
    std_err: float
    ci_95_low: float
    ci_95_high: float
    half_width: float
    overlaps_zero: bool
    verdict: str  # "candidate_wins" | "baseline_wins" | "tie"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_paired_95_ci(
    baseline_task_means: list[float],
    candidate_task_means: list[float],
    *,
    runs_per_task: int = 3,
) -> PairedCIDiff:
    """Compute paired 95% CI on (candidate - baseline). Overlap with 0 => tie."""
    if len(baseline_task_means) != len(candidate_task_means) or not baseline_task_means:
        raise ValueError("baseline_task_means and candidate_task_means must be equal non-empty lists.")
    diffs = [c - b for b, c in zip(baseline_task_means, candidate_task_means)]
    n = len(diffs)
    mean_d = sum(diffs) / n
    if n == 1:
        se = 0.0
    else:
        var = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(var / n)

    t_crit = _t_critical_95(n - 1)
    half = t_crit * se
    lo = mean_d - half
    hi = mean_d + half

    # Overlap with 0 (including exact 0) => tie
    overlaps_zero = lo <= 0.0 <= hi
    if overlaps_zero:
        verdict = "tie"
    elif lo > 0.0:
        verdict = "candidate_wins"
    else:
        verdict = "baseline_wins"

    return PairedCIDiff(
        n_tasks=n,
        runs_per_task=runs_per_task,
        mean_diff=round(mean_d, 6),
        std_err=round(se, 6),
        ci_95_low=round(lo, 6),
        ci_95_high=round(hi, 6),
        half_width=round(half, 6),
        overlaps_zero=overlaps_zero,
        verdict=verdict,
    )


@dataclass(frozen=True)
class MultiRunSummary:
    benchmark: str
    harness_id: str
    harness_fingerprint: str
    model_fingerprint: str
    effort: str
    time_limit_sec: int
    tasks_count: int
    runs_per_task: int
    total_trials: int
    trials_passed: int
    trials_failed: int
    score: float
    total_cost_usd: float
    cost_per_trial_usd: float
    cost_per_solve_usd: float | None
    total_tokens: int
    max_rho: float
    drift_alarms: int
    failures_by_category: dict[str, int]
    per_task_pass_rates: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LeaderboardComparison:
    benchmark: str
    effort: str
    time_limit_sec: int
    runs_per_task: int
    baseline: MultiRunSummary
    candidate: MultiRunSummary
    paired_ci: PairedCIDiff
    cost_per_trial_delta_usd: float
    total_tokens_delta: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "effort": self.effort,
            "time_limit_sec": self.time_limit_sec,
            "runs_per_task": self.runs_per_task,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "paired_ci": self.paired_ci.to_dict(),
            "cost_per_trial_delta_usd": self.cost_per_trial_delta_usd,
            "total_tokens_delta": self.total_tokens_delta,
        }


def run_multi_trial_benchmark(
    benchmark_name: str,
    tasks: list[dict[str, Any]],
    harness: HarnessConfig,
    model_spec: FixedModelSpec,
    executor: TaskExecutor,
    *,
    runs_per_task: int = 3,
    effort: str = "standard",
    time_limit_sec: int = 180,
    split: str = "visible",
) -> MultiRunSummary:
    """Run `runs_per_task` trials per task with fixed model, effort, and time limit."""
    bench = validate_benchmark_name(benchmark_name)
    if runs_per_task < 1:
        raise ValueError(f"runs_per_task must be >= 1, got {runs_per_task}")
    if not tasks:
        raise ValueError("tasks must be non-empty.")

    all_results: list[TaskEvalResult] = []
    per_task_rates: dict[str, float] = {}
    for task in tasks:
        task_passes = 0
        for _ in range(runs_per_task):
            r = evaluate_task(task, harness, model_spec, executor, split=split)
            all_results.append(r)
            if r.passed:
                task_passes += 1
        per_task_rates[task["id"]] = round(task_passes / runs_per_task, 6)

    total_trials = len(all_results)
    passed = sum(1 for r in all_results if r.passed)
    failed = total_trials - passed
    score = round(passed / total_trials, 6)
    total_cost = round(sum(r.cost_usd for r in all_results), 6)
    cost_per_trial = round(total_cost / total_trials, 6)
    cost_per_solve = round(total_cost / passed, 6) if passed > 0 else None
    total_tokens = sum(r.total_tokens for r in all_results)
    max_rho = round(max((r.drift.max_rho for r in all_results), default=0.0), 6)
    drift_alarms = sum(1 for r in all_results if r.drift.alarm)

    failures_by_cat: dict[str, int] = {}
    for r in all_results:
        if not r.passed:
            cat = r.failure_category or "unknown"
            failures_by_cat[cat] = failures_by_cat.get(cat, 0) + 1

    return MultiRunSummary(
        benchmark=bench,
        harness_id=harness.harness_id,
        harness_fingerprint=harness.fingerprint(),
        model_fingerprint=model_spec.fingerprint(),
        effort=effort,
        time_limit_sec=time_limit_sec,
        tasks_count=len(tasks),
        runs_per_task=runs_per_task,
        total_trials=total_trials,
        trials_passed=passed,
        trials_failed=failed,
        score=score,
        total_cost_usd=total_cost,
        cost_per_trial_usd=cost_per_trial,
        cost_per_solve_usd=cost_per_solve,
        total_tokens=total_tokens,
        max_rho=max_rho,
        drift_alarms=drift_alarms,
        failures_by_category=failures_by_cat,
        per_task_pass_rates=per_task_rates,
    )


def compare_harnesses_leaderboard_protocol(
    benchmark_name: str,
    tasks: list[dict[str, Any]],
    baseline_harness: HarnessConfig,
    candidate_harness: HarnessConfig,
    model_spec: FixedModelSpec,
    executor: TaskExecutor,
    *,
    runs_per_task: int = 3,
    effort: str = "standard",
    time_limit_sec: int = 180,
    split: str = "visible",
) -> LeaderboardComparison:
    """Harness Leaderboard protocol: identical model, effort, tasks, time limit; 3 runs/task; 95% CI."""
    bench = validate_benchmark_name(benchmark_name)
    if runs_per_task < 3:
        raise ValueError(f"Harness Leaderboard protocol requires >= 3 runs per task, got {runs_per_task}")

    base_sum = run_multi_trial_benchmark(
        bench,
        tasks,
        baseline_harness,
        model_spec,
        executor,
        runs_per_task=runs_per_task,
        effort=effort,
        time_limit_sec=time_limit_sec,
        split=split,
    )
    cand_sum = run_multi_trial_benchmark(
        bench,
        tasks,
        candidate_harness,
        model_spec,
        executor,
        runs_per_task=runs_per_task,
        effort=effort,
        time_limit_sec=time_limit_sec,
        split=split,
    )

    task_ids = [t["id"] for t in tasks]
    base_means = [base_sum.per_task_pass_rates[tid] for tid in task_ids]
    cand_means = [cand_sum.per_task_pass_rates[tid] for tid in task_ids]
    ci = compute_paired_95_ci(base_means, cand_means, runs_per_task=runs_per_task)

    return LeaderboardComparison(
        benchmark=bench,
        effort=effort,
        time_limit_sec=time_limit_sec,
        runs_per_task=runs_per_task,
        baseline=base_sum,
        candidate=cand_sum,
        paired_ci=ci,
        cost_per_trial_delta_usd=round(cand_sum.cost_per_trial_usd - base_sum.cost_per_trial_usd, 6),
        total_tokens_delta=cand_sum.total_tokens - base_sum.total_tokens,
    )


# ---------------------------------------------------------------------------
# Benchmark 3: Flex-RSI splits (dev labelled, validation withheld keep/discard,
#              test withheld & one-shot at end; hidden scores never feed back)
# ---------------------------------------------------------------------------

class FlexRsiSplits:
    """Enforces Flex-RSI dev / validation / one-shot test split discipline."""

    def __init__(
        self,
        dev_tasks: list[dict[str, Any]],
        validation_tasks: list[dict[str, Any]],
        test_tasks: list[dict[str, Any]],
    ) -> None:
        if not dev_tasks or not validation_tasks or not test_tasks:
            raise ValueError("Flex-RSI requires non-empty dev, validation, and test splits.")
        verify_disjoint(dev_tasks, validation_tasks)
        verify_disjoint(dev_tasks, test_tasks)
        verify_disjoint(validation_tasks, test_tasks)
        self._dev = list(dev_tasks)
        self._validation = list(validation_tasks)
        self._test = list(test_tasks)
        self._test_consumed = False

    @property
    def dev_tasks(self) -> list[dict[str, Any]]:
        return list(self._dev)

    @property
    def test_consumed(self) -> bool:
        return self._test_consumed

    def evaluate_dev(
        self,
        harness: HarnessConfig,
        model_spec: FixedModelSpec,
        executor: TaskExecutor,
    ) -> EvalSuiteReport:
        """Dev split: labelled and visible during development (feedback allowed)."""
        return evaluate_suite(
            self._dev,
            harness,
            model_spec,
            executor,
            split="visible",
            feedback_allowed=True,
        )

    def evaluate_validation(
        self,
        harness: HarnessConfig,
        model_spec: FixedModelSpec,
        executor: TaskExecutor,
    ) -> EvalSuiteReport:
        """Validation split: withheld from dev, decides keep/discard, never feeds back."""
        return evaluate_suite(
            self._validation,
            harness,
            model_spec,
            executor,
            split="hidden",
            feedback_allowed=False,
        )

    def evaluate_test_once(
        self,
        harness: HarnessConfig,
        model_spec: FixedModelSpec,
        executor: TaskExecutor,
    ) -> EvalSuiteReport:
        """Test split: withheld and run ONCE at the end. Second call is refused."""
        if self._test_consumed:
            raise PermissionError(
                "Flex-RSI test split is one-shot and has already been evaluated. "
                "Do not re-run or feed test scores back into development."
            )
        self._test_consumed = True
        return evaluate_suite(
            self._test,
            harness,
            model_spec,
            executor,
            split="hidden",
            feedback_allowed=False,
        )


def build_swe_bench_pro_public_subset() -> list[dict[str, Any]]:
    """Representative SWE-bench Pro public split subset (distinct from SWE-bench Verified)."""
    return [
        {
            "id": "sbp_01",
            "benchmark": "swe_bench_pro_public",
            "task_type": "fix_test",
            "domain": "code",
            "prompt": "Fix `backoff.py` so exponential retry delay caps at `max_delay` and `python3 -m unittest test_backoff.py` passes.",
            "files": {
                "backoff.py": (
                    "def compute_delay(attempt: int, base: float = 0.5, max_delay: float = 5.0) -> float:\n"
                    "    if attempt < 0:\n"
                    "        raise ValueError('attempt must be >= 0')\n"
                    "    return base * (2 ** attempt)\n"
                ),
                "test_backoff.py": (
                    "import unittest\n"
                    "from backoff import compute_delay\n\n\n"
                    "class TestBackoff(unittest.TestCase):\n"
                    "    def test_cap(self):\n"
                    "        self.assertEqual(compute_delay(0, 0.5, 5.0), 0.5)\n"
                    "        self.assertEqual(compute_delay(2, 0.5, 5.0), 2.0)\n"
                    "        self.assertEqual(compute_delay(5, 0.5, 5.0), 5.0)\n\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
            "check_type": "command",
            "verify_cmd": "python3 -m unittest test_backoff.py",
        },
        {
            "id": "sbp_02",
            "benchmark": "swe_bench_pro_public",
            "task_type": "fix_test",
            "domain": "code",
            "prompt": "Fix `urljoin_norm.py` so duplicate slashes in path are collapsed without breaking scheme `://` and `python3 -m unittest test_urljoin_norm.py` passes.",
            "files": {
                "urljoin_norm.py": (
                    "def normalize_url(base: str, path: str) -> str:\n"
                    "    return base + '/' + path\n"
                ),
                "test_urljoin_norm.py": (
                    "import unittest\n"
                    "from urljoin_norm import normalize_url\n\n\n"
                    "class TestUrlNorm(unittest.TestCase):\n"
                    "    def test_norm(self):\n"
                    "        u1 = normalize_url('https://api.example.com/', '/v1//items')\n"
                    "        self.assertEqual(u1, 'https://api.example.com/v1/items')\n"
                    "        u2 = normalize_url('https://api.example.com', 'v1/items')\n"
                    "        self.assertEqual(u2, 'https://api.example.com/v1/items')\n\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
            "check_type": "command",
            "verify_cmd": "python3 -m unittest test_urljoin_norm.py",
        },
        {
            "id": "sbp_03",
            "benchmark": "swe_bench_pro_public",
            "task_type": "small_code_change",
            "domain": "code",
            "prompt": "Fix `lru_mini.py` so `get` refreshes recency and `python3 -m unittest test_lru_mini.py` passes.",
            "files": {
                "lru_mini.py": (
                    "from collections import OrderedDict\n\n\n"
                    "class MiniLRU:\n"
                    "    def __init__(self, capacity: int):\n"
                    "        self.capacity = capacity\n"
                    "        self._data = OrderedDict()\n\n"
                    "    def get(self, key):\n"
                    "        return self._data.get(key)\n\n"
                    "    def put(self, key, value):\n"
                    "        self._data[key] = value\n"
                    "        self._data.move_to_end(key)\n"
                    "        if len(self._data) > self.capacity:\n"
                    "            self._data.popitem(last=False)\n"
                ),
                "test_lru_mini.py": (
                    "import unittest\n"
                    "from lru_mini import MiniLRU\n\n\n"
                    "class TestMiniLRU(unittest.TestCase):\n"
                    "    def test_recency(self):\n"
                    "        cache = MiniLRU(2)\n"
                    "        cache.put('a', 1)\n"
                    "        cache.put('b', 2)\n"
                    "        self.assertEqual(cache.get('a'), 1)\n"
                    "        cache.put('c', 3)\n"
                    "        self.assertEqual(cache.get('a'), 1)\n"
                    "        self.assertIsNone(cache.get('b'))\n\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
            "check_type": "command",
            "verify_cmd": "python3 -m unittest test_lru_mini.py",
        },
    ]
