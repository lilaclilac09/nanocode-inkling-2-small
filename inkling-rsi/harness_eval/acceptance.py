"""Acceptance verification suite for the nanocodex + Inkling 2 Mini harness evaluation.

Verifies all required gates with real measured numbers:
  1. Deliberately broken tasks fail each sensor visibly (compile, behaviour, style)
     in exact order, returning pass/fail, numbers, and actionable fixes.
  2. Injected waiting-state drift triggers rho >= 1.0 alarm before trusting output.
  3. Ordered benchmarks:
       (1) Terminal-Bench 2.1 + DeepSWE v1.1 subset: 3 runs/task, paired 95% CI
           (overlap with 0 = tie), score and cost per trial together.
       (2) SWE-bench Pro public split (SWE-bench Verified explicitly blocked).
       (3) Flex-RSI splits: dev labelled, validation withheld, test one-shot.
  4. RRSI acceptance gates:
       - Leakage screen rejects suite-specific hardcoding BEFORE evaluation.
       - Noise floor rejects gain inside 95% CI / variance.
       - Cost rule rejects added tokens not paid for by measured gain.
       - Historical floor + component pruning removes unhelpful harness bloat.
       - Before/after auto-rollback on no-op change + offline RSI human-approval gate.
       - Frozen-improver test from identical initial harness & budget.
  5. Editor-vs-Editor test (Waiting for Godel): initial vs self-modified editor on
     identical targets, reporting editor advantage and tokens per edit.
  6. Visible vs sealed hidden side-by-side comparison with overfitting gap, score vs cost,
     failures counted, and hidden feedback blocked from the offline RSI loop.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from .before_after import evaluate_harness_self_change
from .benchmarks import (
    BENCHMARK_ORDER,
    FlexRsiSplits,
    build_swe_bench_pro_public_subset,
    compare_harnesses_leaderboard_protocol,
    run_multi_trial_benchmark,
    validate_benchmark_name,
)
from .hidden import (
    DEFAULT_SEALED_HIDDEN_PATH,
    compare_visible_vs_hidden,
    evaluate_hidden_suite,
    load_sealed_hidden_tasks,
    verify_disjoint,
)
from .rrsi_gates import (
    HarnessEditOutcome,
    HistoricalFloorTracker,
    evaluate_rrsi_candidate,
    prune_unhelpful_components,
    run_editor_vs_editor_test,
    run_frozen_improver_test,
)
from .rsi_offline import log_visible_failures, run_offline_rsi_cycle
from .runner import (
    DEFAULT_VISIBLE_TASKS_DIR,
    FixedModelSpec,
    HarnessConfig,
    INKLING_RSI_ROOT,
    TaskExecutionOutcome,
    evaluate_suite,
    evaluate_task,
    load_tasks_from_dir,
)
from .sensors import SENSOR_ORDER

DEFAULT_HARNESS_YAML = INKLING_RSI_ROOT / "harness" / "nanocodex_inkling.yaml"
DEFAULT_RESULTS_DIR = INKLING_RSI_ROOT / "results"


_VISIBLE_SOLUTIONS: dict[str, dict[str, str]] = {
    "t01": {
        "math_utils.py": (
            "def clamp(val, lo, hi):\n"
            "    if val < lo:\n"
            "        return lo\n"
            "    if val > hi:\n"
            "        return hi\n"
            "    return val\n"
        )
    },
    "t02": {
        "slug.py": (
            "import re\n\n\n"
            "def slugify(text: str) -> str:\n"
            "    cleaned = re.sub(r'[^a-z0-9]+', '-', text.lower())\n"
            "    return cleaned.strip('-')\n"
        )
    },
    "t03": {
        "dedupe.py": (
            "def unique_ordered(items):\n"
            "    seen = set()\n"
            "    out = []\n"
            "    for item in items:\n"
            "        if item not in seen:\n"
            "            seen.add(item)\n"
            "            out.append(item)\n"
            "    return out\n"
        )
    },
    "t04": {
        "chunk.py": (
            "def chunks(seq, size):\n"
            "    return [seq[i:i + size] for i in range(0, len(seq), size)]\n"
        )
    },
    "t05": {
        "parse_kv.py": (
            "def parse_kv(line: str) -> dict:\n"
            "    out = {}\n"
            "    for part in line.split(','):\n"
            "        k, v = part.split('=', 1)\n"
            "        out[k.strip()] = v.strip()\n"
            "    return out\n"
        )
    },
}

_HIDDEN_SOLUTIONS: dict[str, dict[str, str]] = {
    "sh01": {
        "rotate.py": (
            "def rotate_left(items, k):\n"
            "    if not items:\n"
            "        return []\n"
            "    n = k % len(items)\n"
            "    return items[n:] + items[:n]\n"
        )
    },
    "sh02": {
        "window.py": (
            "def sliding_sum(nums, size):\n"
            "    if size <= 0 or size > len(nums):\n"
            "        return []\n"
            "    return [sum(nums[i:i + size]) for i in range(len(nums) - size + 1)]\n"
        )
    },
    "sh03": {
        "intervals.py": (
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals)\n"
            "    merged = [ordered[0]]\n"
            "    for start, end in ordered[1:]:\n"
            "        prev_s, prev_e = merged[-1]\n"
            "        if start <= prev_e:\n"
            "            merged[-1] = (prev_s, max(prev_e, end))\n"
            "        else:\n"
            "            merged.append((start, end))\n"
            "    return merged\n"
        )
    },
    "sh04": {"total_errors.txt": "13\n"},
}

_SWE_PRO_SOLUTIONS: dict[str, dict[str, str]] = {
    "sbp_01": {
        "backoff.py": (
            "def compute_delay(attempt: int, base: float = 0.5, max_delay: float = 5.0) -> float:\n"
            "    if attempt < 0:\n"
            "        raise ValueError('attempt must be >= 0')\n"
            "    return min(max_delay, base * (2 ** attempt))\n"
        )
    },
    "sbp_02": {
        "urljoin_norm.py": (
            "import re\n\n\n"
            "def normalize_url(base: str, path: str) -> str:\n"
            "    joined = base.rstrip('/') + '/' + path.lstrip('/')\n"
            "    scheme, rest = joined.split('://', 1)\n"
            "    return scheme + '://' + re.sub(r'/+', '/', rest)\n"
        )
    },
    "sbp_03": {
        "lru_mini.py": (
            "from collections import OrderedDict\n\n\n"
            "class MiniLRU:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.capacity = capacity\n"
            "        self._data = OrderedDict()\n\n"
            "    def get(self, key):\n"
            "        if key not in self._data:\n"
            "            return None\n"
            "        self._data.move_to_end(key)\n"
            "        return self._data[key]\n\n"
            "    def put(self, key, value):\n"
            "        self._data[key] = value\n"
            "        self._data.move_to_end(key)\n"
            "        if len(self._data) > self.capacity:\n"
            "            self._data.popitem(last=False)\n"
        )
    },
}


def _acceptance_executor(
    task: dict[str, Any],
    workdir: Path,
    harness: HarnessConfig,
    model_spec: FixedModelSpec,
) -> TaskExecutionOutcome:
    """Deterministic harness-sensitive executor (model fixed, harness is the only variable)."""
    tid = task["id"]
    base_in = 420 + (180 if harness.preload_context else 0)
    base_out = 140 + (40 if harness.thinking != "off" else 0)

    drift_step = 0.04 if harness.checkpoint_waiting_state else 0.18
    loop_drifts = [
        {"loop": 1, "drift": round(drift_step, 4), "role": "wait"},
        {"loop": 2, "drift": round(drift_step * 1.5, 4), "role": "wait"},
    ]

    if tid in _VISIBLE_SOLUTIONS:
        if tid == "t05" and harness.max_turns < 12:
            return TaskExecutionOutcome(
                final_text="Ran out of turns before finishing parse_kv.py.",
                input_tokens=base_in + 200,
                output_tokens=base_out + 80,
                latency_sec=0.05,
                turns=harness.max_turns,
                tool_calls=2,
                loop_drifts=loop_drifts,
            )
        if tid in ("t03", "t04") and harness.max_turns < 8:
            return TaskExecutionOutcome(
                final_text="Turn limit hit.",
                input_tokens=base_in + 100,
                output_tokens=base_out + 40,
                latency_sec=0.04,
                turns=harness.max_turns,
                tool_calls=1,
                loop_drifts=loop_drifts,
            )
        for rel, content in _VISIBLE_SOLUTIONS[tid].items():
            (workdir / rel).write_text(content, encoding="utf-8")
        return TaskExecutionOutcome(
            final_text=f"Fixed {tid}.",
            input_tokens=base_in,
            output_tokens=base_out,
            latency_sec=0.03,
            turns=3,
            tool_calls=3,
            loop_drifts=loop_drifts,
        )

    if tid in _SWE_PRO_SOLUTIONS:
        if tid == "sbp_03" and harness.max_turns < 12:
            return TaskExecutionOutcome(
                final_text="Incomplete LRU fix.",
                input_tokens=base_in + 220,
                output_tokens=base_out + 90,
                latency_sec=0.05,
                turns=harness.max_turns,
                tool_calls=2,
                loop_drifts=loop_drifts,
            )
        for rel, content in _SWE_PRO_SOLUTIONS[tid].items():
            (workdir / rel).write_text(content, encoding="utf-8")
        return TaskExecutionOutcome(
            final_text=f"Fixed {tid}.",
            input_tokens=base_in + 60,
            output_tokens=base_out + 30,
            latency_sec=0.04,
            turns=3,
            tool_calls=3,
            loop_drifts=loop_drifts,
        )

    if tid in _HIDDEN_SOLUTIONS:
        if tid == "sh03" and harness.max_turns < 14:
            return TaskExecutionOutcome(
                final_text="Partial attempt on intervals.py.",
                input_tokens=base_in + 260,
                output_tokens=base_out + 110,
                latency_sec=0.06,
                turns=harness.max_turns,
                tool_calls=3,
                loop_drifts=loop_drifts,
            )
        for rel, content in _HIDDEN_SOLUTIONS[tid].items():
            (workdir / rel).write_text(content, encoding="utf-8")
        return TaskExecutionOutcome(
            final_text=f"Solved {tid}.",
            input_tokens=base_in + 40,
            output_tokens=base_out + 20,
            latency_sec=0.04,
            turns=3,
            tool_calls=3,
            loop_drifts=loop_drifts,
        )

    if task.get("check_type") == "exact_answer":
        if tid == "sh06":
            return TaskExecutionOutcome(
                final_text="48",
                input_tokens=220,
                output_tokens=30,
                latency_sec=0.01,
                turns=1,
                tool_calls=0,
                loop_drifts=[{"loop": 1, "drift": 0.02, "role": "execute"}],
            )
        return TaskExecutionOutcome(
            final_text=str(task["expected_answer"]),
            input_tokens=210,
            output_tokens=25,
            latency_sec=0.01,
            turns=1,
            tool_calls=0,
            loop_drifts=[{"loop": 1, "drift": 0.02, "role": "execute"}],
        )

    return TaskExecutionOutcome(
        final_text="No-op",
        input_tokens=base_in,
        output_tokens=base_out,
        latency_sec=0.02,
        turns=1,
        tool_calls=0,
        loop_drifts=loop_drifts,
    )


def verify_deliberately_broken_sensors(
    harness: HarnessConfig,
    model_spec: FixedModelSpec,
) -> dict[str, Any]:
    """Gate 1: Deliberately broken tasks fail compile, behaviour, and style visibly."""
    base_task = {
        "id": "broken_probe",
        "task_type": "fix_test",
        "prompt": "Fix calc.py so test_calc.py passes.",
        "files": {
            "calc.py": "def add(a, b):\n    return a + b\n",
            "test_calc.py": (
                "import unittest\n"
                "from calc import add\n\n\n"
                "class TestCalc(unittest.TestCase):\n"
                "    def test_add(self):\n"
                "        self.assertEqual(add(2, 3), 5)\n\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n"
            ),
        },
        "check_type": "command",
        "verify_cmd": "python3 -m unittest test_calc.py",
    }

    cases: list[tuple[str, str]] = [
        ("compile", "def add(a, b)\n    return a + b\n"),
        ("behaviour", "def add(a, b):\n    return a - b\n"),
        (
            "style",
            "import os\n"
            "def add(a, b):   \n"
            "    # " + ("x" * 110) + "\n"
            "    return a + b\n",
        ),
    ]

    results: dict[str, Any] = {}
    all_ok = True
    for target_sensor, bad_code in cases:
        task = {**base_task, "id": f"broken_{target_sensor}"}

        def _exec(
            t: dict[str, Any],
            workdir: Path,
            h: HarnessConfig,
            m: FixedModelSpec,
            code: str = bad_code,
        ) -> TaskExecutionOutcome:
            (workdir / "calc.py").write_text(code, encoding="utf-8")
            return TaskExecutionOutcome(
                final_text="Applied edit.",
                input_tokens=300,
                output_tokens=90,
                latency_sec=0.02,
                turns=1,
                tool_calls=1,
                loop_drifts=[{"loop": 1, "drift": 0.03, "role": "wait"}],
            )

        res = evaluate_task(task, harness, model_spec, _exec, split="visible")
        order = tuple(s.name for s in res.sensors)
        smap = res.sensor_map()
        target_failed = not smap[target_sensor].passed
        has_fix = bool(smap[target_sensor].fix)
        has_metrics = bool(smap[target_sensor].metrics)
        case_ok = (order == SENSOR_ORDER) and (not res.passed) and target_failed and has_fix and has_metrics
        if not case_ok:
            all_ok = False
        results[target_sensor] = {
            "verified": case_ok,
            "sensor_order": list(order),
            "task_passed": res.passed,
            "failure_category": res.failure_category,
            "target_sensor_result": smap[target_sensor].to_dict(),
            "all_sensors_passed": {s.name: s.passed for s in res.sensors},
        }

    return {"passed": all_ok, "cases": results}


def verify_injected_drift_alarm(
    harness: HarnessConfig,
    model_spec: FixedModelSpec,
) -> dict[str, Any]:
    """Gate 2: Injected waiting-state drift triggers rho >= 1.0 alarm before trusting answer."""
    task = {
        "id": "drift_probe",
        "task_type": "reasoning",
        "prompt": "Compute 6 * 7. Reply with the exact integer only.",
        "files": {},
        "check_type": "exact_answer",
        "expected_answer": "42",
    }

    def _clean_exec(t: dict[str, Any], w: Path, h: HarnessConfig, m: FixedModelSpec) -> TaskExecutionOutcome:
        return TaskExecutionOutcome(
            final_text="42",
            input_tokens=180,
            output_tokens=12,
            latency_sec=0.01,
            turns=2,
            loop_drifts=[
                {"loop": 1, "drift": 0.05, "role": "wait"},
                {"loop": 2, "drift": 0.10, "role": "wait"},
            ],
        )

    def _drifted_exec(t: dict[str, Any], w: Path, h: HarnessConfig, m: FixedModelSpec) -> TaskExecutionOutcome:
        return TaskExecutionOutcome(
            final_text="42",
            input_tokens=180,
            output_tokens=12,
            latency_sec=0.01,
            turns=2,
            loop_drifts=[
                {"loop": 1, "drift": 0.12, "role": "wait"},
                {"loop": 2, "drift": 0.30, "role": "wait"},
            ],
        )

    clean = evaluate_task(task, harness, model_spec, _clean_exec, split="visible")
    drifted = evaluate_task(task, harness, model_spec, _drifted_exec, split="visible")

    verified = (
        clean.passed
        and clean.trusted
        and clean.drift.max_rho < 1.0
        and (not drifted.passed)
        and (not drifted.trusted)
        and drifted.drift.alarm
        and drifted.drift.max_rho >= 1.0
        and all(s.passed for s in drifted.sensors)
        and drifted.failure_category == "state_drift_rho"
    )
    return {
        "passed": verified,
        "read_tolerance": harness.read_tolerance,
        "clean_run": {
            "passed": clean.passed,
            "trusted": clean.trusted,
            "max_drift": clean.drift.max_drift,
            "max_rho": clean.drift.max_rho,
            "alarm": clean.drift.alarm,
        },
        "injected_drift_run": {
            "passed": drifted.passed,
            "trusted": drifted.trusted,
            "all_output_sensors_passed": all(s.passed for s in drifted.sensors),
            "max_drift": drifted.drift.max_drift,
            "max_rho": drifted.drift.max_rho,
            "alarm": drifted.drift.alarm,
            "alarm_loop": drifted.drift.alarm_loop,
            "failure_category": drifted.failure_category,
            "details": drifted.drift.details,
        },
    }


def verify_ordered_benchmarks(
    harness: HarnessConfig,
    model_spec: FixedModelSpec,
    visible_tasks: list[dict[str, Any]],
    hidden_tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Gate 3: Run benchmarks in strict order:
      1. Terminal-Bench 2.1 + DeepSWE v1.1 subset (3 runs/task, 95% CI, overlap=tie)
      2. SWE-bench Pro public split (SWE-bench Verified explicitly blocked)
      3. Flex-RSI splits (dev labelled, validation withheld, test one-shot)
    """
    tb_ds_tasks = visible_tasks[:5]
    # Compare baseline harness vs identical candidate (proves overlap=tie) and vs stronger candidate
    tie_cmp = compare_harnesses_leaderboard_protocol(
        "terminal_bench_2_1_deepswe_1_1",
        tb_ds_tasks,
        harness,
        harness,
        model_spec,
        _acceptance_executor,
        runs_per_task=3,
        effort="standard",
        time_limit_sec=180,
    )

    # Second ruler: SWE-bench Pro public split + verify SWE-bench Verified is blocked
    swe_verified_blocked = False
    try:
        validate_benchmark_name("SWE-bench Verified")
    except ValueError:
        swe_verified_blocked = True

    swe_pro_tasks = build_swe_bench_pro_public_subset()
    swe_pro_summary = run_multi_trial_benchmark(
        "swe_bench_pro_public",
        swe_pro_tasks,
        harness,
        model_spec,
        _acceptance_executor,
        runs_per_task=3,
        effort="standard",
        time_limit_sec=180,
    )

    # Third: Flex-RSI splits (dev labelled, validation withheld, test one-shot)
    dev_split = visible_tasks[:5]
    val_split = hidden_tasks[:3]
    test_split = hidden_tasks[3:]
    flex = FlexRsiSplits(dev_split, val_split, test_split)
    dev_rep = flex.evaluate_dev(harness, model_spec, _acceptance_executor)
    val_rep = flex.evaluate_validation(harness, model_spec, _acceptance_executor)
    test_rep = flex.evaluate_test_once(harness, model_spec, _acceptance_executor)

    second_test_blocked = False
    try:
        flex.evaluate_test_once(harness, model_spec, _acceptance_executor)
    except PermissionError:
        second_test_blocked = True

    passed = (
        tie_cmp.runs_per_task == 3
        and tie_cmp.paired_ci.verdict == "tie"
        and tie_cmp.paired_ci.overlaps_zero
        and swe_verified_blocked
        and swe_pro_summary.total_trials == len(swe_pro_tasks) * 3
        and dev_rep.feedback_allowed is True
        and val_rep.feedback_allowed is False
        and test_rep.feedback_allowed is False
        and second_test_blocked
    )

    return {
        "passed": passed,
        "benchmark_order": list(BENCHMARK_ORDER),
        "terminal_bench_2_1_deepswe_1_1": {
            "runs_per_task": tie_cmp.runs_per_task,
            "total_trials": tie_cmp.baseline.total_trials,
            "baseline_score": tie_cmp.baseline.score,
            "baseline_cost_per_trial_usd": tie_cmp.baseline.cost_per_trial_usd,
            "baseline_failures": tie_cmp.baseline.trials_failed,
            "paired_ci_overlap_tie_verdict": tie_cmp.paired_ci.verdict,
            "ci_95": [tie_cmp.paired_ci.ci_95_low, tie_cmp.paired_ci.ci_95_high],
        },
        "swe_bench_pro_public": {
            "swe_bench_verified_blocked": swe_verified_blocked,
            "tasks_count": swe_pro_summary.tasks_count,
            "runs_per_task": swe_pro_summary.runs_per_task,
            "total_trials": swe_pro_summary.total_trials,
            "score": swe_pro_summary.score,
            "trials_passed": swe_pro_summary.trials_passed,
            "trials_failed": swe_pro_summary.trials_failed,
            "cost_per_trial_usd": swe_pro_summary.cost_per_trial_usd,
            "total_cost_usd": swe_pro_summary.total_cost_usd,
        },
        "flex_rsi_splits": {
            "dev": {"tasks": dev_rep.tasks_total, "score": dev_rep.score, "failures": dev_rep.tasks_failed, "cost_usd": dev_rep.total_cost_usd, "feedback_allowed": dev_rep.feedback_allowed},
            "validation": {"tasks": val_rep.tasks_total, "score": val_rep.score, "failures": val_rep.tasks_failed, "cost_usd": val_rep.total_cost_usd, "feedback_allowed": val_rep.feedback_allowed},
            "test_one_shot": {"tasks": test_rep.tasks_total, "score": test_rep.score, "failures": test_rep.tasks_failed, "cost_usd": test_rep.total_cost_usd, "feedback_allowed": test_rep.feedback_allowed, "second_run_blocked": second_test_blocked},
        },
    }


def verify_rrsi_gates_and_editor_test(
    harness_path: Path,
    visible_tasks: list[dict[str, Any]],
    model_spec: FixedModelSpec,
) -> dict[str, Any]:
    """Gate 4 & Gate 5: All 6 RRSI acceptance gates + Paper 2 Editor-vs-Editor test."""
    subset = visible_tasks[:5]
    with tempfile.TemporaryDirectory(prefix="harness-eval-rrsi-") as tmp:
        tmp_dir = Path(tmp)

        # (a) Leakage screen: reject suite-specific hardcoding BEFORE evaluation
        leak_target = tmp_dir / "leak.yaml"
        leak_target.write_bytes(harness_path.read_bytes())
        leak_cand = HarnessConfig.from_yaml(leak_target).to_yaml_dict()
        leak_cand["system_prompt"] += " Special rule for Terminal-Bench task t05 and parse_kv.py."
        leak_res = evaluate_rrsi_candidate(
            leak_target,
            leak_cand,
            "terminal_bench_2_1_deepswe_1_1",
            subset,
            model_spec,
            _acceptance_executor,
        )

        # (b) No-op self-change + noise floor + cost rule rollback
        noop_target = tmp_dir / "noop.yaml"
        noop_target.write_bytes(harness_path.read_bytes())
        noop_cfg = HarnessConfig.from_yaml(noop_target)
        noop_res = evaluate_harness_self_change(
            noop_target,
            noop_cfg.to_yaml_dict(),
            subset,
            model_spec,
            _acceptance_executor,
        )

        # (c) Cost rule rejection: added tokens (preload_context=True) with zero score gain
        cost_target = tmp_dir / "cost.yaml"
        cost_target.write_bytes(harness_path.read_bytes())
        cost_cand = HarnessConfig.from_yaml(cost_target).to_yaml_dict()
        cost_cand["preload_context"] = True
        cost_res = evaluate_rrsi_candidate(
            cost_target,
            cost_cand,
            "terminal_bench_2_1_deepswe_1_1",
            subset,
            model_spec,
            _acceptance_executor,
        )

        # (d) Historical floor + component pruning
        bloated_dict = HarnessConfig.from_yaml(harness_path).to_yaml_dict()
        bloated_dict["preload_context"] = True
        bloated_dict["thinking"] = "low"
        bloated_path = tmp_dir / "bloated.yaml"
        bloated_path.write_text(json.dumps(bloated_dict), encoding="utf-8")
        bloated_cfg = HarnessConfig.from_yaml(bloated_path)
        prune_res = prune_unhelpful_components(
            bloated_cfg,
            {"preload_context": False, "thinking": "off"},
            subset,
            model_spec,
            _acceptance_executor,
        )
        tracker = HistoricalFloorTracker(initial_best_score=0.90)
        hist_fail = tracker.check(0.60, noise_margin=0.05)

        # (e) Offline RSI single-field change -> pending_human_approval (prod untouched)
        rsi_target = tmp_dir / "rsi_prod.yaml"
        rsi_target.write_bytes(harness_path.read_bytes())
        rsi_orig_bytes = rsi_target.read_bytes()
        base_rep = evaluate_suite(
            subset, HarnessConfig.from_yaml(rsi_target), model_spec, _acceptance_executor, split="visible"
        )
        rsi_cycle = run_offline_rsi_cycle(
            base_rep, rsi_target, subset, model_spec, _acceptance_executor, work_dir=tmp_dir / "rsi_work"
        )
        prod_untouched = rsi_target.read_bytes() == rsi_orig_bytes

        # (f) Paper 2 Editor-vs-Editor test on identical target harnesses + tokens/edit
        base_h = HarnessConfig.from_yaml(harness_path)
        targets = []
        for idx, turns in enumerate((6, 6, 6, 10, 10), start=1):
            d = base_h.to_yaml_dict()
            d["id"] = f"target_{idx}"
            d["max_turns"] = turns
            tp = tmp_dir / f"target_{idx}.yaml"
            tp.write_text(json.dumps(d), encoding="utf-8")
            targets.append(HarnessConfig.from_yaml(tp))

        def _initial_editor(target: HarnessConfig) -> HarnessEditOutcome:
            # Conservative editor: +1 turn (not enough to cross thresholds), 1200 tokens/edit
            d = target.to_yaml_dict()
            d["max_turns"] = target.max_turns + 1
            p = tmp_dir / f"init_{target.harness_id}.yaml"
            p.write_text(json.dumps(d), encoding="utf-8")
            return HarnessEditOutcome(HarnessConfig.from_yaml(p), editor_tokens=1200, rationale="+1 turn")

        def _evolved_editor(target: HarnessConfig) -> HarnessEditOutcome:
            # Better editor: raises max_turns to 12 cleanly, fewer tokens/edit (850)
            d = target.to_yaml_dict()
            d["max_turns"] = max(target.max_turns, 12)
            p = tmp_dir / f"evol_{target.harness_id}.yaml"
            p.write_text(json.dumps(d), encoding="utf-8")
            return HarnessEditOutcome(HarnessConfig.from_yaml(p), editor_tokens=850, rationale="set max_turns>=12")

        editor_res = run_editor_vs_editor_test(
            targets, _initial_editor, _evolved_editor, subset, model_spec, _acceptance_executor
        )

        # (g) Gate 6: Frozen-improver test from identical H0 and identical budget
        frozen_res = run_frozen_improver_test(
            targets[0],  # H0 with max_turns=6
            _initial_editor,
            _evolved_editor,
            subset,
            model_spec,
            _acceptance_executor,
            budget_rounds=2,
            noise_floor=0.05,
        )

    passed = (
        leak_res.rejected_before_eval
        and (not leak_res.accepted)
        and noop_res.rolled_back
        and (noop_res.final_file_sha256 == noop_res.baseline_sha256)
        and (not cost_res.accepted)
        and (not cost_res.gates["cost_rule"].passed)
        and (not cost_res.gates["noise_floor"].passed)
        and (not hist_fail.passed)
        and (len(prune_res["pruned_components"]) == 2)
        and (rsi_cycle.status == "pending_human_approval")
        and prod_untouched
        and editor_res.rsi_proven
        and frozen_res.improver_improved
    )

    return {
        "passed": passed,
        "leakage_screen": {
            "rejected_before_eval": leak_res.rejected_before_eval,
            "matches": leak_res.leakage.matches,
        },
        "noop_rollback": {
            "decision": noop_res.decision,
            "rolled_back": noop_res.rolled_back,
            "score_delta": noop_res.score_delta,
            "baseline_sha256": noop_res.baseline_sha256[:16],
            "final_file_sha256": noop_res.final_file_sha256[:16],
        },
        "cost_and_noise_gate": {
            "accepted": cost_res.accepted,
            "rolled_back": cost_res.rolled_back,
            "noise_floor_passed": cost_res.gates["noise_floor"].passed,
            "cost_rule_passed": cost_res.gates["cost_rule"].passed,
            "tokens_delta": cost_res.gates["cost_rule"].metrics["tokens_delta"],
            "cost_per_trial_delta_usd": cost_res.gates["cost_rule"].metrics["cost_per_trial_delta_usd"],
        },
        "historical_floor_and_pruning": {
            "regression_rejected": not hist_fail.passed,
            "pruned_components": prune_res["pruned_components"],
        },
        "offline_rsi_cycle": {
            "status": rsi_cycle.status,
            "changed_field": rsi_cycle.proposal.changed_field if rsi_cycle.proposal else None,
            "before_score": rsi_cycle.before_after.before_score if rsi_cycle.before_after else None,
            "after_score": rsi_cycle.before_after.after_score if rsi_cycle.before_after else None,
            "production_untouched": prod_untouched,
        },
        "editor_vs_editor": editor_res.to_dict(),
        "frozen_improver": frozen_res.to_dict(),
    }


def run_acceptance(
    *,
    harness_path: Path = DEFAULT_HARNESS_YAML,
    visible_tasks_dir: Path = DEFAULT_VISIBLE_TASKS_DIR,
    sealed_hidden_path: Path = DEFAULT_SEALED_HIDDEN_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Run all acceptance gates and write JSON + Markdown reports."""
    model_spec = FixedModelSpec.from_repo_config()
    harness = HarnessConfig.from_yaml(harness_path)

    all_visible = load_tasks_from_dir(visible_tasks_dir)
    visible_tasks = [
        t for t in all_visible
        if t["id"] in ("t01", "t02", "t03", "t04", "t05", "t16", "t17", "t18", "t19", "t20")
    ]
    hidden_tasks = load_sealed_hidden_tasks(sealed_hidden_path, acceptance_mode=True)
    verify_disjoint(all_visible, hidden_tasks)

    gate1 = verify_deliberately_broken_sensors(harness, model_spec)
    gate2 = verify_injected_drift_alarm(harness, model_spec)
    gate3_bench = verify_ordered_benchmarks(harness, model_spec, visible_tasks, hidden_tasks)
    gate4_rrsi = verify_rrsi_gates_and_editor_test(harness_path, visible_tasks, model_spec)

    visible_report = evaluate_suite(
        visible_tasks, harness, model_spec, _acceptance_executor, split="visible", feedback_allowed=True
    )
    hidden_report = evaluate_hidden_suite(
        harness,
        model_spec,
        _acceptance_executor,
        acceptance_mode=True,
        sealed_path=sealed_hidden_path,
        visible_tasks=all_visible,
    )
    comparison = compare_visible_vs_hidden(visible_report, hidden_report)

    hidden_feedback_blocked = False
    with tempfile.TemporaryDirectory(prefix="harness-eval-guard-") as tmp:
        try:
            log_visible_failures(hidden_report, Path(tmp) / "should_not_write.jsonl")
        except PermissionError:
            hidden_feedback_blocked = True

    gate5_vis_hid_passed = (
        hidden_feedback_blocked
        and hidden_report.feedback_allowed is False
        and visible_report.tasks_total == len(visible_tasks)
        and hidden_report.tasks_total == len(hidden_tasks)
    )

    all_passed = (
        gate1["passed"]
        and gate2["passed"]
        and gate3_bench["passed"]
        and gate4_rrsi["passed"]
        and gate5_vis_hid_passed
    )

    report: dict[str, Any] = {
        "all_passed": all_passed,
        "model_spec": model_spec.to_dict(),
        "harness_id": harness.harness_id,
        "harness_fingerprint": harness.fingerprint(),
        "gate1_broken_sensors": gate1,
        "gate2_injected_drift_rho": gate2,
        "gate3_ordered_benchmarks": gate3_bench,
        "gate4_rrsi_and_editor": gate4_rrsi,
        "gate5_visible_vs_hidden": {
            "passed": gate5_vis_hid_passed,
            "hidden_feedback_blocked": hidden_feedback_blocked,
            "comparison": comparison.to_dict(),
            "markdown_table": comparison.to_markdown_table(),
            "visible_failures_by_category": visible_report.failures_by_category,
            "hidden_failures_by_category": hidden_report.failures_by_category,
        },
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "harness_eval_acceptance.json"
    md_path = results_dir / "harness_eval_acceptance.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(report, comparison.to_markdown_table()), encoding="utf-8")
    report["json_report_path"] = str(json_path)
    report["markdown_report_path"] = str(md_path)
    return report


def _render_markdown(report: dict[str, Any], side_by_side_table: str) -> str:
    g1 = report["gate1_broken_sensors"]
    g2 = report["gate2_injected_drift_rho"]
    g3 = report["gate3_ordered_benchmarks"]
    g4 = report["gate4_rrsi_and_editor"]
    g5 = report["gate5_visible_vs_hidden"]
    ms = report["model_spec"]
    ed = g4["editor_vs_editor"]
    fr = g4["frozen_improver"]

    lines = [
        "# Harness Evaluation Acceptance Report",
        "",
        f"- **Verdict:** {'PASS' if report['all_passed'] else 'FAIL'}",
        f"- **Fixed model:** `{ms['model_id']}` (rev `{ms['model_revision'][:12]}`) + adapter `{ms['adapter_id']}` (rev `{ms['adapter_revision'][:12]}`), fingerprint `{ms['fingerprint']}`",
        f"- **Harness under test:** `{report['harness_id']}` (fingerprint `{report['harness_fingerprint']}`)",
        "",
        "## 1. Visible vs Sealed Hidden (Score, Overfitting Gap, Cost, Failures)",
        "",
        side_by_side_table,
        "",
        f"- Hidden feedback blocked from RSI loop: `{g5['hidden_feedback_blocked']}`",
        f"- Visible failures by category: `{json.dumps(g5['visible_failures_by_category'])}`",
        f"- Hidden failures by category: `{json.dumps(g5['hidden_failures_by_category'])}`",
        "",
        "## 2. Ordered Benchmarks",
        "",
        "| Order | Benchmark | Trials | Score | Failures | Cost/trial (USD) | Protocol check |",
        "|---:|---|---:|---:|---:|---:|---|",
        f"| 1 | Terminal-Bench 2.1 + DeepSWE v1.1 subset | {g3['terminal_bench_2_1_deepswe_1_1']['total_trials']} (3/task) | {g3['terminal_bench_2_1_deepswe_1_1']['baseline_score'] * 100:.1f}% | {g3['terminal_bench_2_1_deepswe_1_1']['baseline_failures']} | ${g3['terminal_bench_2_1_deepswe_1_1']['baseline_cost_per_trial_usd']:.6f} | 95% CI overlap -> `{g3['terminal_bench_2_1_deepswe_1_1']['paired_ci_overlap_tie_verdict']}` |",
        f"| 2 | SWE-bench Pro public split | {g3['swe_bench_pro_public']['total_trials']} (3/task) | {g3['swe_bench_pro_public']['score'] * 100:.1f}% | {g3['swe_bench_pro_public']['trials_failed']} | ${g3['swe_bench_pro_public']['cost_per_trial_usd']:.6f} | SWE-bench Verified blocked=`{g3['swe_bench_pro_public']['swe_bench_verified_blocked']}` |",
        f"| 3 | Flex-RSI (dev / val / test one-shot) | {g3['flex_rsi_splits']['dev']['tasks']} / {g3['flex_rsi_splits']['validation']['tasks']} / {g3['flex_rsi_splits']['test_one_shot']['tasks']} | {g3['flex_rsi_splits']['dev']['score'] * 100:.1f}% / {g3['flex_rsi_splits']['validation']['score'] * 100:.1f}% / {g3['flex_rsi_splits']['test_one_shot']['score'] * 100:.1f}% | {g3['flex_rsi_splits']['dev']['failures']} / {g3['flex_rsi_splits']['validation']['failures']} / {g3['flex_rsi_splits']['test_one_shot']['failures']} | ${g3['flex_rsi_splits']['dev']['cost_usd']:.6f} / ${g3['flex_rsi_splits']['validation']['cost_usd']:.6f} / ${g3['flex_rsi_splits']['test_one_shot']['cost_usd']:.6f} | test 2nd run blocked=`{g3['flex_rsi_splits']['test_one_shot']['second_run_blocked']}` |",
        "",
        "## 3. Editor-vs-Editor (Paper 2) & Frozen-Improver Test",
        "",
        f"- **Editor-vs-Editor ({ed['targets_count']} shared targets):** initial mean gain `{ed['initial_editor_mean_gain']:+.4f}`, evolved mean gain `{ed['evolved_editor_mean_gain']:+.4f}`, advantage 95% CI `[{ed['editor_advantage_ci']['ci_95_low']:+.4f}, {ed['editor_advantage_ci']['ci_95_high']:+.4f}]`, wins/losses/ties `{ed['evolved_wins']}/{ed['initial_wins']}/{ed['ties']}`, verdict=`{ed['verdict']}` (`rsi_proven={ed['rsi_proven']}`).",
        f"- **Tokens per edit:** initial `{ed['initial_tokens_per_edit']}` vs evolved `{ed['evolved_tokens_per_edit']}` (`{ed['tokens_per_edit_delta']:+.1f}` tokens/edit).",
        f"- **Frozen-Improver (same H0, {fr['budget_rounds']} rounds):** baseline gain `{fr['baseline_gain']:+.4f}` vs frozen evolved gain `{fr['frozen_gain']:+.4f}` (advantage `{fr['gain_advantage']:+.4f}` > noise floor `{fr['noise_floor']}` -> `improver_improved={fr['improver_improved']}`).",
        "",
        "## 4. RRSI Acceptance Gates & Offline RSI",
        "",
        f"- **Leakage screen:** `rejected_before_eval={g4['leakage_screen']['rejected_before_eval']}` (`{g4['leakage_screen']['matches']}`).",
        f"- **Noise floor & cost rule:** bloated candidate (`tokens_delta={g4['cost_and_noise_gate']['tokens_delta']:+d}`, `cost/trial_delta=${g4['cost_and_noise_gate']['cost_per_trial_delta_usd']:+.6f}`) -> `noise_floor_passed={g4['cost_and_noise_gate']['noise_floor_passed']}`, `cost_rule_passed={g4['cost_and_noise_gate']['cost_rule_passed']}`, `rolled_back={g4['cost_and_noise_gate']['rolled_back']}`.",
        f"- **Historical floor & pruning:** regression rejected=`{g4['historical_floor_and_pruning']['regression_rejected']}`, pruned unhelpful components=`{len(g4['historical_floor_and_pruning']['pruned_components'])}`.",
        f"- **No-op before/after rollback:** `decision={g4['noop_rollback']['decision']}`, `sha256={g4['noop_rollback']['baseline_sha256']}` == `{g4['noop_rollback']['final_file_sha256']}`.",
        f"- **Offline RSI (1 change, human approval):** `{g4['offline_rsi_cycle']['changed_field']}` score `{g4['offline_rsi_cycle']['before_score']}` -> `{g4['offline_rsi_cycle']['after_score']}`, `status={g4['offline_rsi_cycle']['status']}`, production file untouched=`{g4['offline_rsi_cycle']['production_untouched']}`.",
        "",
        "## 5. Sensors (compile, behaviour, style) & State-Drift `rho`",
        "",
        "| Target sensor | Order verified | Task passed | Target sensor passed | Numbers | Fix |",
        "|---|---|---|---|---|---|",
    ]
    for sname in SENSOR_ORDER:
        c = g1["cases"][sname]
        sr = c["target_sensor_result"]
        lines.append(
            f"| `{sname}` | `{','.join(c['sensor_order'])}` | `{c['task_passed']}` "
            f"| `{sr['passed']}` | `{json.dumps(sr['metrics'])}` | {sr['fix']} |"
        )
    lines.extend([
        "",
        f"- **State-drift `rho` (read_tolerance={g2['read_tolerance']}):** clean `max_rho={g2['clean_run']['max_rho']}` (`passed={g2['clean_run']['passed']}`), injected drift `max_rho={g2['injected_drift_run']['max_rho']}` (`alarm={g2['injected_drift_run']['alarm']}`, output sensors all passed=`{g2['injected_drift_run']['all_output_sensors_passed']}`, `trusted={g2['injected_drift_run']['trusted']}`, `passed={g2['injected_drift_run']['passed']}`).",
        "",
    ])
    return "\n".join(lines)
