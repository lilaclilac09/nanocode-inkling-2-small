"""Unit and integration tests for the 3-layer harness evaluation system."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness_eval.acceptance import (  # noqa: E402
    DEFAULT_HARNESS_YAML,
    run_acceptance,
    verify_deliberately_broken_sensors,
    verify_injected_drift_alarm,
)
from harness_eval.before_after import evaluate_harness_self_change  # noqa: E402
from harness_eval.hidden import (  # noqa: E402
    DEFAULT_SEALED_HIDDEN_PATH,
    compare_visible_vs_hidden,
    evaluate_hidden_suite,
    load_sealed_hidden_tasks,
    verify_disjoint,
)
from harness_eval.rsi_offline import (  # noqa: E402
    approve_and_promote,
    log_visible_failures,
    run_offline_rsi_cycle,
)
from harness_eval.runner import (  # noqa: E402
    DEFAULT_VISIBLE_TASKS_DIR,
    FixedModelSpec,
    HarnessConfig,
    TaskExecutionOutcome,
    assert_same_fixed_model,
    evaluate_suite,
    load_tasks_from_dir,
)
from harness_eval.sensors import (  # noqa: E402
    SENSOR_ORDER,
    StateDriftSensor,
    compute_rho,
    run_sensors,
)


class TestLayer1SensorsAndDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.model = FixedModelSpec.from_repo_config()
        self.harness = HarnessConfig.from_yaml(DEFAULT_HARNESS_YAML)

    def test_sensors_always_run_in_fixed_order_and_fail_visibly(self) -> None:
        res = verify_deliberately_broken_sensors(self.harness, self.model)
        self.assertTrue(res["passed"])
        for name in SENSOR_ORDER:
            case = res["cases"][name]
            self.assertEqual(tuple(case["sensor_order"]), SENSOR_ORDER)
            self.assertFalse(case["task_passed"])
            self.assertFalse(case["target_sensor_result"]["passed"])
            self.assertTrue(case["target_sensor_result"]["metrics"])
            self.assertTrue(case["target_sensor_result"]["fix"])

    def test_compile_failure_still_runs_behaviour_and_style(self) -> None:
        task = {
            "id": "syntax_err",
            "task_type": "fix_test",
            "prompt": "Fix broken.py",
            "files": {"broken.py": "def f(:\n    pass\n"},
            "check_type": "command",
            "verify_cmd": "python3 -c 'import broken'",
        }
        with tempfile.TemporaryDirectory() as tmp:
            wd = Path(tmp)
            (wd / "broken.py").write_text("def f(:   \n    pass\n", encoding="utf-8")
            sensors = run_sensors(wd, task)
            self.assertEqual(tuple(s.name for s in sensors), ("compile", "behaviour", "style"))
            self.assertFalse(sensors[0].passed)
            self.assertFalse(sensors[1].passed)
            self.assertFalse(sensors[2].passed)  # trailing whitespace caught even on syntax error

    def test_rho_formula_and_injected_drift_alarm(self) -> None:
        self.assertAlmostEqual(compute_rho(0.10, 0.25), 0.4)
        self.assertAlmostEqual(compute_rho(0.25, 0.25), 1.0)
        with self.assertRaises(ValueError):
            compute_rho(0.1, 0.0)
        with self.assertRaises(ValueError):
            compute_rho(-0.1, 0.25)

        sensor = StateDriftSensor(read_tolerance=0.25, anchor_state={"a": 1, "b": 2, "c": 3, "d": 4})
        s1 = sensor.record_loop(1, current_state={"a": 1, "b": 2, "c": 3, "d": 4}, role="wait")
        self.assertFalse(s1.alarm)
        self.assertEqual(s1.rho, 0.0)
        # 1 of 4 waiting slots drifted -> drift = 0.25 -> rho = 1.0 >= 1.0 -> alarm!
        s2 = sensor.record_loop(2, current_state={"a": 99, "b": 2, "c": 3, "d": 4}, role="wait")
        self.assertTrue(s2.alarm)
        self.assertEqual(s2.rho, 1.0)
        final = sensor.finalize()
        self.assertFalse(final.passed)
        self.assertTrue(final.alarm)
        self.assertEqual(final.alarm_loop, 2)

        drift_gate = verify_injected_drift_alarm(self.harness, self.model)
        self.assertTrue(drift_gate["passed"])
        self.assertTrue(drift_gate["injected_drift_run"]["all_output_sensors_passed"])
        self.assertFalse(drift_gate["injected_drift_run"]["trusted"])
        self.assertFalse(drift_gate["injected_drift_run"]["passed"])


class TestLayer2HiddenAndFixedModel(unittest.TestCase):
    def setUp(self) -> None:
        self.model = FixedModelSpec.from_repo_config()
        self.harness = HarnessConfig.from_yaml(DEFAULT_HARNESS_YAML)

    def test_hidden_tasks_sealed_in_dev_and_disjoint_from_visible(self) -> None:
        with self.assertRaises(PermissionError):
            load_sealed_hidden_tasks(DEFAULT_SEALED_HIDDEN_PATH, acceptance_mode=False)

        hidden = load_sealed_hidden_tasks(DEFAULT_SEALED_HIDDEN_PATH, acceptance_mode=True)
        visible = load_tasks_from_dir(DEFAULT_VISIBLE_TASKS_DIR)
        self.assertGreaterEqual(len(hidden), 6)
        verify_disjoint(visible, hidden)

    def test_hidden_report_cannot_feed_back_into_rsi_loop(self) -> None:
        def _exec(task, wd, h, m):
            return TaskExecutionOutcome(final_text="wrong", input_tokens=100, output_tokens=20)

        hidden_report = evaluate_hidden_suite(
            self.harness, self.model, _exec, acceptance_mode=True
        )
        self.assertFalse(hidden_report.feedback_allowed)
        self.assertEqual(hidden_report.split, "hidden")

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PermissionError):
                log_visible_failures(hidden_report, Path(tmp) / "fail.jsonl")

    def test_fixed_model_guard_rejects_model_change(self) -> None:
        tasks = load_tasks_from_dir(DEFAULT_VISIBLE_TASKS_DIR)[:2]

        def _exec(task, wd, h, m):
            return TaskExecutionOutcome(final_text="", input_tokens=100, output_tokens=20)

        r1 = evaluate_suite(tasks, self.harness, self.model, _exec, split="visible")
        other_model = FixedModelSpec(
            model_id="Other-Model",
            model_revision="deadbeef",
            adapter_id=self.model.adapter_id,
            adapter_revision=self.model.adapter_revision,
        )
        r2 = evaluate_suite(tasks, self.harness, other_model, _exec, split="visible")
        with self.assertRaises(ValueError):
            assert_same_fixed_model(r1, r2)

    def test_visible_vs_hidden_gap_and_table(self) -> None:
        vis_tasks = load_tasks_from_dir(DEFAULT_VISIBLE_TASKS_DIR)[15:19]  # t16..t19 exact_answer

        def _exec(task, wd, h, m):
            # Pass all visible, fail half of hidden
            if task["id"].startswith("t"):
                return TaskExecutionOutcome(final_text=str(task["expected_answer"]), input_tokens=200, output_tokens=20)
            if task["id"] == "sh05":
                return TaskExecutionOutcome(final_text=str(task["expected_answer"]), input_tokens=200, output_tokens=20)
            return TaskExecutionOutcome(final_text="wrong", input_tokens=200, output_tokens=20)

        vis_rep = evaluate_suite(vis_tasks, self.harness, self.model, _exec, split="visible")
        hid_rep = evaluate_hidden_suite(self.harness, self.model, _exec, acceptance_mode=True)
        cmp = compare_visible_vs_hidden(vis_rep, hid_rep)
        self.assertGreater(cmp.overfitting_gap, 0.0)
        table = cmp.to_markdown_table()
        self.assertIn("Visible (Dev)", table)
        self.assertIn("Hidden (Sealed Acceptance)", table)
        self.assertIn("overfitting gap", table)


class TestLayer3BeforeAfterAndOfflineRsi(unittest.TestCase):
    def setUp(self) -> None:
        self.model = FixedModelSpec.from_repo_config()

    def test_noop_self_change_rolls_back(self) -> None:
        tasks = load_tasks_from_dir(DEFAULT_VISIBLE_TASKS_DIR)[15:18]

        def _exec(task, wd, h, m):
            return TaskExecutionOutcome(final_text=str(task["expected_answer"]), input_tokens=200, output_tokens=20)

        with tempfile.TemporaryDirectory() as tmp:
            hpath = Path(tmp) / "h.yaml"
            hpath.write_bytes(DEFAULT_HARNESS_YAML.read_bytes())
            cfg = HarnessConfig.from_yaml(hpath)

            res = evaluate_harness_self_change(hpath, cfg.to_yaml_dict(), tasks, self.model, _exec)
            self.assertTrue(res.rolled_back)
            self.assertEqual(res.decision, "rolled_back")
            self.assertEqual(res.final_file_sha256, res.baseline_sha256)
            self.assertEqual(res.score_delta, 0.0)

    def test_regressing_change_rolls_back(self) -> None:
        tasks = load_tasks_from_dir(DEFAULT_VISIBLE_TASKS_DIR)[15:18]

        def _exec(task, wd, h, m):
            # Regresses if max_turns is lowered
            ans = str(task["expected_answer"]) if h.max_turns >= 10 else "bad"
            return TaskExecutionOutcome(final_text=ans, input_tokens=200, output_tokens=20)

        with tempfile.TemporaryDirectory() as tmp:
            hpath = Path(tmp) / "h.yaml"
            hpath.write_bytes(DEFAULT_HARNESS_YAML.read_bytes())
            cand = HarnessConfig.from_yaml(hpath).to_yaml_dict()
            cand["max_turns"] = 4

            res = evaluate_harness_self_change(hpath, cand, tasks, self.model, _exec)
            self.assertTrue(res.rolled_back)
            self.assertEqual(res.final_file_sha256, res.baseline_sha256)
            self.assertEqual(len(res.regressed_task_ids), 3)

    def test_offline_rsi_cycle_and_human_approval_promotion(self) -> None:
        tasks = load_tasks_from_dir(DEFAULT_VISIBLE_TASKS_DIR)[15:18]

        def _exec(task, wd, h, m):
            # Fails t17 until max_turns >= 12
            if task["id"] == "t17" and h.max_turns < 12:
                return TaskExecutionOutcome(final_text="0", input_tokens=200, output_tokens=20)
            return TaskExecutionOutcome(final_text=str(task["expected_answer"]), input_tokens=200, output_tokens=20)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            hpath = tmp_dir / "prod_harness.yaml"
            hpath.write_bytes(DEFAULT_HARNESS_YAML.read_bytes())
            orig_bytes = hpath.read_bytes()

            vis_rep = evaluate_suite(tasks, HarnessConfig.from_yaml(hpath), self.model, _exec, split="visible")
            self.assertEqual(vis_rep.tasks_failed, 1)

            cycle = run_offline_rsi_cycle(
                vis_rep, hpath, tasks, self.model, _exec, work_dir=tmp_dir / "rsi"
            )
            self.assertEqual(cycle.status, "pending_human_approval")
            self.assertEqual(cycle.proposal.changed_field, "max_turns")
            self.assertEqual(cycle.proposal.new_value, 12)
            self.assertGreater(cycle.before_after.score_delta, 0.0)
            # Production harness MUST remain untouched before human approval
            self.assertEqual(hpath.read_bytes(), orig_bytes)

            # Now approve explicitly as a human
            ticket = approve_and_promote(
                Path(cycle.approval_record_path), approver="aileen", approved=True
            )
            self.assertEqual(ticket["status"], "promoted_with_human_approval")
            self.assertEqual(HarnessConfig.from_yaml(hpath).max_turns, 12)

    def test_full_acceptance_suite_passes_and_writes_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_acceptance(results_dir=Path(tmp))
            self.assertTrue(report["all_passed"])
            self.assertTrue(Path(report["json_report_path"]).exists())
            self.assertTrue(Path(report["markdown_report_path"]).exists())
            md = Path(report["markdown_report_path"]).read_text(encoding="utf-8")
            self.assertIn("Visible (Dev)", md)
            self.assertIn("Hidden (Sealed Acceptance)", md)
            self.assertIn("Editor-vs-Editor", md)
            self.assertIn("SWE-bench Pro public split", md)


class TestBenchmarksAndRrsiGates(unittest.TestCase):
    def setUp(self) -> None:
        self.model = FixedModelSpec.from_repo_config()
        self.harness = HarnessConfig.from_yaml(DEFAULT_HARNESS_YAML)

    def test_swe_bench_verified_is_blocked(self) -> None:
        from harness_eval.benchmarks import BENCHMARK_ORDER, validate_benchmark_name

        self.assertEqual(
            BENCHMARK_ORDER,
            ("terminal_bench_2_1_deepswe_1_1", "swe_bench_pro_public", "flex_rsi"),
        )
        for bad in ("SWE-bench Verified", "swe-bench-verified", "swebench_verified"):
            with self.assertRaises(ValueError):
                validate_benchmark_name(bad)
        self.assertEqual(validate_benchmark_name("swe_bench_pro_public"), "swe_bench_pro_public")

    def test_paired_95_ci_overlap_is_tie(self) -> None:
        from harness_eval.benchmarks import compute_paired_95_ci

        # Mixed positive/negative per-task diffs -> 95% CI overlaps 0 -> tie
        ci_tie = compute_paired_95_ci([0.5, 0.5, 0.5, 0.5], [0.6, 0.4, 0.6, 0.4], runs_per_task=3)
        self.assertTrue(ci_tie.overlaps_zero)
        self.assertEqual(ci_tie.verdict, "tie")

        # Consistent positive diffs across tasks -> candidate_wins
        ci_win = compute_paired_95_ci([0.2, 0.3, 0.2, 0.3, 0.2], [0.8, 0.9, 0.8, 0.9, 0.8], runs_per_task=3)
        self.assertFalse(ci_win.overlaps_zero)
        self.assertGreater(ci_win.ci_95_low, 0.0)
        self.assertEqual(ci_win.verdict, "candidate_wins")

    def test_flex_rsi_splits_enforce_disjoint_and_one_shot_test(self) -> None:
        from harness_eval.benchmarks import FlexRsiSplits

        vis = load_tasks_from_dir(DEFAULT_VISIBLE_TASKS_DIR)
        splits = FlexRsiSplits(vis[0:2], vis[2:4], vis[4:6])

        def _exec(task, wd, h, m):
            return TaskExecutionOutcome(final_text="0", input_tokens=100, output_tokens=10)

        dev_r = splits.evaluate_dev(self.harness, self.model, _exec)
        val_r = splits.evaluate_validation(self.harness, self.model, _exec)
        test_r = splits.evaluate_test_once(self.harness, self.model, _exec)
        self.assertTrue(dev_r.feedback_allowed)
        self.assertFalse(val_r.feedback_allowed)
        self.assertFalse(test_r.feedback_allowed)
        self.assertTrue(splits.test_consumed)
        with self.assertRaises(PermissionError):
            splits.evaluate_test_once(self.harness, self.model, _exec)

    def test_leakage_screen_rejects_before_evaluation(self) -> None:
        from harness_eval.rrsi_gates import evaluate_rrsi_candidate

        tasks = load_tasks_from_dir(DEFAULT_VISIBLE_TASKS_DIR)[:2]
        called = {"count": 0}

        def _exec(task, wd, h, m):
            called["count"] += 1
            return TaskExecutionOutcome(final_text="", input_tokens=100, output_tokens=10)

        with tempfile.TemporaryDirectory() as tmp:
            hpath = Path(tmp) / "h.yaml"
            hpath.write_bytes(DEFAULT_HARNESS_YAML.read_bytes())
            cand = HarnessConfig.from_yaml(hpath).to_yaml_dict()
            cand["system_prompt"] += " Hardcoded hint for t01 math_utils.py"

            res = evaluate_rrsi_candidate(
                hpath, cand, "terminal_bench_2_1_deepswe_1_1", tasks, self.model, _exec
            )
            self.assertTrue(res.rejected_before_eval)
            self.assertFalse(res.accepted)
            self.assertEqual(called["count"], 0)

    def test_editor_vs_editor_detects_no_rsi_when_editors_tie(self) -> None:
        from harness_eval.rrsi_gates import HarnessEditOutcome, run_editor_vs_editor_test

        tasks = load_tasks_from_dir(DEFAULT_VISIBLE_TASKS_DIR)[15:18]

        def _exec(task, wd, h, m):
            ans = str(task["expected_answer"]) if h.max_turns >= 10 else "0"
            return TaskExecutionOutcome(final_text=ans, input_tokens=100, output_tokens=10)

        def _same_editor(target: HarnessConfig) -> HarnessEditOutcome:
            return HarnessEditOutcome(target, editor_tokens=500)

        res = run_editor_vs_editor_test(
            [self.harness, self.harness],
            _same_editor,
            _same_editor,
            tasks,
            self.model,
            _exec,
        )
        self.assertFalse(res.rsi_proven)
        self.assertEqual(res.verdict, "no_editor_advantage_tie")
        self.assertEqual(res.initial_tokens_per_edit, 500.0)
        self.assertEqual(res.evolved_tokens_per_edit, 500.0)


if __name__ == "__main__":
    unittest.main()
