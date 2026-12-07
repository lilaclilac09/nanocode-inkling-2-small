#!/usr/bin/env python3
"""Unit tests for the Harness Leaderboard v0.1.16 Router (standard + money-save modes)."""

import json
import os
import tempfile
import unittest

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from router import MONEY_SAVE_FORBIDDEN, route


class TestHarnessLeaderboardRouter(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.log_path = os.path.join(self.tmpdir.name, "decisions.jsonl")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_inkling_any_task_routes_to_pi(self):
        for task_type in ("general", "terminal-bench", "deepswe", "shell"):
            res = route(model="Inkling-2-Mini", task_type=task_type, budget="unlimited", log_path=self.log_path)
            self.assertEqual(res["harness"], "Pi")

    def test_inkling_with_pi_adapter_routes_to_pi_adapter(self):
        res = route(
            model="Inkling-2-Mini",
            task_type="deepswe",
            budget="balanced",
            pi_adapter_available=True,
            log_path=self.log_path,
        )
        self.assertEqual(res["harness"], "Pi + adapter")

    def test_terminal_bench_routes_to_copilot_cli(self):
        res = route(model="DeepSeek V4 Pro", task_type="Terminal-Bench", budget="balanced", log_path=self.log_path)
        self.assertEqual(res["harness"], "Copilot CLI")

    def test_deepswe_routes_to_deepseek_harness_with_opencode_fallback(self):
        res = route(model="DeepSeek V4 Pro", task_type="DeepSWE", budget="balanced", log_path=self.log_path)
        self.assertEqual(res["harness"], "DeepSeek Harness")
        self.assertIn("OpenCode", res["fallback"])

    def test_budget_low_routes_to_openhands_sdk(self):
        res = route(model="GLM 5.2", task_type="general", budget="low", log_path=self.log_path)
        self.assertEqual(res["harness"], "OpenHands SDK")
        self.assertEqual(res["cost_per_solve"], 0.67)

    def test_budget_unlimited_routes_to_copilot_cli(self):
        res = route(model="GLM 5.2", task_type="general", budget="unlimited", log_path=self.log_path)
        self.assertEqual(res["harness"], "Copilot CLI")
        self.assertEqual(res["cost_per_solve"], 0.82)

    def test_money_save_general_picks_openhands_first_and_never_forbidden(self):
        for model in ("GLM 5.2", "DeepSeek V4 Pro", "Qwen3.7-Max", "Flint", "Ripple"):
            for task_type in ("general", "terminal-bench", "deepswe", "shell"):
                for budget in ("low", "balanced", "unlimited"):
                    res = route(
                        model=model,
                        task_type=task_type,
                        budget=budget,
                        mode="money-save",
                        log_path=self.log_path,
                    )
                    self.assertNotIn(res["harness"], MONEY_SAVE_FORBIDDEN)
        gen = route(model="GLM 5.2", task_type="general", budget="unlimited", mode="money-save", log_path=self.log_path)
        self.assertEqual(gen["harness"], "OpenHands SDK")

    def test_money_save_switches_to_openclaw_after_two_openhands_failures(self):
        res = route(
            model="GLM 5.2",
            task_type="general",
            budget="low",
            mode="money-save",
            prior_failures={"OpenHands SDK": 2},
            log_path=self.log_path,
        )
        self.assertEqual(res["harness"], "OpenClaw")
        self.assertEqual(res["cost_per_solve"], 0.78)

    def test_money_save_real_repo_slightly_more_picks_opencode(self):
        res = route(
            model="DeepSeek V4 Pro",
            task_type="real repo",
            budget="balanced",
            mode="money-save",
            allow_slightly_more=True,
            log_path=self.log_path,
        )
        self.assertEqual(res["harness"], "OpenCode")
        self.assertEqual(res["cost_per_solve"], 0.76)

    def test_money_save_inkling_picks_pi(self):
        res = route(model="Inkling-2-Mini", task_type="general", budget="low", mode="money-save", log_path=self.log_path)
        self.assertEqual(res["harness"], "Pi")
        self.assertEqual(res["cost_per_solve"], 0.79)

    def test_money_save_enforces_attempt_and_dollar_caps(self):
        cap_attempts = route(
            model="GLM 5.2",
            task_type="general",
            budget="low",
            mode="money-save",
            attempts_used=3,
            log_path=self.log_path,
        )
        self.assertTrue(cap_attempts["cap_hit"])
        self.assertIsNone(cap_attempts["harness"])

        cap_cost = route(
            model="GLM 5.2",
            task_type="general",
            budget="low",
            mode="money-save",
            spent_usd=1.00,
            log_path=self.log_path,
        )
        self.assertTrue(cap_cost["cap_hit"])
        self.assertIsNone(cap_cost["harness"])

    def test_every_decision_is_logged(self):
        route(model="GLM 5.2", task_type="general", budget="low", log_path=self.log_path)
        with open(self.log_path, encoding="utf-8") as fp:
            lines = [json.loads(ln) for ln in fp if ln.strip()]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["harness"], "OpenHands SDK")


if __name__ == "__main__":
    unittest.main()
