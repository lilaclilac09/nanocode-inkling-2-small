"""Tests for the 4-step RSI immediate catch-up / feedback loop on failure."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

RSI_DIR = Path(__file__).resolve().parent.parent / "rsi"
sys.path.insert(0, str(RSI_DIR))

import feedback_loop  # noqa: E402


REQUIRED_RSI_KEYS = (
    "stage",
    "escalation_reason",
    "rsi_phase",
    "signal",
    "reward",
    "change",
    "re_measure",
)


class TestRsiFeedbackLoop(unittest.TestCase):
    def test_retry_then_remeasure_success_logs_all_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "load-24-agents.log"

            def exec_fn(attempt: int, esc_path: str | None) -> dict:
                if attempt == 1:
                    return {
                        "ok": False,
                        "stage": "queue_wait",
                        "error": "HTTP 503 overloaded",
                        "retryable": True,
                    }
                return {"ok": True}

            res = feedback_loop.run_with_rsi_feedback(
                "job-retry-1", "agent-1", exec_fn, log_path=log_path
            )
            self.assertTrue(res.passed)
            self.assertEqual(res.attempts, 2)
            self.assertEqual(res.final_outcome, "succeeded_after_retry")
            self.assertEqual(len(res.events), 2)
            for ev in res.events:
                for k in REQUIRED_RSI_KEYS:
                    self.assertIn(k, ev)
            self.assertEqual(res.events[0]["rsi_phase"], "signal_reward_change")
            self.assertEqual(res.events[1]["rsi_phase"], "re_measure")

    def test_escalates_after_three_failures_with_stage_and_escalation_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "load-24-agents.log"

            def exec_fn(attempt: int, esc_path: str | None) -> dict:
                if esc_path is None:
                    return {
                        "ok": False,
                        "stage": "tcp_connect",
                        "error": "connection reset by peer",
                        "retryable": True,
                    }
                return {"ok": True}

            res = feedback_loop.run_with_rsi_feedback(
                "job-esc-1", "agent-2", exec_fn, log_path=log_path
            )
            self.assertTrue(res.passed)
            self.assertTrue(res.escalated)
            self.assertEqual(res.attempts, 4)
            self.assertIsNotNone(res.escalation_reason)
            self.assertIn("tcp_connect", res.escalation_reason)
            self.assertEqual(len(res.events), 4)
            self.assertEqual(res.events[-1]["rsi_phase"], "re_measure")
            self.assertEqual(res.events[-1]["final_outcome"], "succeeded_on_escalated_path")

    def test_non_retryable_failure_never_passes_silently(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "load-24-agents.log"

            res = feedback_loop.run_with_rsi_feedback(
                "job-bad-400",
                "agent-3",
                lambda a, e: {
                    "ok": False,
                    "stage": "http_first_response",
                    "error": "HTTP 400 bad request",
                    "retryable": False,
                },
                log_path=log_path,
            )
            self.assertFalse(res.passed)
            self.assertEqual(res.attempts, 1)
            self.assertEqual(len(res.events), 1)
            self.assertEqual(res.events[0]["stage"], "http_first_response")
            self.assertIsNotNone(res.events[0]["escalation_reason"])

    def test_24_agent_recovery_log_has_zero_missing_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "load-24-agents.log"
            summary = feedback_loop.run_24_agent_recovery_check(log_path=log_path)
            self.assertEqual(summary["agents"], 24)
            self.assertEqual(summary["succeeded"], 24)
            self.assertEqual(summary["failed"], 0)
            self.assertEqual(summary["escalated"], 8)
            self.assertEqual(summary["silent_failures"], 0)

            rsi_events = []
            with open(log_path, encoding="utf-8") as fp:
                for line in fp:
                    row = json.loads(line)
                    ev = row.get("event")
                    if isinstance(ev, dict) and ev.get("type") == "rsi_event":
                        rsi_events.append(ev)

            self.assertEqual(len(rsi_events), 48)
            for ev in rsi_events:
                for k in REQUIRED_RSI_KEYS:
                    self.assertIn(k, ev)
            self.assertTrue(any(ev["escalation_reason"] for ev in rsi_events))
            self.assertTrue(any(ev["rsi_phase"] == "re_measure" for ev in rsi_events))


if __name__ == "__main__":
    unittest.main()
