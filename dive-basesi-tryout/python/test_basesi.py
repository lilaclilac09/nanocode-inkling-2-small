"""Tests for basesi.py. Stdlib unittest only, fake backends only."""

import unittest

from backends import FakeBackend, ModelBackend
from basesi import (
    format_entries,
    leave_one_out_gate,
    propose_entries,
    regap_rekey,
    run_basesi,
    score_tasks,
)
from tasks import default_tasks


class KeyedSolver(ModelBackend):
    """Canned answers: first rule whose substrings ALL match wins."""

    def __init__(self, rules, default="0"):
        self.rules = rules
        self.default = default

    def generate(self, prompt, timeout_s=30):
        for needles, response in self.rules:
            if all(n in prompt for n in needles):
                return response
        return self.default


def _tasks_m1_m2():
    tasks = default_tasks()
    return [t for t in tasks if t.task_id in ("m1", "m2")]


class TestFormatEntries(unittest.TestCase):
    def test_formats_as_bullets(self):
        self.assertEqual(format_entries(["a", "b"]), "- a\n- b")
        self.assertEqual(format_entries([]), "")


class TestProposeEntries(unittest.TestCase):
    def test_parses_bulleted_lines(self):
        proposer = FakeBackend(
            default_response="- First idea\n- Second idea\n"
        )
        entries = propose_entries(proposer, _tasks_m1_m2(), [])
        self.assertEqual(entries, ["First idea", "Second idea"])

    def test_cleans_numbered_lines_and_limits_count(self):
        proposer = FakeBackend(
            default_response="1. One\n2. Two\n3. Three\n4. Four\n"
        )
        entries = propose_entries(proposer, _tasks_m1_m2(), [], n=2)
        self.assertEqual(entries, ["One", "Two"])


class TestLeaveOneOutGate(unittest.TestCase):
    def test_deterministic_solver_reuses_task_scores_only_within_gate(self):
        tasks = _tasks_m1_m2()
        solver = FakeBackend(rules=[("HELPFUL", "396")], default_response="0")
        cached = leave_one_out_gate(tasks, solver, "HELPFUL")
        self.assertEqual(cached[3], 2 * len(tasks))
        self.assertEqual(len(solver.calls), cached[3])
        solver.deterministic = False
        uncached = leave_one_out_gate(tasks, solver, "HELPFUL")
        self.assertEqual(cached[:3], uncached[:3])
        self.assertGreater(uncached[3], cached[3])

    def test_accepts_entry_that_helps_and_hurts_nothing(self):
        solver = KeyedSolver(
            rules=[
                (("HELPFUL", "17 * 23"), "396"),
                (("HELPFUL", "train"), "160"),
            ],
            default="0",
        )
        ok, gain, folds, _ = leave_one_out_gate(
            _tasks_m1_m2(), solver, "HELPFUL hint"
        )
        self.assertTrue(ok)
        self.assertEqual(gain, 2)
        self.assertEqual(folds, [1, 1])

    def test_rejects_entry_that_only_helps_its_tuning_task(self):
        # Baseline: m1 wrong, m2 right. "MIXED" fixes m1 but breaks m2.
        solver = KeyedSolver(
            rules=[
                (("MIXED", "train"), "999"),
                (("MIXED", "17 * 23"), "396"),
                (("train",), "160"),
            ],
            default="0",
        )
        ok, gain, folds, _ = leave_one_out_gate(
            _tasks_m1_m2(), solver, "MIXED hint"
        )
        self.assertFalse(ok)
        self.assertEqual(gain, 0)
        self.assertIn(-1, folds)


class TestScoreTasks(unittest.TestCase):
    def test_entries_are_prepended(self):
        solver = KeyedSolver(
            rules=[(("HELPFUL", "17 * 23"), "396")], default="0"
        )
        solved, per_task = score_tasks(
            _tasks_m1_m2(), solver, ["HELPFUL hint"]
        )
        self.assertEqual(solved, 1)
        self.assertTrue(per_task["m1"])
        self.assertFalse(per_task["m2"])


class TestRunBasesi(unittest.TestCase):
    def test_end_to_end_accepts_helpful_entry(self):
        proposer = FakeBackend(
            default_response="- HELPFUL hint\n- MIXED hint\n"
        )
        solver = KeyedSolver(
            rules=[
                (("MIXED", "train"), "999"),
                (("MIXED", "17 * 23"), "396"),
                (("HELPFUL", "17 * 23"), "396"),
                (("HELPFUL", "train"), "160"),
                (("train",), "160"),
            ],
            default="0",
        )
        result = run_basesi(_tasks_m1_m2(), proposer, solver, rounds=2)
        self.assertEqual(result.baseline_solved, 1)
        self.assertEqual(result.final_solved, 2)
        self.assertEqual(len(result.accepted), 1)
        self.assertIn("HELPFUL", result.accepted[0].text)
        self.assertEqual(len(result.rejected), 1)
        self.assertIn("MIXED", result.rejected[0].text)
        self.assertGreater(result.total_calls, 0)

    def test_duplicate_proposals_are_not_re_gated(self):
        proposer = FakeBackend(default_response="- HELPFUL hint\n")
        solver = KeyedSolver(
            rules=[
                (("HELPFUL", "17 * 23"), "396"),
                (("HELPFUL", "train"), "160"),
            ],
            default="0",
        )
        result = run_basesi(_tasks_m1_m2(), proposer, solver, rounds=3)
        self.assertEqual(len(result.accepted), 1)
        self.assertEqual(result.rejected, [])


class TestInnerLoopStub(unittest.TestCase):
    def test_regap_rekey_refuses_chat_backend(self):
        with self.assertRaises(RuntimeError) as ctx:
            regap_rekey(FakeBackend(), "some entry", "some task")
        self.assertIn("STUB", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
