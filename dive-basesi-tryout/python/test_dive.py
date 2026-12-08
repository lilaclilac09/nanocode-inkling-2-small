"""Tests for dive.py. Stdlib unittest only, fake backends only."""

import unittest

from backends import FakeBackend, ModelBackend
from dive import build_prompt, run_dive, run_dive_all
from tasks import default_tasks


def _task_m1():
    return [t for t in default_tasks() if t.task_id == "m1"][0]


class TestBuildPrompt(unittest.TestCase):
    def test_prompt_contains_task_memory_and_failures(self):
        prompt = build_prompt(
            _task_m1(),
            shared_memory=["best idea"],
            failure_log=["member 0 failed: wrong number"],
        )
        self.assertIn("17 * 23", prompt)
        self.assertIn("best idea", prompt)
        self.assertIn("wrong number", prompt)

    def test_empty_memory_and_log_still_builds(self):
        prompt = build_prompt(_task_m1(), [], [])
        self.assertIn("17 * 23", prompt)


class TestRunDive(unittest.TestCase):
    def test_solves_in_round_one_when_a_member_is_right(self):
        right = FakeBackend(default_response="396")
        wrong = FakeBackend(default_response="0")
        result = run_dive(_task_m1(), [wrong, right], rounds=3)
        self.assertTrue(result.solved)
        self.assertEqual(result.rounds_used, 1)
        self.assertEqual(result.total_calls, 2)
        self.assertEqual(result.per_member_passes.get("fake#1"), 1)

    def test_solves_in_round_two_after_a_logged_failure(self):
        # Learner: wrong until the prompt shows the failure log, then right.
        learner = FakeBackend(
            rules=[("What failed before", "396")],
            default_response="0",
        )
        result = run_dive(_task_m1(), [learner], rounds=3)
        self.assertTrue(result.solved)
        self.assertEqual(result.rounds_used, 2)
        self.assertEqual(len(result.failure_log), 1)
        self.assertIn("0", result.failure_log[0])

    def test_unsolved_after_max_rounds(self):
        # A different wrong answer every call, so every round has a new
        # idea and the loop runs out of rounds instead of stopping early.
        class CountingWrong(ModelBackend):
            def __init__(self):
                self.n = 0

            def generate(self, prompt, timeout_s=30):
                self.n += 1
                return f"wrong-{self.n}"

        result = run_dive(_task_m1(), [CountingWrong()], rounds=3)
        self.assertFalse(result.solved)
        self.assertEqual(result.rounds_used, 3)
        self.assertEqual(result.total_calls, 3)

    def test_stops_when_no_new_idea(self):
        # Same wrong answer every round: round 2 adds nothing new.
        wrong = FakeBackend(default_response="0")
        result = run_dive(_task_m1(), [wrong], rounds=5)
        self.assertFalse(result.solved)
        self.assertEqual(result.rounds_used, 2)

    def test_best_idea_wins_keeps_the_passing_candidate(self):
        wrong = FakeBackend(default_response="0")
        right = FakeBackend(default_response="396")
        result = run_dive(_task_m1(), [wrong, right], rounds=1)
        self.assertEqual(result.best_answer, "396")


class TestRunDiveAll(unittest.TestCase):
    def test_summary_counts(self):
        always_right = FakeBackend(default_response="396")
        # Only m1's answer is 396; other tasks fail, which is expected.
        _, summary = run_dive_all(
            default_tasks(), [always_right], rounds=1
        )
        self.assertEqual(summary["tasks"], 6)
        self.assertEqual(summary["solved"], 1)
        self.assertAlmostEqual(summary["pass_rate"], 1 / 6)
        self.assertEqual(summary["total_calls"], 6)
        self.assertEqual(summary["calls_per_solved_task"], 6.0)

    def test_calls_per_solved_is_none_when_nothing_solved(self):
        always_wrong = FakeBackend(default_response="0")
        _, summary = run_dive_all(default_tasks(), [always_wrong], rounds=1)
        self.assertEqual(summary["solved"], 0)
        self.assertIsNone(summary["calls_per_solved_task"])


if __name__ == "__main__":
    unittest.main()
