"""Stdlib tests for task_filter.py (no torch needed).

Run from this directory:  python3 -m unittest test_task_filter -v
"""

import unittest

from task_filter import TaskResult, qualify, validate_verifier


class TestQualify(unittest.TestCase):
    def test_splits(self):
        results = [
            TaskResult("t-sometimes", [True, False, True, False]),
            TaskResult("t-always", [True, True, True, True]),
            TaskResult("t-never", [False, False, False, False]),
            TaskResult("t-too-few", [True, False]),  # skipped: < 4 attempts
        ]
        got = qualify(results)
        self.assertEqual(got["qualified"], ["t-sometimes"])
        self.assertEqual(got["always_solved"], ["t-always"])
        self.assertEqual(got["never_solved"], ["t-never"])

    def test_empty(self):
        self.assertEqual(
            qualify([]), {"qualified": [], "always_solved": [], "never_solved": []}
        )


class TestValidateVerifier(unittest.TestCase):
    def _good(self):
        scores = {"ref": 1.0, "noop": 0.0, "wrong": 0.0}
        return lambda sol: scores[sol], lambda: 1.0

    def test_all_pass(self):
        verifier, run_reference = self._good()
        checks = validate_verifier(verifier, "ref", "noop", "wrong", run_reference)
        self.assertTrue(all(checks.values()))

    def test_bad_verifier_accepts_wrong(self):
        # A verifier that rewards the known-wrong solution must fail canary_floor.
        verifier = lambda sol: {"ref": 1.0, "noop": 0.0, "wrong": 0.5}[sol]
        checks = validate_verifier(verifier, "ref", "noop", "wrong", lambda: 1.0)
        self.assertFalse(checks["canary_floor"])
        self.assertTrue(checks["oracle_max"])

    def test_reference_not_max(self):
        verifier = lambda sol: {"ref": 0.5, "noop": 0.0, "wrong": 0.0}[sol]
        checks = validate_verifier(verifier, "ref", "noop", "wrong", lambda: 0.5)
        self.assertFalse(checks["oracle_max"])


if __name__ == "__main__":
    unittest.main()
