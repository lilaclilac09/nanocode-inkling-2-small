"""Tests for tasks.py. Stdlib unittest only."""

import unittest

from tasks import default_tasks, get_task_set, make_code_verifier, make_number_verifier


class TestNumberVerifier(unittest.TestCase):
    def test_right_number_passes(self):
        verify = make_number_verifier(42)
        self.assertTrue(verify("The answer is 42")[0])

    def test_last_number_is_used(self):
        verify = make_number_verifier(42)
        self.assertTrue(verify("First I thought 7, but the answer is 42")[0])

    def test_wrong_number_fails(self):
        verify = make_number_verifier(42)
        passed, reason = verify("The answer is 43")
        self.assertFalse(passed)
        self.assertIn("43", reason)

    def test_no_number_fails(self):
        verify = make_number_verifier(42)
        self.assertFalse(verify("I have no idea")[0])


class TestCodeVerifier(unittest.TestCase):
    def test_correct_code_passes(self):
        verify = make_code_verifier("assert add(2, 3) == 5\n")
        passed, _ = verify("```python\ndef add(a, b):\n    return a + b\n```")
        self.assertTrue(passed)

    def test_wrong_code_fails(self):
        verify = make_code_verifier("assert add(2, 3) == 5\n")
        passed, _ = verify("```python\ndef add(a, b):\n    return a - b\n```")
        self.assertFalse(passed)

    def test_empty_code_fails(self):
        verify = make_code_verifier("assert True\n")
        self.assertFalse(verify("no code here at all")[0])

    def test_code_without_fence_still_checked(self):
        verify = make_code_verifier("assert add(1, 1) == 2\n")
        passed, _ = verify("def add(a, b):\n    return a + b")
        self.assertTrue(passed)


class TestDefaultTaskSet(unittest.TestCase):
    def test_six_tasks_three_maths_three_code(self):
        tasks = default_tasks()
        self.assertEqual(len(tasks), 6)
        maths = [t for t in tasks if t.task_id.startswith("m")]
        code = [t for t in tasks if t.task_id.startswith("c")]
        self.assertEqual(len(maths), 3)
        self.assertEqual(len(code), 3)

    def test_every_task_has_a_right_answer_that_passes(self):
        right_answers = {
            "m1": "396",
            "m2": "160",
            "m3": "210",
            "c1": "```python\ndef is_even(n):\n    return n % 2 == 0\n```",
            "c2": "```python\ndef reverse_str(s):\n    return s[::-1]\n```",
            "c3": "```python\ndef sum_list(xs):\n    return sum(xs)\n```",
        }
        for task in default_tasks():
            passed, reason = task.check(right_answers[task.task_id])
            self.assertTrue(passed, f"{task.task_id} should pass: {reason}")

    def test_every_task_has_a_wrong_answer_that_fails(self):
        wrong_answers = {
            "m1": "0",
            "m2": "0",
            "m3": "0",
            "c1": "```python\ndef is_even(n):\n    return True\n```",
            "c2": "```python\ndef reverse_str(s):\n    return s\n```",
            "c3": "```python\ndef sum_list(xs):\n    return 0\n```",
        }
        for task in default_tasks():
            passed, _ = task.check(wrong_answers[task.task_id])
            self.assertFalse(passed, f"{task.task_id} should fail")

    def test_unknown_task_set_raises(self):
        with self.assertRaises(ValueError):
            get_task_set("nope")


if __name__ == "__main__":
    unittest.main()
