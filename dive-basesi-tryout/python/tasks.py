"""Tiny verifier-graded task set for the DiVE + BaseRSI try-out repo.

Every task is checked by a program, never by an LLM judge. A task is a
prompt plus a verifier: answer text in, (pass, reason) out.

Maths tasks: the verifier extracts the final number from the answer and
compares it exactly.
Code tasks: the verifier extracts the Python code block, appends fixed
assertions, and runs the whole file in a subprocess with a short timeout.
Model code never runs in-process.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field


@dataclass
class Task:
    """One task: prompt, verifier, and a human-readable description."""

    task_id: str
    prompt: str
    description: str
    # verifier: (answer_text) -> (passed, reason)
    verifier: object = field(repr=False)

    def check(self, answer: str) -> tuple[bool, str]:
        return self.verifier(answer)  # type: ignore[operator]


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _last_number(text: str) -> float | None:
    """The last number appearing in the text, or None if there is none."""
    found = _NUMBER_RE.findall(text)
    if not found:
        return None
    return float(found[-1])


def make_number_verifier(expected: float):
    """Pass when the final number in the answer equals the expected value."""

    def verify(answer: str) -> tuple[bool, str]:
        got = _last_number(answer)
        if got is None:
            return False, "no number found in the answer"
        if abs(got - expected) < 1e-9:
            return True, f"final number {got:g} matches expected {expected:g}"
        return False, f"final number {got:g} != expected {expected:g}"

    return verify


_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def _extract_code(answer: str) -> str:
    """The first fenced Python block, or the whole answer if there is none."""
    match = _CODE_BLOCK_RE.search(answer)
    if match:
        return match.group(1).strip()
    return answer.strip()


def make_code_verifier(test_code: str, timeout_s: int = 5):
    """Pass when candidate code + fixed assertions run cleanly.

    The candidate code and the assertions are written to a temp file and
    run as `python3 <file>` in a subprocess with a timeout. A non-zero
    exit code, a timeout, or an empty code block all fail.
    """

    def verify(answer: str) -> tuple[bool, str]:
        code = _extract_code(answer)
        if not code:
            return False, "no code found in the answer"
        script = code + "\n\n" + test_code + "\n"
        with tempfile.NamedTemporaryFile(
            "w", suffix=".py", delete=True
        ) as tmp:
            tmp.write(script)
            tmp.flush()
            try:
                proc = subprocess.run(
                    [sys.executable, tmp.name],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return False, f"code timed out after {timeout_s}s"
            if proc.returncode == 0:
                return True, "all assertions passed"
            detail = (proc.stderr.strip().splitlines() or [""])[-1]
            return False, f"code failed: {detail[:200]}"

    return verify


def default_tasks() -> list[Task]:
    """The default task set: 3 maths, 3 code. Small on purpose."""
    return [
        Task(
            task_id="m1",
            prompt="What is 17 * 23 + 5? Give the final number.",
            description="17*23+5 = 396.",
            verifier=make_number_verifier(396),
        ),
        Task(
            task_id="m2",
            prompt=(
                "A train travels 60 km in 45 minutes. How many km does it "
                "travel in 2 hours at the same speed? Give the final number."
            ),
            description="60 km per 45 min -> 160 km in 2 hours.",
            verifier=make_number_verifier(160),
        ),
        Task(
            task_id="m3",
            prompt=(
                "What is the sum of the first 20 positive integers "
                "(1 + 2 + ... + 20)? Give the final number."
            ),
            description="Sum 1..20 = 210.",
            verifier=make_number_verifier(210),
        ),
        Task(
            task_id="c1",
            prompt=(
                "Write a Python function is_even(n) that returns True if n "
                "is even and False otherwise. Reply with a Python code block."
            ),
            description="is_even: 2 -> True, 3 -> False, 0 -> True.",
            verifier=make_code_verifier(
                "assert is_even(2) is True\n"
                "assert is_even(3) is False\n"
                "assert is_even(0) is True\n"
            ),
        ),
        Task(
            task_id="c2",
            prompt=(
                "Write a Python function reverse_str(s) that returns the "
                "string s reversed. Reply with a Python code block."
            ),
            description="reverse_str: 'abc' -> 'cba', '' -> ''.",
            verifier=make_code_verifier(
                "assert reverse_str('abc') == 'cba'\n"
                "assert reverse_str('') == ''\n"
            ),
        ),
        Task(
            task_id="c3",
            prompt=(
                "Write a Python function sum_list(xs) that returns the sum "
                "of the numbers in the list xs. Reply with a Python code block."
            ),
            description="sum_list: [1, 2, 3] -> 6, [] -> 0.",
            verifier=make_code_verifier(
                "assert sum_list([1, 2, 3]) == 6\n"
                "assert sum_list([]) == 0\n"
            ),
        ),
    ]


def get_task_set(name: str) -> list[Task]:
    """Return a task set by name. Only 'default' exists."""
    if name == "default":
        return default_tasks()
    raise ValueError(f"unknown task set: {name!r}")
