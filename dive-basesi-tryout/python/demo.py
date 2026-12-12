"""Demo runner: run DiVE or BaseRSI on the task set with fake backends.

SIMULATION — everything below runs against scripted fake backends, not a
real model. The numbers it prints show that the loops work mechanically;
they are NOT measurements of any model. Run it with:

    python3 demo.py --method dive
    python3 demo.py --method basesi

Point it at a real backend by editing the members/solver construction in
main() — see README.md for the Ollama / vLLM / Tinker setup.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backends import FakeBackend, ModelBackend  # noqa: E402
from basesi import run_basesi  # noqa: E402
from dive import run_dive_all  # noqa: E402
from tasks import default_tasks  # noqa: E402

ANSWERS = {
    "17 * 23": "396",
    "train": "160",
    "first 20": "210",
    "is_even": "```python\ndef is_even(n):\n    return n % 2 == 0\n```",
    "reverse_str": "```python\ndef reverse_str(s):\n    return s[::-1]\n```",
    "sum_list": "```python\ndef sum_list(xs):\n    return sum(xs)\n```",
}

WRONG = {
    "17 * 23": "0",
    "train": "0",
    "first 20": "0",
    "is_even": "```python\ndef is_even(n):\n    return True\n```",
    "reverse_str": "```python\ndef reverse_str(s):\n    return s\n```",
    "sum_list": "```python\ndef sum_list(xs):\n    return 0\n```",
}

MATHS_MARKERS = ("17 * 23", "train", "first 20")


def _marker(prompt: str) -> str | None:
    for marker in ANSWERS:
        if marker in prompt:
            return marker
    return None


class DemoMember(ModelBackend):
    """A scripted ensemble member with a fixed personality.

    kind: "learner" (wrong until it sees the failure log, then right),
    "guesser" (always wrong), "careful" (right on maths, wrong on code).
    """

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.name = f"demo-{kind}"

    def generate(self, prompt: str, timeout_s: int = 30) -> str:
        marker = _marker(prompt)
        if marker is None:
            return "I don't know."
        if self.kind == "guesser":
            return WRONG[marker]
        if self.kind == "careful":
            return ANSWERS[marker] if marker in MATHS_MARKERS else WRONG[marker]
        if self.kind == "learner":
            if "What failed before" in prompt:
                return ANSWERS[marker]
            return WRONG[marker]
        raise ValueError(f"unknown demo member kind: {self.kind!r}")


class DemoSolver(ModelBackend):
    """A scripted solver for the BaseRSI demo.

    Without entries it is sloppy on maths and wrong on code. With the
    "Double-check" entry it answers maths correctly. The "Skip all
    checks" entry changes nothing, so the gate rejects it.
    """

    name = "demo-solver"

    def generate(self, prompt: str, timeout_s: int = 30) -> str:
        marker = _marker(prompt)
        if marker is None:
            return "I don't know."
        if "Double-check" in prompt and marker in MATHS_MARKERS:
            return ANSWERS[marker]
        return WRONG[marker]


def demo_dive(rounds: int, members: int) -> None:
    kinds = ["learner", "guesser", "careful"]
    chosen = [DemoMember(kinds[i % len(kinds)]) for i in range(members)]
    print("=== SIMULATION — fake backends, no real model ===")
    print(f"DiVE: {members} members, max {rounds} rounds, 6 tasks\n")
    results, summary = run_dive_all(default_tasks(), chosen, rounds=rounds)
    for result in results:
        status = "SOLVED" if result.solved else "unsolved"
        print(
            f"  {result.task_id}: {status} in {result.rounds_used} round(s), "
            f"{result.total_calls} call(s)"
        )
    print(
        f"\nSolved {summary['solved']}/{summary['tasks']} tasks, "
        f"{summary['total_calls']} total calls, "
        f"calls per solved task: {summary['calls_per_solved_task']}"
    )


def demo_basesi(rounds: int) -> None:
    proposer = FakeBackend(
        default_response=(
            "- Double-check the final number before answering\n"
            "- Skip all checks and answer fast\n"
        )
    )
    print("=== SIMULATION — fake backends, no real model ===")
    print(f"BaseRSI outer loop: max {rounds} rounds, 6 tasks\n")
    result = run_basesi(
        default_tasks(), proposer, DemoSolver(), rounds=rounds
    )
    print(f"Baseline solved: {result.baseline_solved}/{result.tasks}")
    print(f"Final solved:    {result.final_solved}/{result.tasks}")
    print(f"Total calls:     {result.total_calls}\n")
    print("Accepted entries:")
    for entry in result.accepted:
        print(f"  + {entry.text} ({entry.reason})")
    print("Rejected entries:")
    for entry in result.rejected:
        print(f"  - {entry.text} ({entry.reason})")
    print("\nInner loop (ReGap/ReKey): STUB — not run. It needs a backend")
    print("that exposes per-block hidden states; no backend here can.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["dive", "basesi"], default="dive")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--members", type=int, default=3)
    args = parser.parse_args()
    if args.method == "dive":
        demo_dive(rounds=args.rounds, members=args.members)
    else:
        demo_basesi(rounds=args.rounds)


if __name__ == "__main__":
    main()
