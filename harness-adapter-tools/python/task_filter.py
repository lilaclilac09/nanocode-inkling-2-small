"""Task filtering for harness-adapter RL training.

From Hugging Face's harness-adapters-at-scale recipe
(https://huggingface.co/blog/harness-adapters-at-scale):

- Validate each task's verifier first (the `openenv validate` checks).
- Keep only tasks the base model SOMETIMES solves: GRPO scores attempts
  against each other, so a task solved every time or never gives no
  learning signal. HF's numbers on 442 scored tasks: 151 always solved,
  120 never solved, 171 sometimes solved (the qualified set).
"""

from dataclasses import dataclass


@dataclass
class TaskResult:
    task_id: str
    attempts: list[bool]  # True = solved, one entry per attempt


def qualify(results, min_attempts=4):
    """Split task results into qualified / always-solved / never-solved.

    Returns a dict of task-id lists. Tasks with fewer than min_attempts
    attempts are skipped (not enough evidence either way).
    """
    qualified, always, never = [], [], []
    for r in results:
        if len(r.attempts) < min_attempts:
            continue
        solved = sum(r.attempts)
        if solved == 0:
            never.append(r.task_id)
        elif solved == len(r.attempts):
            always.append(r.task_id)
        else:
            qualified.append(r.task_id)
    return {"qualified": qualified, "always_solved": always, "never_solved": never}


def validate_verifier(verifier, reference, noop, wrong, run_reference, max_reward=1.0):
    """The four `openenv validate` semantic checks, simplified.

    verifier: callable(solution) -> reward.
    reference: the reference solution. noop: doing nothing.
    wrong: a known-wrong solution. run_reference: zero-arg callable that
    re-runs the reference solution fresh and returns its reward.

    Returns a dict of check name -> bool. All True means the task is usable.
    """
    return {
        # oracle_max: the reference solution must earn the maximum reward.
        "oracle_max": verifier(reference) == max_reward,
        # floor_gap: doing nothing must score clearly lower than the reference.
        "floor_gap": verifier(noop) < verifier(reference),
        # canary_floor: a known-wrong solution must not score above doing nothing.
        "canary_floor": verifier(wrong) <= verifier(noop),
        # determinism: replaying the reference must give the same reward.
        "determinism": run_reference() == run_reference(),
    }
