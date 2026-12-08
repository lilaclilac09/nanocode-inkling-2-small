"""DiVE: recursive self-improvement with an ensemble of small models.

Paper: "Diversity over Scale: Recursive Self-Improvement with Ensembles
of Small Open-Weight Models", arXiv:2611.28420, Nananukul & Kejriwal,
20 Nov 2026.

The paper's three components, as implemented here:
- Shared memory: the best ideas so far, shown to every member each round.
- Failure log: failed attempts with the reason they failed, shown so
  members do not repeat the same mistake.
- Best-idea-wins rounds: every member proposes a candidate from the same
  context; the verifier grades each one; the best candidate is kept.

Nothing here changes model weights. The loop only changes the text the
models see (memory + failure log) and which candidate is kept. That is
why DiVE is the safe first path for small models: it needs no training,
no gradients, and no weight editing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tasks import Task


@dataclass
class DiveRound:
    """What happened in one round: one candidate per member, graded."""

    round_no: int
    candidates: list[tuple[str, str, bool, str]] = field(default_factory=list)
    # (member_name, candidate_text, passed, reason)


@dataclass
class DiveResult:
    """Outcome of a DiVE run on one task."""

    task_id: str
    solved: bool
    rounds_used: int
    total_calls: int
    best_answer: str = ""
    per_member_passes: dict[str, int] = field(default_factory=dict)
    rounds: list[DiveRound] = field(default_factory=list)
    shared_memory: list[str] = field(default_factory=list)
    failure_log: list[str] = field(default_factory=list)


def build_prompt(
    task: Task, shared_memory: list[str], failure_log: list[str]
) -> str:
    """The context every member sees: task + memory + failures."""
    parts = [task.prompt, ""]
    if shared_memory:
        parts.append("Shared memory — best ideas so far:")
        for idea in shared_memory:
            parts.append(f"- {idea}")
        parts.append("")
    if failure_log:
        parts.append("What failed before — do not repeat these mistakes:")
        for failure in failure_log:
            parts.append(f"- {failure}")
        parts.append("")
    parts.append("Propose your best solution.")
    return "\n".join(parts)


def run_dive(
    task: Task,
    members: list,
    rounds: int = 3,
    timeout_s: int = 30,
) -> DiveResult:
    """Run the DiVE loop on one task.

    members: list of backends (each is one ensemble member). Every round,
    each member proposes from the same context; the verifier grades all
    candidates; the best one wins. Stops when a candidate passes, when
    rounds run out, or when a round produces no new idea at all (every
    candidate was already tried and failed).
    """
    shared_memory: list[str] = []
    failure_log: list[str] = []
    seen_candidates: set[str] = set()
    result_rounds: list[DiveRound] = []
    per_member_passes: dict[str, int] = {}
    total_calls = 0
    best_answer = ""
    solved = False
    rounds_used = 0

    for round_no in range(1, rounds + 1):
        rounds_used = round_no
        prompt = build_prompt(task, shared_memory, failure_log)
        round_record = DiveRound(round_no=round_no)
        new_idea = False
        round_best: tuple[str, str, bool, str] | None = None

        for i, member in enumerate(members):
            member_name = f"{member.name}#{i}"
            candidate = member.generate(prompt, timeout_s=timeout_s)
            total_calls += 1
            passed, reason = task.check(candidate)
            round_record.candidates.append(
                (member_name, candidate, passed, reason)
            )
            if passed:
                per_member_passes[member_name] = (
                    per_member_passes.get(member_name, 0) + 1
                )
            if candidate.strip() not in seen_candidates:
                new_idea = True
                seen_candidates.add(candidate.strip())
            if round_best is None or (passed and not round_best[2]):
                round_best = (member_name, candidate, passed, reason)

        result_rounds.append(round_record)

        if round_best is None:
            break
        _, best_text, best_passed, best_reason = round_best
        if best_passed:
            solved = True
            best_answer = best_text
            shared_memory.append(f"SOLVED by {round_best[0]}: {best_text[:200]}")
            break

        # Best-idea-wins: keep the best failed candidate as the idea to
        # build on, and log every failure so the next round avoids it.
        shared_memory.append(f"Best attempt so far: {best_text[:200]}")
        for member_name, candidate, passed, reason in round_record.candidates:
            if not passed:
                failure_log.append(
                    f"{member_name} tried {candidate[:120]!r} — failed: {reason}"
                )
        if not new_idea:
            # Nobody had a new idea this round; further rounds would just
            # repeat the same candidates.
            break

    return DiveResult(
        task_id=task.task_id,
        solved=solved,
        rounds_used=rounds_used,
        total_calls=total_calls,
        best_answer=best_answer,
        per_member_passes=per_member_passes,
        rounds=result_rounds,
        shared_memory=shared_memory,
        failure_log=failure_log,
    )


def run_dive_all(
    tasks: list[Task],
    members: list,
    rounds: int = 3,
    timeout_s: int = 30,
) -> tuple[list[DiveResult], dict]:
    """Run DiVE on every task and summarise.

    Summary keys: tasks, solved, pass_rate, total_calls,
    calls_per_solved_task (None when nothing was solved).
    """
    results = [run_dive(t, members, rounds, timeout_s) for t in tasks]
    solved = sum(1 for r in results if r.solved)
    total_calls = sum(r.total_calls for r in results)
    summary = {
        "tasks": len(results),
        "solved": solved,
        "pass_rate": solved / len(results) if results else 0.0,
        "total_calls": total_calls,
        "calls_per_solved_task": (
            total_calls / solved if solved else None
        ),
    }
    return results, summary
