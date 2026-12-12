"""BaseRSI: training-free harness internalization (outer loop real, inner loop stub).

Paper: "Recursive Self-Improvement of a Base Vision-Language Model via
Training-Free Harness Internalization", arXiv:2611.24578, CUHK-Shenzhen,
18 Nov 2026.

The paper has two loops:
- Outer loop (implemented here, real): propose harness entries (short text
  procedures), then accept an entry ONLY if its gain holds when one
  benchmark is left out (the generalization gate). Accepted entries are
  prepended to future prompts.
- Inner loop (STUB here, on purpose): ReGap measures the per-block
  activation gap between a teacher prompt (with the entry) and a student
  prompt (without it); ReKey writes that gap into key-value neurons and
  removes the entry from the request. That needs per-block hidden states
  from the model. Chat/generation APIs do not expose them — Ollama,
  vLLM's chat endpoint, and Tinker all refuse by design — so this module
  does NOT fake it. Calling the inner loop on such a backend raises a
  clear error instead of a made-up number.

What a real inner loop would need: a model server that captures hidden
states, for example a custom vLLM/SGLang endpoint with a hidden-state
hook, or a local transformers run where the model object is in-process.
Until such a backend exists, the inner loop stays a stub, and any report
that claims a ReGap/ReKey result without one is false.

Honest limit, from the paper's own evidence: weight self-editing in this
family of work is only proven at 27B. Smaller models fail or break
themselves. Nothing here claims Inkling 2 Mini/Small can do it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from tasks import Task


@dataclass
class HarnessEntry:
    """One proposed harness entry plus its gate result."""

    text: str
    accepted: bool = False
    overall_gain: int = 0
    fold_gains: list[int] = field(default_factory=list)
    reason: str = ""


@dataclass
class BasesiResult:
    """Outcome of a BaseRSI outer-loop run."""

    baseline_solved: int
    final_solved: int
    tasks: int
    accepted: list[HarnessEntry] = field(default_factory=list)
    rejected: list[HarnessEntry] = field(default_factory=list)
    total_calls: int = 0


def format_entries(entries: list[HarnessEntry | str]) -> str:
    """Entries as prompt text, one per line."""
    texts = [e.text if isinstance(e, HarnessEntry) else e for e in entries]
    return "\n".join(f"- {t}" for t in texts)


def propose_entries(
    proposer, tasks: list[Task], existing: list[HarnessEntry], n: int = 3,
    timeout_s: int = 30,
) -> list[str]:
    """Ask the proposer backend for candidate harness entries.

    The proposer sees the tasks and the entries already accepted, and
    returns one entry per line. Lines are cleaned of bullets/numbers;
    empty lines are dropped; at most n entries are kept.
    """
    task_lines = "\n".join(f"- {t.task_id}: {t.description}" for t in tasks)
    existing_text = format_entries(existing) if existing else "(none yet)"
    prompt = (
        "You improve a harness: a set of short procedures prepended to "
        "task prompts.\n"
        f"Tasks:\n{task_lines}\n\n"
        f"Entries already accepted:\n{existing_text}\n\n"
        "Propose new harness entries, one per line, each starting with '- '. "
        "Each entry must be a concrete procedure, not a vague wish."
    )
    reply = proposer.generate(prompt, timeout_s=timeout_s)
    entries: list[str] = []
    for line in reply.splitlines():
        line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
        if len(line) >= 3:
            entries.append(line)
        if len(entries) >= n:
            break
    return entries


def score_tasks(
    tasks: list[Task],
    solver,
    entries: list[HarnessEntry | str],
    timeout_s: int = 30,
) -> tuple[int, dict[str, bool]]:
    """Solve tasks with the given entries prepended. Returns (solved, per-task)."""
    prefix = format_entries(entries)
    solved = 0
    per_task: dict[str, bool] = {}
    for task in tasks:
        prompt = f"{prefix}\n\n{task.prompt}" if prefix else task.prompt
        answer = solver.generate(prompt, timeout_s=timeout_s)
        passed, _ = task.check(answer)
        per_task[task.task_id] = passed
        solved += 1 if passed else 0
    return solved, per_task


def leave_one_out_gate(
    tasks: list[Task],
    solver,
    entry_text: str,
    timeout_s: int = 30,
) -> tuple[bool, int, list[int], int]:
    """The generalization gate for one candidate entry.

    Accept only if the entry helps overall AND never hurts on any
    leave-one-out fold: for each task left out in turn, the gain on the
    remaining tasks must be >= 0. An entry that only helps the tasks it
    was tuned on while hurting another task fails the gate.

    Returns (accepted, overall_gain, fold_gains, calls_made).
    """
    calls = 0
    baseline, base_scores = score_tasks(tasks, solver, [], timeout_s)
    calls += len(tasks)
    with_entry, entry_scores = score_tasks(tasks, solver, [entry_text], timeout_s)
    calls += len(tasks)
    overall_gain = with_entry - baseline

    fold_gains: list[int] = []
    for i in range(len(tasks)):
        if getattr(solver, "deterministic", False) and len(base_scores) == len(tasks):
            task_id = tasks[i].task_id
            fold_gains.append(overall_gain - int(entry_scores[task_id]) + int(base_scores[task_id]))
            continue
        rest = tasks[:i] + tasks[i + 1:]
        base_rest, _ = score_tasks(rest, solver, [], timeout_s)
        calls += len(rest)
        with_rest, _ = score_tasks(rest, solver, [entry_text], timeout_s)
        calls += len(rest)
        fold_gains.append(with_rest - base_rest)

    accepted = overall_gain > 0 and all(g >= 0 for g in fold_gains)
    return accepted, overall_gain, fold_gains, calls


def run_basesi(
    tasks: list[Task],
    proposer,
    solver,
    rounds: int = 2,
    entries_per_round: int = 3,
    timeout_s: int = 30,
) -> BasesiResult:
    """Run the BaseRSI outer loop: propose entries, gate them, keep the good ones."""
    total_calls = 0
    baseline_solved, _ = score_tasks(tasks, solver, [], timeout_s)
    total_calls += len(tasks)
    accepted: list[HarnessEntry] = []
    rejected: list[HarnessEntry] = []
    seen: set[str] = set()

    for _ in range(rounds):
        candidates = propose_entries(
            proposer, tasks, accepted, n=entries_per_round, timeout_s=timeout_s
        )
        total_calls += 1
        if not candidates:
            break
        for text in candidates:
            if text in seen:
                continue
            seen.add(text)
            ok, gain, folds, calls = leave_one_out_gate(
                tasks, solver, text, timeout_s
            )
            total_calls += calls
            entry = HarnessEntry(
                text=text, accepted=ok, overall_gain=gain, fold_gains=folds
            )
            if ok:
                entry.reason = (
                    f"accepted: overall gain +{gain}, "
                    f"fold gains {folds} (never negative)"
                )
                accepted.append(entry)
            else:
                entry.reason = (
                    f"rejected: overall gain {gain:+d}, "
                    f"fold gains {folds} (must be > 0 overall and >= 0 per fold)"
                )
                rejected.append(entry)

    final_solved, _ = score_tasks(tasks, solver, accepted, timeout_s)
    total_calls += len(tasks)
    return BasesiResult(
        baseline_solved=baseline_solved,
        final_solved=final_solved,
        tasks=len(tasks),
        accepted=accepted,
        rejected=rejected,
        total_calls=total_calls,
    )


def regap_rekey(backend, entry_text: str, task_prompt: str) -> float:
    """BaseRSI inner loop (ReGap + ReKey). STUB — see module docstring.

    Measures the activation gap between the prompt with the harness entry
    (teacher) and without it (student), then writes the gap into
    key-value neurons. That requires per-block hidden states, which no
    backend in this repo can provide. Calling this raises RuntimeError
    with an explanation instead of returning a fake number.
    """
    prompt_with = f"{entry_text}\n\n{task_prompt}"
    try:
        gap = backend.activation_gap(prompt_with, task_prompt)
    except NotImplementedError as exc:
        raise RuntimeError(
            "BaseRSI inner loop is a STUB on this backend: "
            f"{exc} "
            "To run ReGap/ReKey for real, point this at a model server "
            "that exposes per-block hidden states."
        ) from exc
    # If a future backend implements activation_gap, the ReKey write
    # would go here. It does not exist yet, so reaching this line means
    # a backend claims support it has not proven.
    raise RuntimeError(
        "activation_gap returned a value, but no ReKey weight-write "
        "implementation exists in this repo. Refusing to pretend the "
        f"inner loop ran (gap was {gap!r})."
    )
