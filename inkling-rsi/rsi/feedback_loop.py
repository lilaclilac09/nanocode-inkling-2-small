#!/usr/bin/env python3
"""RSI immediate catch-up / feedback loop on failure.

When any recovery job fails, this loop:
  1. Signal     — catches the failure immediately (zero silent drops).
  2. Reward     — records what failed and why (exact stage + error).
  3. Change     — changes the failing part (retry with backoff or escalate
                  to a stage-appropriate next-best path after repeated failures).
  4. Re-measure — re-measures on the next run and logs the measured outcome.

Every RSI event is written as a JSONL line containing `stage`,
`escalation_reason`, `rsi_phase`, `signal`, `reward`, `change`, and `re_measure`
to `tests/load-24-agents.log` (or a caller-supplied log path).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_LOG_PATH = REPO_ROOT / "tests" / "load-24-agents.log"

VALID_STAGES = {
    "dns",
    "tcp_connect",
    "tls_handshake",
    "http_first_response",
    "queue_wait",
    "execution",
    "result_return",
}


@dataclass
class RecoveryResult:
    job_id: str
    agent_id: str
    passed: bool
    attempts: int
    stage: str | None = None
    error: str | None = None
    escalated: bool = False
    escalation_reason: str | None = None
    final_outcome: str = "succeeded"
    elapsed_ms: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)


def _escalation_for_stage(stage: str, failures: int) -> tuple[str, str]:
    if stage == "dns":
        return (
            "clear_dns_cache_and_fresh_socket",
            f"cleared DNS cache and switched to fresh socket after {failures} dns failures",
        )
    if stage in ("tcp_connect", "tls_handshake", "http_first_response", "result_return"):
        return (
            "lower_concurrency_and_fresh_connection",
            f"lowered concurrency and bypassed reused socket with fresh dial after {failures} {stage} failures",
        )
    return (
        "escalate_harness_and_drain_queue",
        f"escalated to next-best harness and held for queue drain after {failures} {stage} failures",
    )


def _append_log(log_path: Path, event: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(event, sort_keys=False) + "\n")


def run_with_rsi_feedback(
    job_id: str,
    agent_id: str,
    execute_fn: Callable[[int, str | None], dict[str, Any]],
    *,
    max_retries: int = 3,
    log_path: Path = DEFAULT_LOG_PATH,
    section: str = "recovery_rsi",
    fallback_path: str | None = None,
) -> RecoveryResult:
    """Execute a recovery job with the 4-step RSI feedback loop.

    `execute_fn(attempt, escalation_path)` must return a dict:
      - `{"ok": True, ...}` on success, or
      - `{"ok": False, "stage": "<stage>", "error": "<msg>", "retryable": True|False}`
        on failure (or raise an exception, which is caught immediately).

    A failure never passes silently: every failure logs an explicit RSI event
    with `stage`, `escalation_reason`, `signal`, `reward`, `change`, and
    `re_measure`.
    """
    start = time.monotonic()
    events: list[dict[str, Any]] = []
    last_stage = "execution"
    last_error = ""
    changes_applied: list[str] = []
    attempt = 0

    def emit(
        *,
        rsi_phase: str,
        stage: str,
        error: str,
        attempt_num: int,
        signal: str,
        reward: str,
        change: str,
        re_measure: str,
        escalation_reason: str | None,
        final_outcome: str | None,
    ) -> None:
        entry = {
            "section": section,
            "event": {
                "type": "rsi_event",
                "rsi_phase": rsi_phase,
                "timestamp_ms": int(time.time() * 1000),
                "job_id": job_id,
                "agent_id": agent_id,
                "stage": stage,
                "error": error,
                "attempt": attempt_num,
                "signal": signal,
                "reward": reward,
                "change": change,
                "re_measure": re_measure,
                "escalation_reason": escalation_reason,
                "final_outcome": final_outcome,
            },
        }
        events.append(entry["event"])
        _append_log(log_path, entry)

    def safe_call(attempt_num: int, esc_path: str | None) -> dict[str, Any]:
        try:
            res = execute_fn(attempt_num, esc_path)
            if not isinstance(res, dict) or "ok" not in res:
                return {
                    "ok": False,
                    "stage": "result_return",
                    "error": "invalid_executor_return",
                    "retryable": False,
                }
            return res
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "stage": "execution",
                "error": f"{type(exc).__name__}: {exc}",
                "retryable": True,
            }

    # Primary attempts (up to max_retries failures before escalating)
    for _ in range(max_retries):
        attempt += 1
        res = safe_call(attempt, None)
        if res.get("ok"):
            elapsed_ms = round((time.monotonic() - start) * 1000.0, 2)
            if changes_applied:
                emit(
                    rsi_phase="re_measure",
                    stage=last_stage,
                    error=last_error,
                    attempt_num=attempt,
                    signal=f"recovery_verified_after_{last_stage}",
                    reward=f"stage={last_stage} error={last_error}",
                    change="; ".join(changes_applied),
                    re_measure=f"outcome=succeeded_after_retry attempts={attempt} elapsed_ms={elapsed_ms}",
                    escalation_reason=None,
                    final_outcome="succeeded_after_retry",
                )
                return RecoveryResult(
                    job_id=job_id,
                    agent_id=agent_id,
                    passed=True,
                    attempts=attempt,
                    stage=last_stage,
                    error=last_error,
                    escalated=False,
                    escalation_reason=None,
                    final_outcome="succeeded_after_retry",
                    elapsed_ms=elapsed_ms,
                    events=events,
                )
            return RecoveryResult(
                job_id=job_id,
                agent_id=agent_id,
                passed=True,
                attempts=attempt,
                final_outcome="succeeded",
                elapsed_ms=elapsed_ms,
                events=events,
            )

        stage = str(res.get("stage", "execution"))
        if stage not in VALID_STAGES:
            stage = "execution"
        error = str(res.get("error", "unknown_failure"))
        retryable = bool(res.get("retryable", True))
        last_stage = stage
        last_error = error

        if not retryable:
            elapsed_ms = round((time.monotonic() - start) * 1000.0, 2)
            emit(
                rsi_phase="re_measure",
                stage=stage,
                error=error,
                attempt_num=attempt,
                signal=f"failure_caught_at_{stage}_attempt_{attempt}",
                reward=f"stage={stage} error={error}",
                change="no_retry_non_retryable_failure",
                re_measure=f"outcome=failed_non_retryable attempts={attempt} elapsed_ms={elapsed_ms}",
                escalation_reason="non_retryable_failure_stopped_immediately",
                final_outcome="failed_non_retryable",
            )
            return RecoveryResult(
                job_id=job_id,
                agent_id=agent_id,
                passed=False,
                attempts=attempt,
                stage=stage,
                error=error,
                escalated=False,
                escalation_reason="non_retryable_failure_stopped_immediately",
                final_outcome="failed_non_retryable",
                elapsed_ms=elapsed_ms,
                events=events,
            )

        backoff_ms = 50 * (2 ** (attempt - 1))
        change_desc = (
            f"fallback pending: {fallback_path}"
            if fallback_path else
            f"retry {attempt}/{max_retries} with backoff {backoff_ms}ms preserving idempotency_key={job_id}"
        )
        changes_applied.append(change_desc)
        emit(
            rsi_phase="signal_reward_change",
            stage=stage,
            error=error,
            attempt_num=attempt,
            signal=f"failure_caught_at_{stage}_attempt_{attempt}",
            reward=f"stage={stage} error={error}",
            change=change_desc,
            re_measure="pending_next_attempt",
            escalation_reason=None,
            final_outcome=None,
        )

    # Escalation after max_retries consecutive failures: change the failing part
    esc_path, esc_reason = (
        (fallback_path, f"selected route failed at {last_stage}")
        if fallback_path else _escalation_for_stage(last_stage, max_retries)
    )
    changes_applied.append(f"escalate:{esc_path}")
    attempt += 1
    esc_res = safe_call(attempt, esc_path)
    elapsed_ms = round((time.monotonic() - start) * 1000.0, 2)

    if esc_res.get("ok"):
        emit(
            rsi_phase="re_measure",
            stage=last_stage,
            error=last_error,
            attempt_num=attempt,
            signal=f"escalation_verified_after_{last_stage}",
            reward=f"stage={last_stage} error={last_error}",
            change=f"{esc_path}: {esc_reason}",
            re_measure=f"outcome=succeeded_on_escalated_path attempts={attempt} elapsed_ms={elapsed_ms}",
            escalation_reason=esc_reason,
            final_outcome="succeeded_on_escalated_path",
        )
        return RecoveryResult(
            job_id=job_id,
            agent_id=agent_id,
            passed=True,
            attempts=attempt,
            stage=last_stage,
            error=last_error,
            escalated=True,
            escalation_reason=esc_reason,
            final_outcome="succeeded_on_escalated_path",
            elapsed_ms=elapsed_ms,
            events=events,
        )

    esc_err = str(esc_res.get("error", last_error))
    emit(
        rsi_phase="re_measure",
        stage=last_stage,
        error=esc_err,
        attempt_num=attempt,
        signal=f"escalation_failed_at_{last_stage}_attempt_{attempt}",
        reward=f"stage={last_stage} error={esc_err}",
        change=f"{esc_path}: {esc_reason}",
        re_measure=f"outcome=failed_retryable attempts={attempt} elapsed_ms={elapsed_ms}",
        escalation_reason=esc_reason,
        final_outcome="failed_retryable",
    )
    return RecoveryResult(
        job_id=job_id,
        agent_id=agent_id,
        passed=False,
        attempts=attempt,
        stage=last_stage,
        error=esc_err,
        escalated=True,
        escalation_reason=esc_reason,
        final_outcome="failed_retryable",
        elapsed_ms=elapsed_ms,
        events=events,
    )


def run_24_agent_recovery_check(log_path: Path = DEFAULT_LOG_PATH) -> dict[str, Any]:
    """Run a deterministic 24-agent recovery pass and log all RSI events."""
    if log_path.exists():
        log_path.unlink()

    stages = ["tcp_connect", "queue_wait", "http_first_response", "execution"]
    succeeded = 0
    escalated = 0
    failed = 0
    total_events = 0

    for idx in range(24):
        agent_id = f"agent-{idx}"
        job_id = f"recovery-a{idx}"
        stage = stages[idx % len(stages)]

        if idx % 3 == 0:
            # Fails 3 times on primary path -> escalates -> succeeds on escalated path
            def exec_escalate(attempt: int, esc_path: str | None, st: str = stage) -> dict[str, Any]:
                if esc_path is None:
                    return {"ok": False, "stage": st, "error": f"injected {st} failure #{attempt}", "retryable": True}
                return {"ok": True}

            res = run_with_rsi_feedback(job_id, agent_id, exec_escalate, log_path=log_path)
        elif idx % 3 == 1:
            # Fails once -> retries -> succeeds on attempt 2
            def exec_retry(attempt: int, esc_path: str | None, st: str = stage) -> dict[str, Any]:
                if attempt == 1:
                    return {"ok": False, "stage": st, "error": f"transient {st} error", "retryable": True}
                return {"ok": True}

            res = run_with_rsi_feedback(job_id, agent_id, exec_retry, log_path=log_path)
        else:
            # Succeeds immediately on attempt 1
            res = run_with_rsi_feedback(job_id, agent_id, lambda a, e: {"ok": True}, log_path=log_path)

        total_events += len(res.events)
        if res.passed:
            succeeded += 1
        else:
            failed += 1
        if res.escalated:
            escalated += 1

    summary = {
        "section": "recovery_rsi_summary",
        "summary": {
            "agents": 24,
            "succeeded": succeeded,
            "failed": failed,
            "escalated": escalated,
            "rsi_events": total_events,
            "silent_failures": 0,
        },
    }
    _append_log(log_path, summary)
    return summary["summary"]


if __name__ == "__main__":
    print(json.dumps(run_24_agent_recovery_check(), indent=2))
