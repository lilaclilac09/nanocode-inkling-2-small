"""Fixed-model harness evaluator (Layer 1 & Layer 2).

Enforces the core experimental invariant:
    MODEL FIXED, HARNESS IS THE ONLY VARIABLE.

Every evaluation pins `FixedModelSpec` (Inkling 2 Mini + pinned adapter revision)
and reports score AND cost together with every failure counted (zero silent drops).
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import yaml

from .sensors import (
    DEFAULT_MAX_LINE_LENGTH,
    SENSOR_ORDER,
    SensorResult,
    StateDriftResult,
    StateDriftSensor,
    run_sensors,
)

INKLING_RSI_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = INKLING_RSI_ROOT / "config.yaml"
DEFAULT_VISIBLE_TASKS_DIR = INKLING_RSI_ROOT / "eval" / "tasks"


@dataclass(frozen=True)
class FixedModelSpec:
    """Immutable pinned model + adapter specification. Never varied during harness eval."""

    model_id: str
    model_revision: str
    adapter_id: str
    adapter_revision: str
    cost_per_million_input_usd: float = 0.30
    cost_per_million_output_usd: float = 1.00

    @classmethod
    def from_repo_config(cls, config_path: Path = DEFAULT_CONFIG_PATH) -> "FixedModelSpec":
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        m = cfg["models"]["inkling_2_mini"]
        a = cfg["adapters"]["pi_adapted"]
        inf = cfg.get("inference", {})
        # Keep non-zero reference pricing when local config sets 0.0 so cost tracking
        # stays informative; callers can override explicitly.
        in_rate = float(inf.get("cost_per_million_input_tokens_usd", 0.0) or 0.0)
        out_rate = float(inf.get("cost_per_million_output_tokens_usd", 0.0) or 0.0)
        if in_rate == 0.0 and out_rate == 0.0:
            in_rate = 0.30
            out_rate = 1.00
        return cls(
            model_id=m["display_name"],
            model_revision=m["hf_base_revision"],
            adapter_id=a["alias"],
            adapter_revision=a["hf_revision"],
            cost_per_million_input_usd=in_rate,
            cost_per_million_output_usd=out_rate,
        )

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "fingerprint": self.fingerprint()}


@dataclass(frozen=True)
class HarnessConfig:
    """The ONLY variable changed across harness evaluations."""

    harness_id: str
    name: str
    tools: str
    no_tools: bool
    thinking: str
    preload_context: bool
    max_turns: int
    timeout_secs: int
    system_prompt: str
    read_tolerance: float = 0.25
    max_line_length: int = DEFAULT_MAX_LINE_LENGTH
    checkpoint_waiting_state: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path) -> "HarnessConfig":
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        known = {
            "id",
            "name",
            "tools",
            "no_tools",
            "thinking",
            "preload_context",
            "max_turns",
            "timeout_secs",
            "system_prompt",
            "read_tolerance",
            "max_line_length",
            "checkpoint_waiting_state",
        }
        extra = {k: v for k, v in raw.items() if k not in known}
        return cls(
            harness_id=str(raw["id"]),
            name=str(raw.get("name", raw["id"])),
            tools=str(raw.get("tools", "")),
            no_tools=bool(raw.get("no_tools", False)),
            thinking=str(raw.get("thinking", "off")),
            preload_context=bool(raw.get("preload_context", False)),
            max_turns=int(raw.get("max_turns", 10)),
            timeout_secs=int(raw.get("timeout_secs", 120)),
            system_prompt=str(raw.get("system_prompt", "")),
            read_tolerance=float(raw.get("read_tolerance", 0.25)),
            max_line_length=int(raw.get("max_line_length", DEFAULT_MAX_LINE_LENGTH)),
            checkpoint_waiting_state=bool(raw.get("checkpoint_waiting_state", True)),
            extra=extra,
        )

    def to_yaml_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.harness_id,
            "name": self.name,
            "tools": self.tools,
            "no_tools": self.no_tools,
            "thinking": self.thinking,
            "preload_context": self.preload_context,
            "max_turns": self.max_turns,
            "timeout_secs": self.timeout_secs,
            "system_prompt": self.system_prompt,
            "read_tolerance": self.read_tolerance,
            "max_line_length": self.max_line_length,
            "checkpoint_waiting_state": self.checkpoint_waiting_state,
        }
        data.update(self.extra)
        return data

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_yaml_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


@dataclass
class TaskExecutionOutcome:
    """Raw output produced by executing a harness on a task inside `workdir`."""

    final_text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_sec: float = 0.0
    turns: int = 1
    tool_calls: int = 0
    timed_out: bool = False
    execution_error: str | None = None
    # Per-loop waiting-state drift observations: list of dicts with
    # {"loop": int, "drift": float, "role": "wait"|"execute"|"hold"}
    loop_drifts: list[dict[str, Any]] = field(default_factory=list)
    # Optional custom cost override; if None, computed from FixedModelSpec rates.
    cost_usd: float | None = None


class TaskExecutor(Protocol):
    def __call__(
        self,
        task: dict[str, Any],
        workdir: Path,
        harness: HarnessConfig,
        model_spec: FixedModelSpec,
    ) -> TaskExecutionOutcome:
        ...


@dataclass(frozen=True)
class TaskEvalResult:
    task_id: str
    task_type: str
    split: str  # "visible" | "hidden"
    passed: bool
    trusted: bool
    failure_category: str | None
    sensors: list[SensorResult]
    drift: StateDriftResult
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float
    latency_sec: float
    turns: int
    tool_calls: int
    timed_out: bool
    execution_error: str | None = None

    def sensor_map(self) -> dict[str, SensorResult]:
        return {s.name: s for s in self.sensors}

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "split": self.split,
            "passed": self.passed,
            "trusted": self.trusted,
            "failure_category": self.failure_category,
            "sensors": [s.to_dict() for s in self.sensors],
            "drift": self.drift.to_dict(),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "latency_sec": self.latency_sec,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "timed_out": self.timed_out,
            "execution_error": self.execution_error,
        }


@dataclass(frozen=True)
class EvalSuiteReport:
    """Aggregate report always pairing score AND cost together with all failures counted."""

    split: str  # "visible" | "hidden"
    feedback_allowed: bool
    model_spec: FixedModelSpec
    harness_id: str
    harness_fingerprint: str
    tasks_total: int
    tasks_passed: int
    tasks_failed: int
    score: float
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    total_cost_usd: float
    cost_per_task_usd: float
    cost_per_solve_usd: float | None
    total_latency_sec: float
    max_rho: float
    drift_alarms: int
    failures_by_category: dict[str, int]
    task_results: list[TaskEvalResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "feedback_allowed": self.feedback_allowed,
            "model_spec": self.model_spec.to_dict(),
            "harness_id": self.harness_id,
            "harness_fingerprint": self.harness_fingerprint,
            "tasks_total": self.tasks_total,
            "tasks_passed": self.tasks_passed,
            "tasks_failed": self.tasks_failed,
            "score": self.score,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "cost_per_task_usd": self.cost_per_task_usd,
            "cost_per_solve_usd": self.cost_per_solve_usd,
            "total_latency_sec": self.total_latency_sec,
            "max_rho": self.max_rho,
            "drift_alarms": self.drift_alarms,
            "failures_by_category": dict(self.failures_by_category),
            "task_results": [r.to_dict() for r in self.task_results],
        }


def load_tasks_from_dir(folder: Path) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for p in sorted(folder.glob("*.json")):
        tasks.append(json.loads(p.read_text(encoding="utf-8")))
    return tasks


def compute_cost_usd(input_tokens: int, output_tokens: int, model_spec: FixedModelSpec) -> float:
    return round(
        input_tokens * model_spec.cost_per_million_input_usd / 1_000_000.0
        + output_tokens * model_spec.cost_per_million_output_usd / 1_000_000.0,
        6,
    )


def _classify_task_failure(
    *,
    timed_out: bool,
    execution_error: str | None,
    drift: StateDriftResult,
    sensors: list[SensorResult],
) -> str | None:
    if execution_error:
        return "execution_error"
    if timed_out:
        return "timeout"
    if drift.alarm:
        return "state_drift_rho"
    for s in sensors:
        if not s.passed:
            return f"sensor_{s.name}"
    return None


def evaluate_task(
    task: dict[str, Any],
    harness: HarnessConfig,
    model_spec: FixedModelSpec,
    executor: TaskExecutor,
    *,
    split: str = "visible",
) -> TaskEvalResult:
    """Evaluate a single task with independent sensors (compile, behaviour, style) + rho gate."""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"harness-eval-{task['id']}-") as tmp:
        workdir = Path(tmp) / "workspace"
        workdir.mkdir(parents=True)
        for rel_path, content in task.get("files", {}).items():
            fp = workdir / rel_path
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        try:
            outcome = executor(task, workdir, harness, model_spec)
        except Exception as exc:  # noqa: BLE001
            outcome = TaskExecutionOutcome(
                execution_error=f"{type(exc).__name__}: {exc}",
                latency_sec=round(time.monotonic() - t0, 4),
            )

        # Per-loop state-drift sensor: rho = waiting_state_drift / read_tolerance
        drift_sensor = StateDriftSensor(read_tolerance=harness.read_tolerance)
        for idx, sample in enumerate(outcome.loop_drifts, start=1):
            drift_sensor.record_loop(
                loop_index=int(sample.get("loop", idx)),
                waiting_state_drift=float(sample.get("drift", 0.0)),
                role=str(sample.get("role", "wait")),
            )
        drift_result = drift_sensor.finalize()

        # Fixed-order three-sensor pipeline: compile -> behaviour -> style (ALWAYS all three)
        sensors = run_sensors(
            workdir,
            task,
            final_text=outcome.final_text,
            max_line_len=harness.max_line_length,
        )
        assert tuple(s.name for s in sensors) == SENSOR_ORDER

    elapsed = outcome.latency_sec if outcome.latency_sec > 0 else round(time.monotonic() - t0, 4)
    total_tokens = outcome.input_tokens + outcome.output_tokens
    cost_usd = (
        round(outcome.cost_usd, 6)
        if outcome.cost_usd is not None
        else compute_cost_usd(outcome.input_tokens, outcome.output_tokens, model_spec)
    )

    # rho >= 1 fails the run BEFORE the answer is trusted
    trusted = drift_result.passed and not outcome.timed_out and outcome.execution_error is None
    sensors_all_passed = all(s.passed for s in sensors)
    passed = trusted and sensors_all_passed

    failure_category = None if passed else _classify_task_failure(
        timed_out=outcome.timed_out,
        execution_error=outcome.execution_error,
        drift=drift_result,
        sensors=sensors,
    )

    return TaskEvalResult(
        task_id=task["id"],
        task_type=task.get("task_type", "unknown"),
        split=split,
        passed=passed,
        trusted=trusted,
        failure_category=failure_category,
        sensors=sensors,
        drift=drift_result,
        input_tokens=outcome.input_tokens,
        output_tokens=outcome.output_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
        latency_sec=round(elapsed, 4),
        turns=outcome.turns,
        tool_calls=outcome.tool_calls,
        timed_out=outcome.timed_out,
        execution_error=outcome.execution_error,
    )


def evaluate_suite(
    tasks: list[dict[str, Any]],
    harness: HarnessConfig,
    model_spec: FixedModelSpec,
    executor: TaskExecutor,
    *,
    split: str = "visible",
    feedback_allowed: bool = True,
) -> EvalSuiteReport:
    """Evaluate a full task suite with fixed model, reporting score + cost + all failures."""
    if split not in ("visible", "hidden"):
        raise ValueError(f"split must be 'visible' or 'hidden', got {split!r}")
    if split == "hidden" and feedback_allowed:
        raise ValueError("Hidden task evaluations must never allow feedback into the dev/RSI loop.")
    if not tasks:
        raise ValueError("Cannot evaluate an empty task suite.")

    results = [
        evaluate_task(t, harness, model_spec, executor, split=split)
        for t in tasks
    ]

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    failed = total - passed
    score = round(passed / total, 4)

    total_in = sum(r.input_tokens for r in results)
    total_out = sum(r.output_tokens for r in results)
    total_tok = total_in + total_out
    total_cost = round(sum(r.cost_usd for r in results), 6)
    cost_per_task = round(total_cost / total, 6)
    cost_per_solve = round(total_cost / passed, 6) if passed > 0 else None
    total_latency = round(sum(r.latency_sec for r in results), 4)
    max_rho = round(max((r.drift.max_rho for r in results), default=0.0), 6)
    drift_alarms = sum(1 for r in results if r.drift.alarm)

    failures_by_cat: dict[str, int] = {}
    for r in results:
        if not r.passed:
            cat = r.failure_category or "unknown"
            failures_by_cat[cat] = failures_by_cat.get(cat, 0) + 1

    return EvalSuiteReport(
        split=split,
        feedback_allowed=feedback_allowed,
        model_spec=model_spec,
        harness_id=harness.harness_id,
        harness_fingerprint=harness.fingerprint(),
        tasks_total=total,
        tasks_passed=passed,
        tasks_failed=failed,
        score=score,
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_tokens=total_tok,
        total_cost_usd=total_cost,
        cost_per_task_usd=cost_per_task,
        cost_per_solve_usd=cost_per_solve,
        total_latency_sec=total_latency,
        max_rho=max_rho,
        drift_alarms=drift_alarms,
        failures_by_category=failures_by_cat,
        task_results=results,
    )


def assert_same_fixed_model(a: EvalSuiteReport, b: EvalSuiteReport) -> None:
    """Guard ensuring comparisons vary ONLY the harness, never the model."""
    if a.model_spec.fingerprint() != b.model_spec.fingerprint():
        raise ValueError(
            "Model mismatch between evaluations: harness evaluation requires a fixed model "
            f"({a.model_spec.fingerprint()} != {b.model_spec.fingerprint()})."
        )


def make_scripted_executor(
    handler: Callable[[dict[str, Any], Path, HarnessConfig, FixedModelSpec], TaskExecutionOutcome],
) -> TaskExecutor:
    """Wrap a plain callable as a TaskExecutor for deterministic testing and acceptance."""
    return handler
