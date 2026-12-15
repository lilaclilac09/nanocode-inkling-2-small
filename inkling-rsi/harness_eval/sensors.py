"""Layer 1 sensors (compile, behaviour, style) and per-loop state-drift sensor (rho).

All three output sensors ALWAYS run in exact order:
    1. compile
    2. behaviour
    3. style

Each sensor returns pass/fail with concrete numeric metrics and an actionable fix
message on failure.

The per-loop state-drift sensor implements the read-tolerance gate from
arXiv:2612.15632 ("When Do Two Hops Suffice?"):
    rho = waiting_state_drift / read_tolerance
When rho >= 1.0 on any loop step, the drift alarm fires and fails the run BEFORE
the answer is trusted, even if the output sensors pass.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import py_compile
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

SENSOR_ORDER: tuple[str, str, str] = ("compile", "behaviour", "style")
DEFAULT_MAX_LINE_LENGTH = 100


@dataclass(frozen=True)
class SensorResult:
    name: str
    passed: bool
    metrics: dict[str, Any]
    details: str
    fix: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _iter_workspace_files(workdir: Path, suffix: str) -> list[Path]:
    out: list[Path] = []
    for p in sorted(workdir.rglob(f"*{suffix}")):
        if not p.is_file():
            continue
        if any(part in (".git", "__pycache__", ".venv", "node_modules") for part in p.parts):
            continue
        out.append(p)
    return out


def run_compile_sensor(workdir: Path) -> SensorResult:
    """Sensor 1: syntax/compile verification for Python and JSON files in workspace."""
    py_files = _iter_workspace_files(workdir, ".py")
    json_files = _iter_workspace_files(workdir, ".json")
    errors: list[dict[str, Any]] = []

    for pf in py_files:
        rel = str(pf.relative_to(workdir))
        try:
            source = pf.read_text(encoding="utf-8")
            ast.parse(source, filename=rel)
            py_compile.compile(str(pf), doraise=True)
        except (SyntaxError, py_compile.PyCompileError) as exc:
            lineno = getattr(exc, "lineno", None)
            if isinstance(exc, py_compile.PyCompileError) and hasattr(exc, "exc_value"):
                lineno = getattr(exc.exc_value, "lineno", lineno)
            errors.append({"file": rel, "line": lineno, "error": str(exc).strip()})

    for jf in json_files:
        rel = str(jf.relative_to(workdir))
        try:
            json.loads(jf.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append({"file": rel, "line": exc.lineno, "error": exc.msg})

    files_checked = len(py_files) + len(json_files)
    passed = len(errors) == 0
    metrics = {
        "files_checked": files_checked,
        "python_files": len(py_files),
        "json_files": len(json_files),
        "syntax_errors": len(errors),
    }
    if passed:
        return SensorResult(
            name="compile",
            passed=True,
            metrics=metrics,
            details=f"Compiled {files_checked} file(s) with 0 syntax errors.",
            fix="",
        )

    first = errors[0]
    loc = f"{first['file']}:{first['line']}" if first.get("line") else first["file"]
    return SensorResult(
        name="compile",
        passed=False,
        metrics=metrics,
        details=f"{len(errors)} syntax/compile error(s) across {files_checked} file(s); first at {loc}: {first['error']}",
        fix=f"Fix syntax error in {loc} ({first['error']}) and re-run compile check.",
    )


def _parse_test_counts(output: str) -> tuple[int, int]:
    """Extract (tests_run, tests_failed) from unittest or pytest output when available."""
    m = re.search(r"Ran\s+(\d+)\s+test", output)
    if m:
        total = int(m.group(1))
        failed = 0
        fm = re.search(r"failures=(\d+)", output)
        em = re.search(r"errors=(\d+)", output)
        if fm:
            failed += int(fm.group(1))
        if em:
            failed += int(em.group(1))
        if failed == 0 and "FAILED" in output:
            failed = 1
        return total, failed

    pm_pass = re.search(r"(\d+)\s+passed", output)
    pm_fail = re.search(r"(\d+)\s+failed", output)
    pm_err = re.search(r"(\d+)\s+error", output)
    if pm_pass or pm_fail or pm_err:
        p = int(pm_pass.group(1)) if pm_pass else 0
        f = int(pm_fail.group(1)) if pm_fail else 0
        e = int(pm_err.group(1)) if pm_err else 0
        return p + f + e, f + e

    return 0, 0


def run_behaviour_sensor(
    workdir: Path,
    task: dict[str, Any],
    final_text: str = "",
    timeout_sec: int = 15,
) -> SensorResult:
    """Sensor 2: independent behavioural verification of the task's acceptance check."""
    t0 = time.monotonic()
    check_type = task.get("check_type", "command")

    if check_type == "command":
        verify_cmd = task["verify_cmd"]
        try:
            proc = subprocess.run(
                verify_cmd,
                shell=True,
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            elapsed = round(time.monotonic() - t0, 4)
            combined = (proc.stdout + "\n" + proc.stderr).strip()
            tests_run, tests_failed = _parse_test_counts(combined)
            passed = proc.returncode == 0
            if not passed and tests_run > 0 and tests_failed == 0:
                tests_failed = 1
            metrics = {
                "exit_code": proc.returncode,
                "tests_run": tests_run,
                "tests_failed": tests_failed,
                "duration_sec": elapsed,
            }
            if passed:
                return SensorResult(
                    name="behaviour",
                    passed=True,
                    metrics=metrics,
                    details=f"verify_cmd exited 0 (tests_run={tests_run}, tests_failed=0, {elapsed}s).",
                    fix="",
                )
            excerpt = combined.splitlines()[-1] if combined else f"exit code {proc.returncode}"
            return SensorResult(
                name="behaviour",
                passed=False,
                metrics=metrics,
                details=f"verify_cmd failed with exit_code={proc.returncode} (tests_run={tests_run}, tests_failed={tests_failed}): {excerpt[:180]}",
                fix=f"Run `{verify_cmd}` in workspace, inspect failing assertion ({excerpt[:120]}), and repair implementation.",
            )
        except subprocess.TimeoutExpired:
            elapsed = round(time.monotonic() - t0, 4)
            return SensorResult(
                name="behaviour",
                passed=False,
                metrics={"exit_code": -1, "tests_run": 0, "tests_failed": 1, "duration_sec": elapsed},
                details=f"verify_cmd timed out after {timeout_sec}s.",
                fix=f"Eliminate infinite loop or slow path so `{verify_cmd}` completes within {timeout_sec}s.",
            )

    if check_type == "exact_answer":
        expected = str(task["expected_answer"]).strip()
        candidate = final_text or ""
        ans_file = workdir / "answer.txt"
        if ans_file.exists():
            candidate = (candidate + "\n" + ans_file.read_text(encoding="utf-8")).strip()
        passed = expected in candidate
        elapsed = round(time.monotonic() - t0, 4)
        metrics = {
            "expected_len": len(expected),
            "candidate_len": len(candidate),
            "matched": 1 if passed else 0,
            "duration_sec": elapsed,
        }
        if passed:
            return SensorResult(
                name="behaviour",
                passed=True,
                metrics=metrics,
                details=f"Expected answer {expected!r} matched.",
                fix="",
            )
        return SensorResult(
            name="behaviour",
            passed=False,
            metrics=metrics,
            details=f"Expected answer {expected!r} not found in output (len={len(candidate)}).",
            fix=f"Produce exact answer {expected!r} in final response or answer.txt.",
        )

    return SensorResult(
        name="behaviour",
        passed=False,
        metrics={"exit_code": -1, "tests_run": 0, "tests_failed": 1, "duration_sec": 0.0},
        details=f"Unsupported check_type: {check_type!r}",
        fix="Configure task check_type as 'command' or 'exact_answer'.",
    )


def _check_python_style(path: Path, rel: str, max_line_len: int) -> tuple[list[dict[str, Any]], int]:
    """Deterministic stdlib style checks: line length, trailing whitespace, tabs, bare except, unused imports."""
    violations: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    longest = 0

    for idx, line in enumerate(lines, start=1):
        line_len = len(line)
        if line_len > longest:
            longest = line_len
        if line_len > max_line_len:
            violations.append({
                "file": rel,
                "line": idx,
                "rule": "E501",
                "message": f"line length {line_len} > {max_line_len}",
            })
        if line.endswith(" ") or line.endswith("\t"):
            violations.append({
                "file": rel,
                "line": idx,
                "rule": "W291",
                "message": "trailing whitespace",
            })
        if "\t" in line:
            violations.append({
                "file": rel,
                "line": idx,
                "rule": "W191",
                "message": "tab character used for indentation",
            })

    if text and not text.endswith("\n"):
        violations.append({
            "file": rel,
            "line": len(lines),
            "rule": "W292",
            "message": "no newline at end of file",
        })

    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError:
        # Compile sensor already reports syntax errors; keep style sensor non-crashing.
        return violations, longest

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            violations.append({
                "file": rel,
                "line": node.lineno,
                "rule": "E722",
                "message": "bare except clause",
            })

    # Detect simple top-level unused imports
    imported: list[tuple[str, int]] = []
    used_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                local_name = alias.asname or alias.name.split(".")[0]
                imported.append((local_name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            if node.module == "__future__":
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                imported.append((local_name, node.lineno))

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            used_names.add(node.id)

    for name, lineno in imported:
        if name not in used_names:
            violations.append({
                "file": rel,
                "line": lineno,
                "rule": "F401",
                "message": f"unused import '{name}'",
            })

    return violations, longest


def run_style_sensor(
    workdir: Path,
    max_line_len: int = DEFAULT_MAX_LINE_LENGTH,
) -> SensorResult:
    """Sensor 3: deterministic style verification across workspace Python files."""
    py_files = _iter_workspace_files(workdir, ".py")
    violations: list[dict[str, Any]] = []
    max_observed = 0

    for pf in py_files:
        rel = str(pf.relative_to(workdir))
        file_violations, longest = _check_python_style(pf, rel, max_line_len=max_line_len)
        violations.extend(file_violations)
        if longest > max_observed:
            max_observed = longest

    passed = len(violations) == 0
    by_rule: dict[str, int] = {}
    for v in violations:
        by_rule[v["rule"]] = by_rule.get(v["rule"], 0) + 1

    metrics = {
        "files_checked": len(py_files),
        "violations": len(violations),
        "max_line_len": max_observed,
        "line_len_limit": max_line_len,
        "by_rule": by_rule,
    }
    if passed:
        return SensorResult(
            name="style",
            passed=True,
            metrics=metrics,
            details=f"Checked {len(py_files)} Python file(s) with 0 style violations (max_line_len={max_observed}).",
            fix="",
        )

    first = violations[0]
    return SensorResult(
        name="style",
        passed=False,
        metrics=metrics,
        details=(
            f"{len(violations)} style violation(s) across {len(py_files)} file(s); "
            f"first at {first['file']}:{first['line']} [{first['rule']}] {first['message']}."
        ),
        fix=(
            f"Resolve {len(violations)} style violation(s) starting at "
            f"{first['file']}:{first['line']} ({first['rule']}: {first['message']})."
        ),
    )


def run_sensors(
    workdir: Path,
    task: dict[str, Any],
    final_text: str = "",
    *,
    max_line_len: int = DEFAULT_MAX_LINE_LENGTH,
    behaviour_timeout_sec: int = 15,
) -> list[SensorResult]:
    """Run all three sensors ALWAYS in exact order: compile -> behaviour -> style."""
    results = [
        run_compile_sensor(workdir),
        run_behaviour_sensor(workdir, task, final_text=final_text, timeout_sec=behaviour_timeout_sec),
        run_style_sensor(workdir, max_line_len=max_line_len),
    ]
    assert tuple(r.name for r in results) == SENSOR_ORDER
    return results


# ---------------------------------------------------------------------------
# Per-loop State-Drift Sensor (arXiv:2612.15632 "When Do Two Hops Suffice?")
# ---------------------------------------------------------------------------

def compute_rho(waiting_state_drift: float, read_tolerance: float) -> float:
    """Compute rho = waiting_state_drift / read_tolerance.

    rho < 1.0: waiting state remains inside the single-step read tolerance basin.
    rho >= 1.0: drift exceeds read tolerance; the run must fail before the answer is trusted.
    """
    if read_tolerance <= 0.0:
        raise ValueError(f"read_tolerance must be > 0, got {read_tolerance}")
    if waiting_state_drift < 0.0:
        raise ValueError(f"waiting_state_drift must be >= 0, got {waiting_state_drift}")
    return waiting_state_drift / read_tolerance


def _vector_drift(anchor: Sequence[float], current: Sequence[float]) -> float:
    if len(anchor) != len(current):
        raise ValueError(f"Vector length mismatch: {len(anchor)} != {len(current)}")
    if not anchor:
        return 0.0
    sq = sum((float(a) - float(b)) ** 2 for a, b in zip(anchor, current))
    return math.sqrt(sq / len(anchor))


def _mapping_drift(anchor: dict[str, Any], current: dict[str, Any]) -> float:
    """Normalized drift across waiting-state keys (wait/hold slots)."""
    if not anchor:
        return 0.0
    drifted = 0.0
    for key, expected in anchor.items():
        if key not in current:
            drifted += 1.0
            continue
        actual = current[key]
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            scale = max(abs(float(expected)), 1.0)
            drifted += min(1.0, abs(float(actual) - float(expected)) / scale)
        elif actual != expected:
            drifted += 1.0
    return drifted / len(anchor)


def measure_waiting_drift(anchor_state: Any, current_state: Any) -> float:
    """Measure waiting-state drift between clean anchor and current loop state.

    Supports:
      - float/int scalar pre-computed drift
      - Sequence[float] continuous representation vectors (RMS L2 distance)
      - dict[str, Any] symbolic waiting-state slots (normalized slot drift in [0, 1])
    """
    if isinstance(current_state, (int, float)) and anchor_state is None:
        return max(0.0, float(current_state))
    if isinstance(anchor_state, dict) and isinstance(current_state, dict):
        return _mapping_drift(anchor_state, current_state)
    if (
        isinstance(anchor_state, (list, tuple))
        and isinstance(current_state, (list, tuple))
    ):
        return _vector_drift(anchor_state, current_state)
    return 0.0 if anchor_state == current_state else 1.0


def snapshot_waiting_files(workdir: Path, waiting_files: Sequence[str]) -> dict[str, str]:
    """Hash unexecuted/waiting workspace files to detect silent drift across loops."""
    snap: dict[str, str] = {}
    for rel in waiting_files:
        fp = workdir / rel
        if fp.exists() and fp.is_file():
            snap[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()
        else:
            snap[rel] = "<missing>"
    return snap


@dataclass(frozen=True)
class DriftLoopSample:
    loop_index: int
    role: str  # "wait" | "execute" | "hold"
    waiting_state_drift: float
    read_tolerance: float
    rho: float
    alarm: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StateDriftResult:
    passed: bool
    alarm: bool
    read_tolerance: float
    max_drift: float
    max_rho: float
    alarm_loop: int | None
    samples: list[DriftLoopSample] = field(default_factory=list)
    details: str = ""
    fix: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "alarm": self.alarm,
            "read_tolerance": self.read_tolerance,
            "max_drift": self.max_drift,
            "max_rho": self.max_rho,
            "alarm_loop": self.alarm_loop,
            "samples": [s.to_dict() for s in self.samples],
            "details": self.details,
            "fix": self.fix,
        }


class StateDriftSensor:
    """Per-loop waiting-state drift sensor enforcing rho < 1.0 before trusting output."""

    def __init__(self, read_tolerance: float = 0.25, anchor_state: Any = None) -> None:
        if read_tolerance <= 0.0:
            raise ValueError(f"read_tolerance must be > 0, got {read_tolerance}")
        self.read_tolerance = float(read_tolerance)
        self.anchor_state = anchor_state
        self._samples: list[DriftLoopSample] = []

    def record_loop(
        self,
        loop_index: int,
        *,
        current_state: Any = None,
        waiting_state_drift: float | None = None,
        role: str = "wait",
    ) -> DriftLoopSample:
        if waiting_state_drift is None:
            drift = measure_waiting_drift(self.anchor_state, current_state)
        else:
            drift = float(waiting_state_drift)
        rho = compute_rho(drift, self.read_tolerance)
        alarm = rho >= 1.0
        sample = DriftLoopSample(
            loop_index=loop_index,
            role=role,
            waiting_state_drift=round(drift, 6),
            read_tolerance=round(self.read_tolerance, 6),
            rho=round(rho, 6),
            alarm=alarm,
        )
        self._samples.append(sample)
        return sample

    def finalize(self) -> StateDriftResult:
        if not self._samples:
            return StateDriftResult(
                passed=True,
                alarm=False,
                read_tolerance=round(self.read_tolerance, 6),
                max_drift=0.0,
                max_rho=0.0,
                alarm_loop=None,
                samples=[],
                details=f"0 loop samples recorded; max_rho=0.0 < 1.0 (read_tolerance={self.read_tolerance}).",
                fix="",
            )

        max_sample = max(self._samples, key=lambda s: s.rho)
        first_alarm = next((s for s in self._samples if s.alarm), None)
        alarm = first_alarm is not None
        passed = not alarm

        if passed:
            return StateDriftResult(
                passed=True,
                alarm=False,
                read_tolerance=round(self.read_tolerance, 6),
                max_drift=max_sample.waiting_state_drift,
                max_rho=max_sample.rho,
                alarm_loop=None,
                samples=list(self._samples),
                details=(
                    f"State drift within read tolerance across {len(self._samples)} loop(s): "
                    f"max_drift={max_sample.waiting_state_drift}, max_rho={max_sample.rho} < 1.0."
                ),
                fix="",
            )

        return StateDriftResult(
            passed=False,
            alarm=True,
            read_tolerance=round(self.read_tolerance, 6),
            max_drift=max_sample.waiting_state_drift,
            max_rho=max_sample.rho,
            alarm_loop=first_alarm.loop_index,
            samples=list(self._samples),
            details=(
                f"STATE DRIFT ALARM at loop {first_alarm.loop_index}: "
                f"waiting_state_drift={first_alarm.waiting_state_drift} / "
                f"read_tolerance={first_alarm.read_tolerance} -> rho={first_alarm.rho} >= 1.0 "
                f"(max_rho={max_sample.rho}). Run failed before trusting answer."
            ),
            fix=(
                "Tighten harness waiting-state preservation (pin untouched context/files, "
                "checkpoint wait/hold state per loop, or shorten unverified loop depth) until rho < 1.0."
            ),
        )
