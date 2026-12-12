#!/usr/bin/env python3
"""Single harness runner for H0 (freehand), H1 (Pi), and H2 (heavy).

Usage:
    python3 harness/runner.py --harness h0|h1|h2 --adapter on|off --task-json eval/tasks/t01.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def load_config() -> dict[str, Any]:
    with open(CONFIG_PATH, encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def set_lora_scale(base_url: str, adapter_on: bool) -> None:
    scale = 1.0 if adapter_on else 0.0
    req = urllib.request.Request(
        f"{base_url}/lora-adapters",
        data=json.dumps([{"id": 0, "scale": scale}]).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        resp.read()


def ensure_pi_models_json(agent_dir: Path, base_url: str, model_id: str, max_tokens: int = 1024) -> None:
    agent_dir.mkdir(parents=True, exist_ok=True)
    models_cfg = {
        "providers": {
            "local": {
                "baseUrl": f"{base_url}/v1",
                "api": "openai-completions",
                "apiKey": "local-only",
                "models": [
                    {
                        "id": model_id,
                        "name": model_id,
                        "reasoning": True,
                        "input": ["text"],
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        "contextWindow": 8192,
                        "maxTokens": max_tokens,
                    }
                ],
            }
        }
    }
    with open(agent_dir / "models.json", "w", encoding="utf-8") as fp:
        json.dump(models_cfg, fp, indent=2)


def build_project_map(workdir: Path) -> str:
    lines = ["Preloaded project map:"]
    for p in sorted(workdir.rglob("*")):
        if p.is_file() and ".git" not in p.parts:
            rel = p.relative_to(workdir)
            lines.append(f"- {rel} ({p.stat().st_size} bytes)")
    return "\n".join(lines)


def snapshot_files(workdir: Path) -> dict[str, bytes]:
    snap: dict[str, bytes] = {}
    for p in sorted(workdir.rglob("*")):
        if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts:
            snap[str(p.relative_to(workdir))] = p.read_bytes()
    return snap


def run_task(
    task: dict[str, Any],
    harness_id: str,
    adapter_on: bool,
    base_url: str | None = None,
    thinking_override: str | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    cfg = load_config()
    inf = cfg["inference"]
    base_url = base_url or f"http://{inf['host']}:{inf['port']}"
    model_id = cfg["models"]["inkling_2_mini"]["alias"]

    h_path = ROOT / cfg["harnesses"]["levels"][harness_id]
    with open(h_path, encoding="utf-8") as fp:
        h_cfg = yaml.safe_load(fp)

    adapter_started = time.monotonic()
    set_lora_scale(base_url, adapter_on)
    adapter_sec = time.monotonic() - adapter_started

    with tempfile.TemporaryDirectory(prefix=f"inkling-{task['id']}-{harness_id}-") as tmp:
        workdir = Path(tmp) / "workspace"
        workdir.mkdir(parents=True)
        for rel_path, content in task.get("files", {}).items():
            fp = workdir / rel_path
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        before_snap = snapshot_files(workdir)

        agent_dir = Path(tmp) / "pi-agent"
        max_tok = 256 if harness_id == "h0" else (768 if harness_id == "h1" else 1024)
        ensure_pi_models_json(agent_dir, base_url, model_id, max_tokens=max_tok)

        cmd = [
            "pi",
            "--provider", "local",
            "--model", model_id,
            "--agent-dir", str(agent_dir),
            "--mode", "json",
            "--no-session",
            "--offline",
            "--no-context-files",
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-themes",
            "--no-mcp",
            "--thinking", thinking_override or h_cfg.get("thinking", "off"),
        ]

        if h_cfg.get("no_tools") or not h_cfg.get("tools"):
            cmd.append("--no-tools")
        else:
            cmd.extend(["--tools", h_cfg["tools"]])

        sys_prompt = (h_cfg.get("system_prompt") or "").strip()
        if h_cfg.get("preload_context"):
            pmap = build_project_map(workdir)
            sys_prompt = f"{sys_prompt}\n\n{pmap}".strip()
        if sys_prompt:
            cmd.extend(["--system-prompt", sys_prompt])

        cmd.extend(["-p", task["prompt"]])

        env = os.environ.copy()
        env["PI_OFFLINE"] = "1"
        env["PI_SKIP_VERSION_CHECK"] = "1"

        t0 = time.monotonic()
        timed_out = False
        exit_code = None
        lines = []
        startup_sec = None
        with subprocess.Popen(
            cmd, cwd=str(workdir), env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, errors="replace", start_new_session=True,
        ) as proc:
            def read_events():
                nonlocal startup_sec
                for line in proc.stdout:
                    if startup_sec is None and line.lstrip().startswith("{"):
                        startup_sec = time.monotonic() - t0
                    lines.append(line)

            reader = threading.Thread(target=read_events)
            reader.start()
            try:
                exit_code = proc.wait(timeout=int(h_cfg.get("timeout_secs", 120)))
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                reader.join()
        elapsed_s = time.monotonic() - t0

        tool_calls = 0
        turns = 0
        input_tokens = 0
        output_tokens = 0
        final_text = ""
        for raw_line in lines:
            raw_line = raw_line.strip()
            if not raw_line.startswith("{"):
                continue
            try:
                ev = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            etype = ev.get("type")
            if etype == "tool_execution_start":
                tool_calls += 1
            elif etype == "turn_end":
                turns += 1
            elif etype == "message_end":
                msg = ev.get("message") or {}
                if msg.get("role") == "assistant":
                    usage = msg.get("usage") or {}
                    input_tokens += int(usage.get("input", 0) or 0)
                    output_tokens += int(usage.get("output", 0) or 0)
                    content = msg.get("content") or []
                    if isinstance(content, list):
                        texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
                        if texts:
                            final_text = "\n".join(texts).strip()
                    elif isinstance(content, str):
                        final_text = content.strip()

        verify_started = time.monotonic()
        # Run task check (verification)
        passed = False
        verify_detail = ""
        check_type = task.get("check_type", "command")
        if check_type == "command":
            try:
                vp = subprocess.run(
                    task["verify_cmd"],
                    shell=True,
                    cwd=str(workdir),
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                passed = vp.returncode == 0
                verify_detail = (vp.stdout + vp.stderr).strip()[:200]
            except Exception as e:
                passed = False
                verify_detail = str(e)
        elif check_type == "exact_answer":
            expected = str(task["expected_answer"]).strip()
            # Check final_text or answer.txt if created
            ans_file = workdir / "answer.txt"
            candidate = final_text
            if ans_file.exists():
                candidate = candidate + "\n" + ans_file.read_text(encoding="utf-8")
            passed = expected in candidate
            verify_detail = f"expected={expected!r} found={passed}"

        passed = passed and not timed_out and exit_code == 0
        verification_sec = time.monotonic() - verify_started

        after_snap = snapshot_files(workdir)
        changed = sorted(
            k for k in set(before_snap) | set(after_snap)
            if before_snap.get(k) != after_snap.get(k)
        )

        total_tokens = input_tokens + output_tokens
        cost_usd = (
            input_tokens * float(inf.get("cost_per_million_input_tokens_usd", 0.0)) / 1e6
            + output_tokens * float(inf.get("cost_per_million_output_tokens_usd", 0.0)) / 1e6
        )

        return {
            "task_id": task["id"],
            "task_type": task["task_type"],
            "model": "Inkling-2-Mini",
            "harness": harness_id,
            "adapter": "on" if adapter_on else "off",
            "passed": passed,
            "timed_out": timed_out,
            "exit_code": exit_code,
            "time_min": round(elapsed_s / 60.0, 4),
            "time_sec": round(elapsed_s, 2),
            "adapter_switch_sec": round(adapter_sec, 4),
            "pi_startup_sec": round(startup_sec, 4) if startup_sec is not None else None,
            "verification_sec": round(verification_sec, 4),
            "end_to_end_sec": round(time.monotonic() - started, 4),
            "tool_calls": tool_calls,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cost_usd": round(cost_usd, 6),
            "steps_to_pass": turns if passed else -1,
            "turns": turns,
            "files_changed": ";".join(changed) if changed else "none",
            "files_changed_count": len(changed),
            "verify_detail": verify_detail,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Single harness runner (H0/H1/H2)")
    ap.add_argument("--harness", choices=["h0", "h1", "h2"], required=True)
    ap.add_argument("--adapter", choices=["on", "off"], default="off")
    ap.add_argument("--task-json", required=True)
    ap.add_argument("--base-url", default=None)
    args = ap.parse_args()

    with open(args.task_json, encoding="utf-8") as fp:
        task = json.load(fp)
    res = run_task(task, args.harness, args.adapter == "on", base_url=args.base_url)
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
