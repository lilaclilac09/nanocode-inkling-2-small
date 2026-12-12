#!/usr/bin/env python3
"""Step 1 — Core models and inference smoke test.

Tests each available model on:
  1. One plain prompt (measures TTFT & tokens/sec via SSE streaming)
  2. One OpenAI-format tool call
  3. One structured JSON output
Records peak RSS memory of llama-server and writes results/inference_smoke.md.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def get_llama_rss_gb() -> float:
    try:
        out = subprocess.check_output(
            "ps -eo rss,comm | awk '$2==\"llama-server\"{sum+=$1} END{print sum+0}'",
            shell=True,
            text=True,
        ).strip()
        kb = float(out or 0)
        return round(kb / (1024 * 1024), 2)
    except Exception:
        return 0.0


def set_lora(base_url: str, on: bool) -> None:
    req = urllib.request.Request(
        f"{base_url}/lora-adapters",
        data=json.dumps([{"id": 0, "scale": 1.0 if on else 0.0}]).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        r.read()


def stream_completion(base_url: str, model: str, prompt: str, *, max_tokens: int, cache_prompt: bool):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": cache_prompt,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft = None
    last_token_at = None
    tokens = None
    server_tps = None
    text = ""
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if "error" in obj:
                raise ValueError(f"Inference stream error: {obj['error']}")
            if obj.get("usage"):
                tokens = obj["usage"].get("completion_tokens")
            if obj.get("timings"):
                server_tps = obj["timings"].get("predicted_per_second")
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            content = delta.get("content") or ""
            if content or delta.get("reasoning_content"):
                last_token_at = time.monotonic()
                if ttft is None:
                    ttft = last_token_at - t0
                text += content
    decode_sec = last_token_at - t0 - ttft if last_token_at is not None else 0
    tps = server_tps
    if tps is None and tokens and tokens > 1 and decode_sec > 0:
        tps = (tokens - 1) / decode_sec
    return text.strip(), ttft, tps


def smoke_stream_prompt(base_url: str, model: str, *, cache_prompt: bool) -> tuple[bool, float | None, float | None, str]:
    text, ttft, tps = stream_completion(
        base_url, model, "Reply with exactly: INKLING_OK", max_tokens=32, cache_prompt=cache_prompt,
    )
    return text == "INKLING_OK", ttft, tps, text[:80]


def smoke_tool_call(base_url: str, model: str) -> tuple[bool, str]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Call get_time for UTC."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_time",
                    "description": "Return current time in a timezone",
                    "parameters": {
                        "type": "object",
                        "properties": {"tz": {"type": "string"}},
                        "required": ["tz"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "max_tokens": 128,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        obj = json.loads(resp.read().decode())
    msg = obj["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    ok = len(tcs) > 0 and tcs[0]["function"]["name"] == "get_time"
    return ok, json.dumps(tcs)[:120] if tcs else str(msg.get("content", ""))[:120]


def smoke_json_output(base_url: str, model: str) -> tuple[bool, str]:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": 'Return ONLY valid JSON with keys "status" ("ok") and "count" (3). No markdown, no extra text.',
            }
        ],
        "max_tokens": 256,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        obj = json.loads(resp.read().decode())
    content = (obj["choices"][0]["message"].get("content") or "").strip()
    cleaned = content.strip("`").strip()
    if cleaned.startswith("json"):
        cleaned = cleaned[4:].strip()
    try:
        parsed = json.loads(cleaned)
        ok = isinstance(parsed, dict) and parsed.get("status") == "ok" and parsed.get("count") == 3
    except Exception:
        ok = False
    return ok, cleaned[:120]


def run_checks() -> bool:
    with open(ROOT / "config.yaml", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)
    inf = cfg["inference"]
    base_url = f"http://{inf['host']}:{inf['port']}"
    model_alias = cfg["models"]["inkling_2_mini"]["alias"]

    rows = []
    for label, adapter_on in [
        ("Inkling 2 Mini (base, IQ4_NL)", False),
        ("Inkling 2 Mini + Pi adapter (F16 LoRA)", True),
    ]:
        set_lora(base_url, adapter_on)
        p_ok, cold_ttft, _, p_out = smoke_stream_prompt(base_url, model_alias, cache_prompt=False)
        smoke_stream_prompt(base_url, model_alias, cache_prompt=True)
        warm_ok, warm_ttft, tps, warm_out = smoke_stream_prompt(base_url, model_alias, cache_prompt=True)
        if not warm_ok:
            p_ok, p_out = False, warm_out
        t_ok, t_out = smoke_tool_call(base_url, model_alias)
        j_ok, j_out = smoke_json_output(base_url, model_alias)
        rss_gb = get_llama_rss_gb()
        status = "PASS" if (p_ok and t_ok and j_ok) else "FAILED"
        rows.append(
            {
                "model": label,
                "loads": "yes",
                "prompt": "PASS" if p_ok else f"FAIL ({p_out})",
                "tool_call": "PASS" if t_ok else f"FAIL ({t_out})",
                "json_out": "PASS" if j_ok else f"FAIL ({j_out})",
                "ttft_s": " / ".join(f"{t:.3f}s" if t is not None else "n/a" for t in (cold_ttft, warm_ttft)),
                "tps": f"{tps:.2f}" if tps is not None else "n/a",
                "peak_mem_gb": f"{rss_gb:.2f} GB",
                "status": status,
            }
        )

    rows.append(
        {
            "model": "Inkling 2 Small (thinkingmachines/Inkling-2-Small)",
            "loads": "no (BLOCKED)",
            "prompt": "BLOCKED",
            "tool_call": "BLOCKED",
            "json_out": "BLOCKED",
            "ttft_s": "—",
            "tps": "—",
            "peak_mem_gb": "—",
            "status": "BLOCKED: 594 GB BF16 / 178 GB smallest GGUF exceeds VM 31 GB RAM & 104 GB free disk",
        }
    )
    rows.append(
        {
            "model": "Reference Upper-Bound Model",
            "loads": "no (BLOCKED)",
            "prompt": "BLOCKED",
            "tool_call": "BLOCKED",
            "json_out": "BLOCKED",
            "ttft_s": "—",
            "tps": "—",
            "peak_mem_gb": "—",
            "status": "BLOCKED: no API key or pre-installed large model in environment; downloading new large model disallowed",
        }
    )

    md = [
        "# Step 1 — Inference Smoke Test Results",
        "",
        f"Engine: `llama.cpp` `{inf['engine_tag']}` (`{inf['engine_commit'][:12]}`) on CPU (8 vCPU, 31 GB RAM, no GPU).",
        f"Base GGUF: `{cfg['models']['inkling_2_mini']['hf_gguf_repo']}` / `{cfg['models']['inkling_2_mini']['gguf_file']}` (`{cfg['models']['inkling_2_mini']['hf_gguf_revision'][:12]}`).",
        f"Pi Adapter: `{cfg['adapters']['pi_adapted']['hf_gguf_repo']}` / `{cfg['adapters']['pi_adapted']['gguf_file']}` (`{cfg['adapters']['pi_adapted']['hf_gguf_revision'][:12]}`).",
        "",
        "| Model | Loads | Prompt | Tool Call | Structured JSON | TTFT (cold / warm) | Decode tok/s | Peak RSS | Verdict |",
        "|---|---|---|---|---|---:|---:|---:|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['model']} | {r['loads']} | {r['prompt']} | {r['tool_call']} | {r['json_out']} | "
            f"{r['ttft_s']} | {r['tps']} | {r['peak_mem_gb']} | {r['status']} |"
        )
    md.append("")
    out = ROOT / "results" / "inference_smoke.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    for r in rows:
        print(f"  {r['model']}: {r['status']} (TTFT={r['ttft_s']}, tok/s={r['tps']}, RSS={r['peak_mem_gb']})")
    return all(r["status"] == "PASS" for r in rows if r["loads"] == "yes")


def main() -> int:
    try:
        if run_checks():
            return 0
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        print(f"Inference smoke failed: {exc}. Check llama-server health and its model/adapter configuration.", file=sys.stderr)
        return 1
    print("Inference smoke failed; inspect results/inference_smoke.md for failing checks.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
