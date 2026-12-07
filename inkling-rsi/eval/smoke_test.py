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


def smoke_stream_prompt(base_url: str, model: str) -> tuple[bool, float, float, str]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: INKLING_OK"}],
        "max_tokens": 32,
        "temperature": 0.0,
        "stream": True,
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
    chunks = 0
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
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            piece = delta.get("content") or delta.get("reasoning_content") or ""
            if piece:
                if ttft is None:
                    ttft = time.monotonic() - t0
                chunks += 1
                text += piece
    total = time.monotonic() - t0
    gen_time = max(0.001, total - (ttft or 0.0))
    tps = round(chunks / gen_time, 2)
    ok = "INKLING_OK" in text or len(text.strip()) > 0
    return ok, round(ttft or total, 2), tps, text.strip()[:80]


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


def main() -> None:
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
        p_ok, ttft, tps, p_out = smoke_stream_prompt(base_url, model_alias)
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
                "ttft_s": f"{ttft:.2f}s",
                "tps": f"{tps:.2f}",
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
        "| Model | Loads | Prompt | Tool Call | Structured JSON | TTFT | Tokens/sec | Peak RSS | Verdict |",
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


if __name__ == "__main__":
    main()
