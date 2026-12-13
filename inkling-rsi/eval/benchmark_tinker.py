"""Compare streamed Inkling latency through Tinker's Anthropic Messages API."""

import argparse
import json
import os
import time
from pathlib import Path

if __package__:
    from .benchmark import percentiles
else:
    from benchmark import percentiles

MESSAGES_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/anthropic/api/v1/messages"
MODEL = "thinkingmachines/Inkling-2-Small"
PROMPT = "List the integers from 1 to 16, separated by commas. Output only the list."


def stream_sample(post, headers, model, prompt, max_tokens):
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "output_config": {"effort": "low"}, "messages": [{"role": "user", "content": prompt}]}
    started = time.monotonic()
    first = first_text = tokens = stop_reason = None
    text = []
    stopped = False
    with post(MESSAGES_URL, json=body, headers=headers, stream=True, timeout=45) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b"data:"):
                continue
            event = json.loads(line[5:])
            kind = event["type"]
            if kind == "error":
                raise ValueError("Tinker returned a stream error")
            if kind == "content_block_delta":
                delta = event["delta"]
                if delta.get("text") or delta.get("thinking"):
                    now = time.monotonic()
                    if first is None:
                        first = now
                    if delta.get("text"):
                        if first_text is None:
                            first_text = now
                        text.append(delta["text"])
            elif kind == "message_delta":
                tokens = event.get("usage", {}).get("output_tokens", tokens)
                stop_reason = event.get("delta", {}).get("stop_reason") or stop_reason
            elif kind == "message_stop":
                stopped = True
    finished = time.monotonic()
    answer = "".join(text).strip()
    if not stopped or first_text is None or not answer or stop_reason == "max_tokens":
        raise ValueError("Tinker returned an incomplete or empty response")
    elapsed = finished - started
    return {"ttft_sec": first - started, "text_ttft_sec": first_text - started, "e2e_sec": elapsed,
            "effective_tokens_per_sec": tokens / elapsed if tokens is not None and elapsed > 0 else None,
            "output_tokens": tokens, "text": answer}


def paired_benchmark(post, session, headers, *, model, candidate_model, prompt, runs, warmup, max_tokens,
                     candidate_post=None):
    variants = ({"base": (session.post, model), "adapter": (candidate_post or session.post, candidate_model)}
                if candidate_model else {"new_connection": (post, model), "reused_connection": (session.post, model)})
    rows = {name: [] for name in variants}
    for i in range(warmup + runs):
        order = list(variants)
        if i % 2:
            order.reverse()
        for name in order:
            transport, target = variants[name]
            sample = stream_sample(transport, headers, target, prompt, max_tokens)
            if i >= warmup:
                rows[name].append(sample)
    return {
        "settings": {"model": model, "compares_adapter": bool(candidate_model), "prompt": prompt, "runs": runs,
                     "warmup": warmup, "max_tokens": max_tokens, "effort": "low"},
        "variants": {
            name: {**{metric: percentiles(row[metric] for row in samples if row[metric] is not None)
                      for metric in ("ttft_sec", "text_ttft_sec", "e2e_sec", "effective_tokens_per_sec")},
                   "samples": samples}
            for name, samples in rows.items()
        },
    }


def main():
    import requests

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--candidate-model", help="sampler checkpoint for a base-versus-adapter comparison")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    key = os.getenv("TINKER_API_KEY")
    if not key or args.runs < 1 or args.warmup < 0 or args.max_tokens < 1 or args.output.exists():
        parser.error("Set TINKER_API_KEY, use valid sample bounds and provide a new output path")
    headers = {"anthropic-version": "2023-06-01", "x-api-key": key}
    with requests.Session() as session:
        report = paired_benchmark(requests.post, session, headers, model=args.model, candidate_model=args.candidate_model,
                                  prompt=args.prompt, runs=args.runs, warmup=args.warmup, max_tokens=args.max_tokens)
    with args.output.open("x", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)


if __name__ == "__main__":
    main()
