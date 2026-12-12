"""Report latency distributions for a llama-server endpoint or LoRA training run."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

if __package__:
    from .smoke_test import stream_completion
else:
    from smoke_test import stream_completion


def percentiles(samples):
    values = sorted(samples)
    return {
        "n": len(values),
        **{f"p{p}": values[math.ceil(p * len(values) / 100) - 1] if values else None
           for p in (50, 95, 99)},
    }


def benchmark_inference(base_url, model, prompt, *, runs, warmup, max_tokens, cache_prompt):
    samples = []
    for index in range(warmup + runs):
        start = time.monotonic()
        _, ttft, tps = stream_completion(base_url, model, prompt, max_tokens=max_tokens, cache_prompt=cache_prompt)
        if ttft is None:
            raise ValueError("Inference returned no streamed tokens")
        if index >= warmup:
            samples.append({"ttft_sec": ttft, "tokens_per_sec": tps, "e2e_sec": time.monotonic() - start})
    return {
        "settings": {"base_url": base_url, "model": model, "prompt": prompt, "runs": runs, "warmup": warmup,
                     "max_tokens": max_tokens, "cache_prompt": cache_prompt},
        **{key: percentiles(row[key] for row in samples if row[key] is not None)
           for key in ("ttft_sec", "tokens_per_sec", "e2e_sec")},
        "samples": samples,
    }


def benchmark_training(metadata, *, warmup):
    steps = metadata.get("step_seconds")
    if (not isinstance(steps, list) or not 0 <= warmup < len(steps)
            or any(type(s) not in (int, float) or not math.isfinite(s) or s < 0 for s in steps)):
        raise ValueError("Expected finite training step timings and at least one step after warmup")
    return {
        "settings": {**{key: metadata.get(key) for key in
                       ("base_model", "base_revision", "harness", "device", "rank", "seed", "lr", "max_tokens")},
                     "warmup": warmup},
        "step_sec": percentiles(steps[warmup:]),
        "samples": steps[warmup:],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inference = commands.add_parser("inference")
    inference.add_argument("--base-url", default="http://127.0.0.1:8091", help="server root, without /v1")
    inference.add_argument("--model", default="inkling-2-mini")
    inference.add_argument("--prompt", required=True)
    inference.add_argument("--runs", type=int, default=100)
    inference.add_argument("--warmup", type=int, default=5)
    inference.add_argument("--max-tokens", type=int, default=64)
    inference.add_argument("--cache-prompt", action="store_true")
    training = commands.add_parser("training")
    training.add_argument("--metadata", type=Path, required=True)
    training.add_argument("--warmup", type=int, default=0)
    for command in (inference, training):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        if args.output.exists():
            raise ValueError("Use a new output path")
        if args.command == "inference":
            if args.runs < 1 or args.warmup < 0 or args.max_tokens < 1:
                raise ValueError("Use positive runs and max-tokens and nonnegative warmup")
            report = benchmark_inference(args.base_url.rstrip("/"), args.model, args.prompt, runs=args.runs,
                                         warmup=args.warmup, max_tokens=args.max_tokens, cache_prompt=args.cache_prompt)
        else:
            metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
            report = benchmark_training(metadata, warmup=args.warmup)
        with args.output.open("x", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2)
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
