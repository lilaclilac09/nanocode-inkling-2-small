"""Run verifier-filtered text harness LoRA and held-out evaluation on Tinker."""

import argparse
import json
import math
import os
import time
from pathlib import Path

from train_adapter import compare_adapters, harness_prompt, load_tasks, training_rows, verifier_for

BASE = "thinkingmachines/Inkling-2-Small"


def benchmark_rollout_batching(sample, runs):
    prompt = "Reply with exactly Friday."
    seconds = {"individual": [], "batched": []}
    for i in range(runs + 1):
        for mode in (list(seconds) if i % 2 == 0 else list(reversed(seconds))):
            start = time.monotonic()
            answers = sample(prompt, 4) if mode == "batched" else [sample(prompt, 1)[0] for _ in range(4)]
            elapsed = time.monotonic() - start
            if [answer.strip() for answer in answers] != ["Friday"] * 4:
                raise ValueError("Rollout latency comparison requires four exact answers in both variants")
            if i:
                seconds[mode].append(elapsed)
    return {
        mode: {"seconds": values, **{f"p{p}_sec": sorted(values)[math.ceil(p * runs / 100) - 1]
                                      for p in (50, 95, 99)}}
        for mode, values in seconds.items()
    }


def collect_batched(tasks, sample, *, attempts, system_prompt):
    rows = []
    for task in tasks:
        prompt = harness_prompt(task["prompt"], system_prompt)
        score = verifier_for(task)
        completions = sample(prompt, attempts)
        if len(completions) != attempts:
            raise ValueError(f"Expected {attempts} samples for {task['id']}")
        rows.extend({"task_id": task["id"], "attempt": i, "prompt": prompt, "completion": completion,
                     "reward": score(completion)} for i, completion in enumerate(completions))
    return rows


def train_steps(tinker, client, batch, *, steps, lr):
    weights = [w for datum in batch for w in datum.loss_fn_inputs["weights"].tolist()]
    weight_sum = sum(weights)
    if not weight_sum:
        raise ValueError("Training examples contain no supervised tokens")
    seconds, losses = [], []
    for _ in range(steps):
        start = time.monotonic()
        gradients = client.forward_backward(batch, "cross_entropy")
        update = client.optim_step(tinker.AdamParams(learning_rate=lr))
        outputs = gradients.result(timeout=180).loss_fn_outputs
        update.result(timeout=180)
        seconds.append(time.monotonic() - start)
        logprobs = [p for output in outputs for p in output["logprobs"].tolist()]
        if len(weights) != len(logprobs):
            raise ValueError("Training returned an unexpected loss shape")
        loss = -sum(p * w for p, w in zip(logprobs, weights) if w) / weight_sum
        if not math.isfinite(loss):
            raise ValueError("Training returned a non-finite loss")
        losses.append(loss)
        print(f"Step {len(seconds)}: {seconds[-1]:.3f}s, loss={loss:.4f}", flush=True)
    return seconds, losses


def run(args, train, heldout):
    import torch
    import tinker
    from tml_renderers import chat, renderers
    from tml_renderers.tinker import token_spans_to_tinker_model_input, training_example_to_tinker_model_input_and_weights

    renderer = renderers.Inkling2()
    messages = chat.OpenAIMessage.from_openai_chat_dicts
    service = tinker.ServiceClient()
    base = service.create_sampling_client(base_model=BASE).result(timeout=120)

    def sample(client, prompt, n, temperature):
        spans, parser = renderer.render_for_completion(messages([{"role": "user", "content": prompt}]))
        params = tinker.SamplingParams(max_tokens=args.max_tokens, temperature=temperature, stop=renderer.stop())
        result = client.sample(prompt=token_spans_to_tinker_model_input(spans), num_samples=n,
                               sampling_params=params).result(timeout=120)
        answers = []
        for sequence in result.sequences:
            if sequence.stop_reason == "length":
                answers.append("")
                continue
            parsed = parser.parse_tokens(sequence.tokens)
            replies = chat.OpenAIMessage.to_openai_chat_dicts(chat.OpenAIMessage.from_messages(parsed.messages))
            answers.append("".join(message["content"] for message in replies
                                   if message["role"] == "assistant" and isinstance(message.get("content"), str)))
        return answers

    if args.benchmark_rollout_batching:
        report = benchmark_rollout_batching(lambda prompt, n: sample(base, prompt, n, 0),
                                            args.benchmark_rollout_batching)
        with args.output.open("x", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2)
        return 0

    rollouts = collect_batched(train, lambda prompt, n: sample(base, prompt, n, args.temperature),
                              attempts=args.attempts, system_prompt=args.system_prompt)
    args.output.mkdir()
    with (args.output / "rollouts.jsonl").open("x", encoding="utf-8") as fp:
        for row in rollouts:
            fp.write(json.dumps(row) + "\n")
    rows = training_rows(rollouts, train, heldout, system_prompt=args.system_prompt)
    print(f"Qualified successes: {len(rows)} on {len({row['task_id'] for row in rows})} tasks", flush=True)

    batch = []
    for row in rows:
        examples = renderer.render_for_sft(messages([
            {"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["completion"]},
        ]))
        for example in examples:
            model_input, weights = training_example_to_tinker_model_input_and_weights(example)
            tokens = model_input.to_ints()
            batch.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(tokens[:-1]),
                                      loss_fn_inputs={"target_tokens": tokens[1:], "weights": weights[1:]}))
    client = service.create_lora_training_client(base_model=BASE, rank=args.rank).result(timeout=180)
    seconds, losses = train_steps(tinker, client, batch, steps=args.steps, lr=args.lr)
    checkpoint = client.save_weights_for_sampler(name="rsi-text-harness").result(timeout=180)
    metadata = {
        "base_model": BASE, "harness": "tinker-text", "device": "tinker-hosted-gpu",
        "rank": args.rank, "lr": args.lr, "steps": args.steps, "max_tokens": args.max_tokens,
        "step_seconds": seconds, "losses": losses, "checkpoint": checkpoint.path,
        "training_task_ids": sorted({row["task_id"] for row in rows}), "training_rows": len(rows),
    }
    (args.output / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    candidate = service.create_sampling_client(model_path=checkpoint.path).result(timeout=180)
    report = compare_adapters(
        heldout, {name: lambda prompt, c=c: sample(c, prompt, 1, 0)[0]
                  for name, c in (("base", base), ("candidate", candidate))}, system_prompt=args.system_prompt,
    )
    (args.output / "heldout_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"scores": report["scores"], "eligible_for_review": report["eligible_for_review"]}))
    return 0 if report["eligible_for_review"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark-rollout-batching", type=int, metavar="PAIRS")
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--system-prompt", default="")
    args = parser.parse_args()
    if (not os.getenv("TINKER_API_KEY") or args.output.exists() or not 4 <= args.attempts <= 32
            or not 1 <= args.steps <= 100 or not 1 <= args.rank <= 128 or not 0 < args.lr < 1
            or not 0 < args.temperature <= 2 or not 1 <= args.max_tokens <= 1024):
        parser.error("Set TINKER_API_KEY, use valid training bounds and provide a new output directory")
    if args.benchmark_rollout_batching is not None:
        if not 1 <= args.benchmark_rollout_batching <= 100 or args.tasks or args.heldout:
            parser.error("Use 1–100 benchmark pairs without --tasks or --heldout")
        return run(args, None, None)
    if not args.tasks or not args.heldout:
        parser.error("Training requires --tasks and --heldout")
    return run(args, load_tasks(args.tasks), load_tasks(args.heldout))


if __name__ == "__main__":
    raise SystemExit(main())
