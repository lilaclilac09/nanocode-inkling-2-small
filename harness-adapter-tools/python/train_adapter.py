"""Collect scored text rollouts and train LoRA on successful qualified attempts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from task_filter import TaskResult, qualify, validate_verifier


def load_tasks(path):
    tasks = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Expected a nonempty task list")
    seen = set()
    for task in tasks:
        if not isinstance(task, dict) or any(
            not isinstance(task.get(key), str) or not task[key].strip()
            for key in ("id", "prompt", "reference", "wrong")
        ):
            raise ValueError("Tasks require nonempty id, prompt, reference and wrong strings")
        if task["id"] in seen:
            raise ValueError(f"Duplicate task: {task['id']}")
        seen.add(task["id"])
        verifier_for(task)
    return tasks


def verifier_for(task):
    def score(answer):
        return float(answer.strip() == task["reference"].strip())

    reference = task["reference"]
    checks = validate_verifier(score, reference, "", task["wrong"], lambda: score(reference))
    if not all(checks.values()):
        raise ValueError(f"Task {task['id']} failed verifier checks: {checks}")
    return score


def harness_prompt(prompt, system_prompt):
    return f"{system_prompt.strip()}\n\n{prompt}" if system_prompt.strip() else prompt


def collect_rollouts(tasks, generate, *, attempts=4, system_prompt=""):
    if not 4 <= attempts <= 32:
        raise ValueError("Use 4–32 rollout attempts per task")
    rows = []
    for task in tasks:
        score = verifier_for(task)
        prompt = harness_prompt(task["prompt"], system_prompt)
        for attempt in range(attempts):
            answer = generate(prompt)
            if not isinstance(answer, str):
                raise ValueError("Generator must return a text completion")
            rows.append({"task_id": task["id"], "attempt": attempt,
                         "prompt": prompt, "completion": answer, "reward": score(answer)})
    return rows


def training_rows(rows, train_tasks, heldout_tasks, *, system_prompt=""):
    train = {task["id"]: task for task in train_tasks}
    heldout = {task["id"] for task in heldout_tasks}
    heldout_prompts = {task["prompt"].strip() for task in heldout_tasks}
    if not train or not heldout or train.keys() & heldout or any(
        task["prompt"].strip() in heldout_prompts for task in train.values()
    ):
        raise ValueError("Training and held-out tasks must be nonempty and disjoint by ID and prompt")
    by_task = defaultdict(dict)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each trajectory must be a JSON object")
        task = train.get(row.get("task_id"))
        attempt, completion, reward = (row.get(key) for key in ("attempt", "completion", "reward"))
        if (
            task is None or row.get("prompt") != harness_prompt(task["prompt"], system_prompt) or type(attempt) is not int
            or not 0 <= attempt < 32 or not isinstance(completion, str)
            or type(reward) not in (int, float) or reward != verifier_for(task)(completion)
            or attempt in by_task[task["id"]]
        ):
            raise ValueError(f"Invalid trajectory or reward for task {row.get('task_id')}")
        by_task[task["id"]][attempt] = row
    for task_id, trials in by_task.items():
        if set(trials) != set(range(len(trials))):
            raise ValueError(f"Noncontiguous trajectory attempts for task {task_id}")
    qualified = set(qualify([
        TaskResult(task_id, [bool(row["reward"]) for row in trials.values()])
        for task_id, trials in by_task.items()
    ])["qualified"])
    picked = [row for row in rows if row["task_id"] in qualified and row["reward"] == 1]
    if not picked:
        raise ValueError("No successful rollouts from qualified tasks; collect mixed outcomes first")
    return picked


def train_lora(model, tokenizer, rows, output, *, target_modules, base_revision, harness,
               steps=16, max_tokens=512, rank=8, lr=2e-4, seed=0, base_model=None,
               heldout_tasks=(), system_prompt=""):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model

    output = Path(output)
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
    if (
        not rows or not target_modules or not base_revision or not harness
        or not 1 <= steps <= 10000 or not 2 <= max_tokens <= 4096
        or not 1 <= rank <= 128 or not 0 < lr < 1
    ):
        raise ValueError("Invalid LoRA bounds, target modules, harness or base revision")
    torch.manual_seed(seed)
    peft_model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=rank, target_modules=target_modules,
        revision=base_revision,
    ))
    if base_model:
        peft_model.peft_config["default"].base_model_name_or_path = str(base_model)
    peft_model.train()
    trainable = [param for param in peft_model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)
    device = next(peft_model.parameters()).device
    losses, step_seconds = [], []
    for step in range(steps):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.monotonic()
        row = rows[step % len(rows)]
        prompt = tokenizer.encode(row["prompt"], add_special_tokens=True)
        response = tokenizer.encode(row["completion"], add_special_tokens=False)
        if tokenizer.eos_token_id is not None and response[-1:] != [tokenizer.eos_token_id]:
            response.append(tokenizer.eos_token_id)
        if not prompt or not response or len(prompt) + len(response) > max_tokens:
            raise ValueError(f"Task {row['task_id']} is empty or exceeds the token budget")
        ids = torch.tensor([prompt + response], device=device)
        labels = torch.tensor([[-100] * len(prompt) + response], device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = peft_model(input_ids=ids, labels=labels).loss
        if not torch.isfinite(loss).item():
            raise ValueError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step_seconds.append(time.monotonic() - start)
    output.mkdir(parents=True, exist_ok=False)
    peft_model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    metadata = {
        "base_revision": base_revision, "base_model": peft_model.peft_config["default"].base_model_name_or_path,
        "harness": harness, "system_prompt": system_prompt, "tokenizer": tokenizer.name_or_path, "max_tokens": max_tokens,
        "steps": steps, "rank": rank, "lr": lr, "seed": seed, "losses": losses,
        "device": str(device), "step_seconds": step_seconds,
        "training_task_ids": sorted({row["task_id"] for row in rows}),
        "heldout_fingerprint": task_fingerprint(heldout_tasks),
    }
    (output / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def task_fingerprint(tasks):
    ordered = sorted(tasks, key=lambda task: task["id"])
    return hashlib.sha256(json.dumps(ordered, sort_keys=True).encode()).hexdigest()


def compare_adapters(tasks, variants, *, system_prompt=""):
    if not tasks or set(variants) not in ({"base", "candidate"}, {"base", "existing", "candidate"}):
        raise ValueError("Need held-out tasks and base and candidate generators (existing optional)")
    results = {name: [] for name in variants}
    names = list(variants)
    for index, task in enumerate(tasks):
        score = verifier_for(task)
        prompt = harness_prompt(task["prompt"], system_prompt)
        for name in names[index % len(names):] + names[:index % len(names)]:
            start = time.monotonic()
            passed = bool(score(variants[name](prompt)))
            results[name].append({"task_id": task["id"], "passed": passed, "seconds": time.monotonic() - start})
    regressions = [
        row["task_id"] for index, row in enumerate(results["candidate"])
        if not row["passed"] and any(results[name][index]["passed"] for name in names if name != "candidate")
    ]
    scores = {
        name: {"passed": sum(row["passed"] for row in rows), "total": len(rows)}
        for name, rows in results.items()
    }
    return {
        "eligible_for_review": not regressions and scores["candidate"]["passed"] > 0,
        "heldout_fingerprint": task_fingerprint(tasks),
        "scores": scores, "regressions": regressions, "results": results,
    }


def text_generator(model, tokenizer, max_new_tokens, *, sample=False):
    import torch

    model.eval()

    def generate(prompt):
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(next(model.parameters()).device)
        with torch.inference_mode():
            pad = tokenizer.pad_token_id
            result = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                    do_sample=sample, pad_token_id=tokenizer.eos_token_id if pad is None else pad)
        return tokenizer.decode(result[0, ids.shape[1]:], skip_special_tokens=True)

    return generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("collect", "train", "compare"):
        command = commands.add_parser(name)
        command.add_argument("--base", type=Path, required=True, help="local Transformers checkpoint")
        command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        command.add_argument("--tasks", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if name != "train":
            command.add_argument("--max-new-tokens", type=int, default=64)
        if name != "compare":
            command.add_argument("--system-prompt", default="", help="text harness instructions prepended to each task")
        if name == "collect":
            command.add_argument("--attempts", type=int, default=4)
        elif name == "train":
            command.add_argument("--heldout", type=Path, required=True)
            command.add_argument("--rollouts", type=Path, required=True)
            command.add_argument("--target-modules", nargs="+", required=True)
            command.add_argument("--base-revision", required=True)
            command.add_argument("--harness", required=True)
            command.add_argument("--steps", type=int, default=16)
            command.add_argument("--max-tokens", type=int, default=512)
        else:
            command.add_argument("--existing", type=Path)
            command.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not args.base.is_dir() or args.output.exists():
            raise ValueError("Use a local base directory and a new output path")
        if args.command != "train" and not 1 <= args.max_new_tokens <= 1024:
            raise ValueError("Use 1–1024 new tokens")
        tasks = load_tasks(args.tasks)
        tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)

        def load_model():
            return AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True).to(args.device)

        if args.command == "train":
            rollouts = [json.loads(line) for line in args.rollouts.read_text(encoding="utf-8").splitlines()]
            heldout = load_tasks(args.heldout)
            rows = training_rows(rollouts, tasks, heldout, system_prompt=args.system_prompt)
            metadata = train_lora(load_model(), tokenizer, rows, args.output, target_modules=args.target_modules,
                                  base_revision=args.base_revision, harness=args.harness, steps=args.steps,
                                  max_tokens=args.max_tokens, base_model=args.base.resolve(), heldout_tasks=heldout,
                                  system_prompt=args.system_prompt)
            print(json.dumps(metadata))
        elif args.command == "collect":
            rows = collect_rollouts(tasks, text_generator(load_model(), tokenizer, args.max_new_tokens, sample=True),
                                    attempts=args.attempts, system_prompt=args.system_prompt)
            with args.output.open("x", encoding="utf-8") as fp:
                for row in rows:
                    fp.write(json.dumps(row) + "\n")
        else:
            from peft import PeftModel

            if (args.existing is not None and not args.existing.is_dir()) or not args.candidate.is_dir():
                raise ValueError("Adapter paths must be local PEFT directories")
            metadata = json.loads((args.candidate / "training_metadata.json").read_text(encoding="utf-8"))
            if task_fingerprint(tasks) != metadata["heldout_fingerprint"]:
                raise ValueError("Compare must use the held-out split recorded during training")
            if args.base.resolve() != Path(metadata["base_model"]).resolve():
                raise ValueError("Compare must use the same local base checkpoint as training")
            model = PeftModel.from_pretrained(load_model(), args.candidate, adapter_name="candidate", local_files_only=True)
            names = ["base", "candidate"]
            if args.existing is not None:
                model.load_adapter(args.existing, adapter_name="existing", local_files_only=True)
                names.insert(1, "existing")
            generate = text_generator(model, tokenizer, args.max_new_tokens)

            def variant(name):
                def answer(prompt):
                    if name == "base":
                        with model.disable_adapter():
                            return generate(prompt)
                    model.set_adapter(name)
                    return generate(prompt)
                return answer

            report = compare_adapters(tasks, {name: variant(name) for name in names},
                                      system_prompt=metadata["system_prompt"])
            with args.output.open("x", encoding="utf-8") as fp:
                json.dump(report, fp, indent=2)
            print(f"Candidate eligible for manual promotion review: {report['eligible_for_review']}")
            return 0 if report["eligible_for_review"] else 1
        return 0
    except ImportError as exc:
        print(f"Training dependencies unavailable: {exc}. Install torch, transformers and peft.", file=sys.stderr)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        print(f"Adapter {args.command} failed: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
