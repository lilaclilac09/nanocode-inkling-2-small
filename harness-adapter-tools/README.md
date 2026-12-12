# harness-adapter-tools

Task filtering and LoRA super-adapter merging for harness adapters —
the two ideas worth stealing from Hugging Face's
[harness-adapters-at-scale](https://huggingface.co/blog/harness-adapters-at-scale)
blog post (2026-11-20, Qwen3.8-27B, pi / OpenCode / Hermes Agent).

Implemented twice: Python (`python/`) and Rust (`rust/`, std only).

## The two ideas

1. **Task filter** — train only on tasks the base model *sometimes* solves.
   A task the model always solves or never solves gives GRPO no learning
   signal (it scores attempts against each other). Before that, validate
   each task's verifier the way `openenv validate` does: the reference
   solution must earn max reward, doing nothing must score clearly lower,
   a known-wrong solution must not beat doing nothing, and replaying the
   reference must give the same reward.
2. **Super-adapter merge** — three LoRA adapters trained on different
   harnesses point in nearly orthogonal directions (cosine similarity
   ~0.01–0.02), so they can be merged: concatenate A along the rank
   dimension and B along the columns (PEFT `combination_type="cat"`),
   scale by weight `w = 0.5`. `B_cat @ A_cat == B1@A1 + B2@A2 + B3@A3`,
   so scaling one side by `w` gives `w * (dW1 + dW2 + dW3)`.
   HF's result: the 1/2 weight scored best overall (52.5% on
   Terminal-Bench 2.1 vs 49.2% for 1/3 and 50.0% for the plain sum).

## Status

The training workflow supports verifier-guided supervised LoRA on successful
text rollouts. It is not a GRPO implementation or a Pi tool-execution collector.
The CPU smoke test creates a tiny random model locally and checks train, save,
reload and merge without downloading a checkpoint.

## Train and evaluate

Run from `python/` in a virtual environment with optional `torch`,
`transformers` and `peft` installed. Use a local Transformers checkpoint,
not a GGUF. The text-only task files are JSON arrays of
`{"id":"example","prompt":"Two plus two?","reference":"4","wrong":"3"}` objects.
Use different IDs and prompts for training and held-out tasks.

```sh
python train_adapter.py collect --base /path/to/base --tasks train.json --output rollouts.jsonl
python train_adapter.py train --base /path/to/base --tasks train.json --heldout heldout.json \
  --rollouts rollouts.jsonl --target-modules q_proj v_proj --harness text \
  --base-revision YOUR_BASE_REVISION --output candidate
python train_adapter.py compare --base /path/to/base --tasks heldout.json \
  --existing /path/to/existing-peft --candidate candidate --output comparison.json
python merge_adapters.py /path/to/existing-peft candidate --output merged
python -m unittest discover -v
```

Choose target module names for your architecture. Collection records one JSONL
row per response with task ID, attempt ordinal, prompt, completion and verified
reward. To train with text harness instructions, pass the same `--system-prompt`
to `collect` and `train`; comparison reuses the saved instructions for each
variant. Training rechecks rewards and uses successful responses only for tasks
the base sometimes solves. The candidate directory includes PEFT weights,
config, tokenizer and training metadata. Comparison reports per-task quality
and timing for all three variants on the recorded held-out split; it never
activates an adapter. Promotion is a manual decision after reviewing that
report. PEFT merge requires plain compatible LoRAs on the same base/revision
and produces a standalone adapter config and weights.

## Layout

```
python/
  task_filter.py      qualify() + validate_verifier()
  merge_adapters.py   merge_adapters() — safetensors/torch
  test_task_filter.py stdlib tests for the filter (no torch needed)
rust/
  Cargo.toml          no dependencies, std only
  src/lib.rs          qualify, validate_verifier, Lora merge, tests
```

## Source

- HF blog: https://huggingface.co/blog/harness-adapters-at-scale
- Dataset: `harness-hub/agentic-coding-envs` (871 tasks, 35 repos)
- Safeagents plugin: `harness-hub/qwen-safeagents-plugin`
- Trajectories: `harness-hub/harness-adapters-trajectories`
