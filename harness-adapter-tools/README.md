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

Draft code, **not yet tested end to end**. The Python filter and the Rust
crate have small unit tests (`python -m unittest test_task_filter`,
`cargo test` in `rust/`). The Python merge needs `torch` + `safetensors`
and real adapter files; it has not been run against real adapters.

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
