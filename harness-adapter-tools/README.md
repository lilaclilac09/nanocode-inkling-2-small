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
config, tokenizer and training metadata. Comparison reports per-task quality,
timing, pass counts and regressions on the recorded held-out split; it never
deploys an adapter. Omit `--existing` for base-versus-candidate only. A candidate
is eligible for manual review only if it solves at least one task and does not
regress on a task passed by either baseline. PEFT merge requires plain
compatible LoRAs on the same base/revision and produces standalone adapter
config and weights.

### Reproduce training latency and held-out evaluation

On a CUDA host with the local Transformers checkpoint and enough memory for
the model and training state, pass `--device cuda` to collection, training and
comparison. Use the same disjoint training and held-out files, rollouts, base
revision, and settings in both training runs. For a training before/after
comparison use a fresh output directory per variant and change only the
training implementation or one setting you want to evaluate. From `python/`:

```sh
python train_adapter.py train --device cuda --base /path/to/base --tasks train.json \
  --heldout heldout.json --rollouts rollouts.jsonl --target-modules q_proj v_proj \
  --harness text --base-revision YOUR_BASE_REVISION --steps 105 --output candidate
python ../../inkling-rsi/eval/benchmark.py training --metadata candidate/training_metadata.json \
  --warmup 5 --output training-latency.json
python train_adapter.py compare --device cuda --base /path/to/base --tasks heldout.json \
  --candidate candidate --output heldout-eval.json
```

Step timings include tokenization, forward/backward passes and the optimizer
update, with CUDA work synchronized at each step boundary. Loading and saving
are excluded. The benchmark reports nearest-rank p50/p95/p99 from the measured
steps. Pass `--existing /path/to/existing-peft` to include an earlier adapter in
the same held-out evaluation.

### Hosted Inkling 2 Small text-harness run

The Tinker path is opt-in; it sends task prompts and supervised tokens to
Tinker. It uses the same verifier and mixed-outcome filter as local PEFT but
trains and samples the resulting checkpoint on Tinker's GPUs. It neither runs
Pi tools nor deploys a policy to the local RSI router. Use trusted, non-private
task data and set `TINKER_API_KEY` in the environment. From `python/`, in a
Python 3.12 virtual environment:

```sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install tinker==0.43.0 tml-renderers==0.5.2 pyyaml
python train_tinker.py --tasks weekday_train.json --heldout weekday_heldout.json \
  --steps 15 --rank 8 --lr 0.0002 --output weekday-run
python ../../inkling-rsi/eval/benchmark.py training --metadata weekday-run/training_metadata.json \
  --warmup 2 --output weekday-training-latency.json
python train_tinker.py --benchmark-rollout-batching 10 --output rollout-batching.json
```

The weekday test measures a narrow preference (select Friday), not factual
correctness or tool use. The train and held-out prompts are disjoint.
The output includes scored rollouts, hosted step times, the sampler checkpoint
path and the held-out comparison. Step timing includes the two Tinker RPCs
and remote execution, not just GPU kernel time.

**Verified with hosted Inkling 2 Small (2026-12-12):** Rank-8 LoRA trained
for 15 steps on 17 verifier-passing rollouts from five qualified tasks. The
saved sampler checkpoint passed **6/6** held-out weekday prompts, versus
**2/6** for the base, with no regressions. After excluding two warmup steps,
hosted step p50/p95/p99 was **23.198/25.747/25.747 s** (13 measured steps).
This measures the Friday preference only. It is not evidence of improved
coding, tool use, or a local RSI policy suitable for promotion.

#### Evaluate a checkpoint for promotion

The weekday eval alone does not qualify a checkpoint. The promotion check
sends the same held-out prompts to both models through Tinker's Messages API,
then adds three coding probes and three native tool-call probes (checks the
tool name and arguments, does not execute it). To pass, the adapter must pass
at least one probe in every category, with no task that passes on base and
fails on the adapter. Every measured adapter answer must match the exact
integer list, and request TTFT, first-text TTFT and end-to-end latency must
each be no worse at p50/p95/p99. The check uses the existing streaming
benchmark with 30 alternating measured pairs and two warmups. Effective
output tokens/s is reported separately; it is not GPU decode throughput.

From `python/` with `requests` installed, use the original `weekday-run` above
and train a gentler candidate on the same task files:

```sh
python train_tinker.py --tasks weekday_train.json --heldout weekday_heldout.json \
  --steps 2 --rank 8 --lr 0.00005 --output weekday-low
python ../../inkling-rsi/eval/promote_tinker.py \
  --candidate-model "$(python -c 'import json; print(json.load(open("weekday-low/training_metadata.json"))["checkpoint"])')" \
  --output weekday-low-promotion.json
```

Substitute `weekday-run` for `weekday-low` to check the original checkpoint.
A completed rejection writes the JSON report and exits 1. The command does not
deploy a checkpoint or change the local RSI router.

**Hosted promotion results (2026-12-13): neither checkpoint qualified.**
Each run compares the adapter with its own paired base. Scores show
base → adapter; the weekday scores here use the Messages API, not the
trainer's SDK sampler.

| Rank-8 LoRA | Weekday | Coding | Native tool calls | Exact list |
|---|---:|---:|---:|---:|
| 15 steps, LR 0.0002 | 4/6 → 6/6 | 3/3 → 0/3 | 3/3 → 3/3 | 30/30 → 0/30 |
| 2 steps, LR 0.00005 | 4/6 → 3/6 | 3/3 → 3/3 | 3/3 → 3/3 | 30/30 → 30/30 |

| Run | Variant | Request TTFT (s) | First-text TTFT (s) | End-to-end (s) | Effective output tokens/s |
|---|---|---|---|---|---|
| 15 steps | Base | 1.012/1.514/1.690 | 1.603/2.079/2.307 | 1.616/2.092/2.320 | 80.2/124.2/127.4 |
| 15 steps | Adapter | 0.937/1.606/1.743 | 0.937/1.606/1.743 | 1.391/2.057/2.221 | 63.0/99.8/102.9 |
| 2 steps | Base | 0.930/1.594/1.613 | 1.539/2.247/2.650 | 1.552/2.269/2.766 | 82.2/131.6/134.5 |
| 2 steps | Adapter | 1.081/3.061/3.218 | 1.739/3.668/4.090 | 1.752/3.682/4.104 | 75.6/123.9/124.5 |

Timing cells are p50/p95/p99. The original adapter's list output included
prose, so its lower end-to-end times do not establish a speedup. The
lower-update run preserved exact output and the coding/tool-call probes, but
regressed one weekday prompt (Friday → Thursday) and was slower on all nine
latency comparisons. These runs establish why these checkpoints were rejected,
not that a different training recipe cannot pass.

#### Task-conditioned candidate (no new training)

Route only standalone weekday-choice prompts that explicitly request a weekday
name to the original 15-step checkpoint. Coding, native tools, exact lists,
other formats and unrecognized requests stay on base. The same policy wraps
the candidate's hosted requests for both quality and timing, and the timed
path includes dispatch overhead. In addition to the original exact-list
latency comparison, the gate uses another 30 paired requests on a held-out
weekday prompt so the adapter path cannot bypass the latency gate.

From `python/`, reuse the checkpoint from `weekday-run` above:

```sh
python ../../inkling-rsi/eval/promote_tinker.py --route-by-task \
  --candidate-model "$(python -c 'import json; print(json.load(open("weekday-run/training_metadata.json"))["checkpoint"])')" \
  --output weekday-routing-promotion.json
```

The report's `adapter` column denotes the routed candidate in this mode, even
when it selects base. The router is opt-in for evaluation; nothing changes in
the local RSI router or in production.

**Hosted routing results (2026-12-13):** Base → routed was **4/6 → 6/6**
on weekdays, **3/3 → 3/3** for coding and native tool calls (each), and
**30/30 → 30/30** for the exact list, with no task regressions. The classifier
matched all **18/18** routing labels on the small fixture set; classification
alone took **0.522/1.148/1.189 µs** at p50/p95/p99 (18,000 calls).

| Prompt | Variant | Request TTFT (s) | First-text TTFT (s) | End-to-end (s) | Effective output tokens/s |
|---|---|---|---|---|---|
| Exact list | Base | 0.524/1.708/1.870 | 1.585/2.336/2.527 | 1.602/2.349/2.552 | 75.6/124.7/132.0 |
| Exact list | Routed (base) | 0.526/1.467/1.934 | 1.473/2.334/2.599 | 1.486/2.348/2.612 | 88.0/131.0/135.5 |
| Weekday | Base | 0.852/1.504/1.540 | 1.969/2.969/3.079 | 1.977/2.970/3.080 | 73.4/106.0/108.9 |
| Weekday | Routed (adapter) | 1.052/1.620/1.639 | 1.052/1.620/1.639 | 1.089/1.680/4.424 | 4.3/9.3/10.8 |

Timing cells are p50/p95/p99. Both weekday arms answered Friday in every
timed response, but Tinker reported 150 output tokens per base response and
5 per adapter response, so tokens/s does not compare equal generation work.
The router **did not qualify**: weekday end-to-end p50 fell from 1.977 s to
1.089 s, but p99 rose from 3.080 s to 4.424 s, and all three request TTFT
percentiles rose. Exact-list p99 also rose even though both arms used base.
That control shows hosted variation; the measurements do not attribute the
tail increases to the classifier.

[HarnessWeaver](https://arxiv.org/abs/2612.16328v1) uses task-conditioned
selection too, but it composes harness components, evaluates revisions across
rounds and reports ALFWorld/Omni-MATH. Its first-encounter macro-average
improved from 31.5% to 56.8%. Our weekday, coding, tool-call and format probes
measure different work and cannot establish which system performs better.

**Measured rollout latency win (2026-12-12):** For four exact-answer hosted
samples at a time, batching reduced p50 from **10.700 s to 2.457 s** (77% lower).
The p95/p99 fell from **12.876/12.876 s to 3.451/3.451 s** across 10 alternating
measured pairs after one warmup. Both variants returned the same four exact
answers in every pair. The hosted trainer uses the same batched RPC path for
its rollouts; the result is a rollout-collection improvement, not a reduction
in single-request TTFT.

**Verified locally (CPU fixtures):** The passing held-out regression test
reports 0/1 for the base and 1/1 for the candidate using scripted answers. A
separate tiny GPT-2 fixture trains, saves, reloads and merges real PEFT weights
and runs the base-versus-candidate CLI; neither fixture is evidence of Inkling
adapter quality. Reproduce both from `python/` with
`python -m pytest -q test_train_adapter.py` and the optional training dependencies
installed.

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
