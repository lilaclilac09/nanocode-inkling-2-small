# dive-basesi-tryout

A small local try-out repo: can two recent RSI (recursive self-improvement)
methods help **small open-weight models**? Try them, measure them with
program checks, and see the numbers before spending anything on a real run.

No training. No weight editing. No money. No API keys in this repo.

## In plain words

**RSI** means a system that improves itself, and gets better at improving
itself. This repo tries two published ways of doing that:

**DiVE** ("Diversity over Scale", arXiv:2611.28420, Nov 2026). Instead of
one big model, run a team of small open models. Every round, each member
proposes a solution from the same notes. A program (not an LLM) grades
every proposal. The best idea wins and goes into a shared memory; failures
go into a failure log so nobody repeats them. The paper's result: five
8–12B open models, working as a team, made 25.4% less test error than
their average member, beat Llama 3.3 70B by 16.7%, and came within 7.1%
of a 122B model at 75% of its cost — on 22 MLE-bench Lite competitions.
Those are the paper's numbers, not this repo's. This repo checks whether
the loop works at all on a tiny task set.

**BaseRSI** ("Recursive Self-Improvement of a Base Vision-Language Model
via Training-Free Harness Internalization", arXiv:2611.24578, Nov 2026).
Two loops. The **outer loop** (real in this repo): propose short harness
procedures ("double-check the final number"), and keep one only if its
gain survives a leave-one-out test — the gain must hold when each task
is left out in turn, so an entry cannot win by overfitting the tasks it
was tuned on. The **inner loop** (stub in this repo): measure the
activation gap between a prompt with the entry and without it (ReGap),
then write that gap into key-value neurons (ReKey), so the next request
does not pay the harness cost again. That is the inference-cost idea:
the gain gets compressed into the weights instead of being re-paid on
every request.

## What this repo is

```
python/
  config.py    run settings: backend, model, quantization label, rounds
  backends.py  one interface; fake + Ollama + vLLM + Tinker backends
  tasks.py     6 verifier-graded tasks (3 maths, 3 code), program-checked
  dive.py      DiVE: shared memory + failure log + best-idea-wins
  basesi.py    BaseRSI outer loop (real) + inner loop (stub)
  demo.py      run either method with fake backends, prints a report
  test_*.py    unit tests, stdlib unittest only
plans/
  dive-basesi-tryout.md   the plan (decisions, steps, Done when)
```

## How to run it

Needs only Python 3.10+. No installs.

```bash
cd dive-basesi-tryout/python
python3 -m unittest discover -v     # 46 tests, all stdlib
python3 demo.py --method dive       # DiVE demo (SIMULATION)
python3 demo.py --method basesi     # BaseRSI outer-loop demo (SIMULATION)
```

Demo output is labelled **SIMULATION — fake backends, no real model**.
Example: DiVE solves 6/6 demo tasks in 27 calls; BaseRSI goes from 0/6
to 3/6 by accepting one entry and rejecting one. Those numbers prove
the loops work mechanically. They say nothing about any real model.

## What is real, and what is stub

| Piece | Status |
|---|---|
| DiVE loop (memory, failure log, best-idea-wins) | Real, tested |
| Task verifiers (number check, code run in subprocess) | Real, tested |
| FakeBackend (scripted answers) | Real, tested — simulation only |
| BaseRSI outer loop + leave-one-out gate | Real, tested |
| BaseRSI inner loop (ReGap/ReKey) | **STUB** — refuses with a clear error on any chat backend |
| Ollama / vLLM / Tinker HTTP backends | Real code, **UNVERIFIED** — no live server was available here |
| Hugging Face 4-bit loading | Documented only, not implemented (needs torch) |
| Any result on a real model | **None yet.** This VM has no GPU. |

## Pointing it at a real model

Ollama (local, cheapest first try — the paper's smallest tested size is 8B):

```bash
ollama pull qwen3:8b            # quantized tag, e.g. qwen3:8b-instruct-q4_K_M
DIVE_BACKEND=ollama DIVE_MODEL=qwen3:8b python3 demo.py --method dive
```

vLLM (OpenAI-compatible endpoint, default `http://localhost:8000/v1`):

```bash
DIVE_BACKEND=vllm DIVE_MODEL=<served-model-name> python3 demo.py --method dive
```

Tinker (Thinking Machines, OpenAI-compatible endpoint):

```bash
export TINKER_API_KEY=...      # from the environment only, never paste it
DIVE_BACKEND=tinker DIVE_MODEL=thinkingmachines/Inkling-2-Small python3 demo.py --method dive
```

The key is never written into any file in this repo. Quantization is a
config label (`DIVE_QUANTIZATION=q4_k_m`); Ollama reads it from the model
tag. For Hugging Face 4-bit loading, use `BitsAndBytesConfig(load_in_4bit=True)`
with transformers — that path needs torch and is not in this repo.

## Honest limits — read before believing any number

- **Weight self-editing is only proven at 27B.** In the self-rewriting
  papers, only the largest model in each family could rewrite its own
  weights; smaller models made no edit or broke themselves. Nothing in
  this repo claims Inkling 2 Mini/Small can do it, and the inner loop
  refuses to pretend otherwise.
- **Neither paper tested 2B-scale models.** DiVE's smallest members are
  8–12B; BaseRSI's base model is 27B. A small-model run may show no
  effect at all. That is a result too — report it, do not hide it.
- **The leave-one-out gate is call-expensive.** Each candidate costs
  roughly tasks² solver calls. On the 6-task demo that is fine; on a
  real benchmark, budget for it (or shrink the fold set first).
- **The demo tasks are tiny.** Six tasks prove the machinery, not the
  method. A real claim needs a real benchmark (for example MLE-bench
  Lite, as in the DiVE paper) and a real model.

## Papers

- DiVE: Nananukul & Kejriwal, "Diversity over Scale: Recursive
  Self-Improvement with Ensembles of Small Open-Weight Models",
  arXiv:2611.28420, 20 Nov 2026.
- BaseRSI: CUHK-Shenzhen, "Recursive Self-Improvement of a Base
  Vision-Language Model via Training-Free Harness Internalization",
  arXiv:2611.24578, 18 Nov 2026.

## License

MIT, Copyright (c) 2026 Aileen Zhou. See LICENSE.
