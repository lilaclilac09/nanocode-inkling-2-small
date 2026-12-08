# DiVE + BaseRSI try-out repo

Status: Done, 8 Dec 2026. Aileen said "go" (both methods, try them).
Built in the same session, all 6 steps done — see Checks below.

## Goal

Try, on Aileen's own small open-weight models, the two RSI methods from the
November 2026 papers — DiVE (ensembles of small models) and BaseRSI
(training-free harness internalization) — and measure them with
verifier-graded tasks, so she can see with numbers whether either method
helps at small-model scale. Done looks like: a local repo that runs both
loops end to end on a fake backend (proven by tests), with real-backend
hooks for Ollama / vLLM / Tinker ready to point at a real model, and an
honest report of what is real, what is stub, and what must never be claimed.

## Decided

| Question | Answer | Who, when |
|---|---|---|
| Which methods? | Both: DiVE first, BaseRSI second. | Aileen, 8 Dec 2026 ("都试试") |
| Language and deps? | Python 3.10+, standard library only for the core. No torch, no pip installs. | pick — so it runs on her MacBook and this VM with zero setup |
| How do models plug in? | One backend interface: a single text-in, text-out call, plus an optional activation-gap call used only by BaseRSI's inner loop. | pick |
| Which backends ship? | FakeBackend (scripted, fully tested) plus HTTP backends for Ollama, vLLM, and Tinker using only stdlib HTTP. The HTTP backends are real code but UNVERIFIED against live servers — no GPU or server was available here. | pick |
| Quantization? | A config field names the quantization (for example q4_0, q4_k_m, nf4). Ollama model tags carry it. Hugging Face 4-bit loading is documented in the README only, not implemented, because it needs torch. | pick |
| What tasks measure it? | Six small verifier-graded tasks (3 maths, 3 code), checked by program, never by an LLM judge. | pick |
| Does anything change weights? | No. DiVE never touches weights. BaseRSI's inner loop (ReGap/ReKey) is a STUB unless the backend exposes activations; calling it on a normal chat backend raises a clear not-implemented error. | Aileen's standing rule: weight self-editing is only proven at 27B; never claim Inkling 2 Mini can self-rewrite weights |
| First real model to try? | Ollama + a quantized 8B open model (suggested: Qwen3 8B, q4_k_m) — the smallest size DiVE's paper actually tested. Inkling 2 Mini/Small via Tinker or vLLM is the second try, marked as an experiment, because it is far smaller than anything in either paper. | pick for Aileen to confirm |
| License? | MIT, Copyright (c) 2026 Aileen Zhou. | Aileen's standard |
| No Devin attribution? | Nowhere: no "Written by Devin", no devin.ai links, no co-author lines. | Aileen, 7 Dec 2026 |
| GitHub? | Local files only. No push, no new repo creation, no money, no training, no API keys. | Task instruction, 8 Dec 2026 |

Rejected: using torch or transformers in the core (needs install + GPU, defeats
"runs anywhere"); implementing ReGap/ReKey against chat APIs (they do not
expose activations — pretending otherwise would be fake); an LLM judge for
scoring (unverifiable, expensive); training or fine-tuning of any kind
(out of scope for a try-out).

## Not doing

- No training, no fine-tuning, no gradient steps of any kind.
- No weight editing on any real model.
- No GitHub push, no repo creation, no paid services, no API keys.
- No claim that any result was measured on a real model — this VM has no GPU
  and ran nothing but the fake backend.
- No BaseRSI inner loop against Ollama / Tinker / vLLM chat endpoints
  (they cannot expose activations).

## Today

- Brand-new repo directory: `~/workspace/dive-basesi-tryout/`. Nothing exists
  yet except this plan.
- Papers (verified from search results, 8 Dec 2026):
  - DiVE: "Diversity over Scale: Recursive Self-Improvement with Ensembles
    of Small Open-Weight Models", arXiv:2611.28420, Nananukul & Kejriwal,
    20 Nov 2026. Ensemble of five 8–12B open-weight models: 25.4% less test
    error than its average member, 16.7% less than Llama 3.3 70B, within
    7.1% of Qwen 3.5 122B-A10B at 75% of its cost, on 22 MLE-bench Lite
    competitions. Components: shared memory, failure log, best-idea-wins.
  - BaseRSI: "Recursive Self-Improvement of a Base Vision-Language Model
    via Training-Free Harness Internalization", arXiv:2611.24578,
    CUHK-Shenzhen, 18 Nov 2026. Open Qwen3.8-27B, training-free, 45.5 GPU
    hours. Outer loop: propose harness entries, accept only if the gain
    holds when one benchmark is left out. Inner loop: ReGap (per-block
    activation gap, teacher with entry vs student without) and ReKey
    (write the gap into key-value neurons, remove the entry). Forward
    passes only, no backprop.
- Aileen's models: Thinking Machines Inkling 2 Mini / Small — much smaller
  than the 8–27B models in these papers. Nothing in either paper was tested
  at 2B scale.
- This VM: Python 3.12.3, no GPU, no torch, no model servers running.

## Design

### Backend interface (one shape, all backends)

- A backend is an object with a text generation call: prompt in, text out,
  plus a name.
- An optional activation-gap call exists on the interface for BaseRSI's
  inner loop. Backends that cannot provide activations raise a clear
  not-implemented error naming what is missing. Only a backend that can
  return per-block hidden states may implement it.
- Backends shipped: FakeBackend (scripted answers, deterministic),
  OllamaBackend (local HTTP), VLLMBackend (OpenAI-compatible HTTP),
  TinkerBackend (OpenAI-compatible HTTP with a custom base URL).

### Run config (one shape)

- Fields: backend name, model name, quantization label (for example
  q4_0 / q4_k_m / nf4), number of ensemble members, number of rounds,
  per-call timeout, task-set name. Defaults are cheap and local.
  Environment variables may override model and backend; no secrets are
  ever read from the config.

### Task set (one shape)

- Each task: an id, a prompt, a verifier function (answer text in, pass or
  fail out), and a short human description.
- Maths tasks: the answer is a number; the verifier extracts the final
  number and compares exactly.
- Code tasks: the answer must contain a Python code block; the verifier
  runs it in a subprocess with a short timeout against fixed assertions.
  Untrusted model code never runs in-process.
- Six tasks total, three maths and three code.

### DiVE loop

- State: a shared memory (best ideas so far, as text), a failure log
  (failed attempts with the reason they failed), and the current best
  candidate per task.
- One round: every ensemble member proposes a candidate from the same
  context (task prompt + shared memory + failure log). The verifier grades
  each candidate. Best-idea-wins: the best candidate is kept; if it passes,
  the task is solved; if it fails, its failure is written to the failure log.
- Stops on: task solved, max rounds reached, or a round with no improvement
  in best score.
- Reported per task: solved or not, rounds used, total model calls, best
  score, per-member pass counts.

### BaseRSI outer loop

- A harness entry is a short text procedure (for example "check edge cases
  before submitting").
- Propose: the proposer backend suggests candidate entries.
- Accept gate (leave-one-out): an entry is accepted only if it improves
  the score on the task set when each task is left out in turn — that is,
  the gain must hold on held-out tasks, not only on the tasks it was tuned
  on. Entries that only help the tasks they were tuned on are rejected.
- Accepted entries are kept in a list that is prepended to future prompts.
- Inner loop (ReGap/ReKey): STUB. Runs only if the backend implements the
  activation-gap call; otherwise it raises a not-implemented error and the
  README explains what a real implementation would need (a model server
  that exposes per-block hidden states, which chat APIs do not).

### Demo runner

- One command runs a method on the task set with the fake backend and
  prints a plain report: tasks solved, rounds, calls, and what is
  simulated. The report header always says SIMULATION — fake backend,
  no real model — so nobody mistakes it for a measured result.

## Steps

1. **Shared types, config, backends.** Where: cloud (this VM). Model: fast.
   Size: S. After: none.
   - Files: `python/config.py` (new), `python/backends.py` (new)
   - Do: config shape with quantization field and env overrides; backend
     interface with generation call and optional activation-gap call;
     FakeBackend, OllamaBackend, VLLMBackend, TinkerBackend.
   - Done when: `python3 -m unittest test_config test_backends -v` passes.
   - Don't touch: anything else; no real model calls.

2. **Task set.** Where: cloud. Model: fast. Size: S. After: step 1.
   - Files: `python/tasks.py` (new)
   - Do: six verifier-graded tasks (3 maths, 3 code); code runs in a
     subprocess with a timeout; no LLM judge anywhere.
   - Done when: `python3 -m unittest test_tasks -v` passes, including a
     test that a wrong answer fails and the right answer passes for every task.
   - Don't touch: backends, loops.

3. **DiVE loop.** Where: cloud. Model: fast. Size: S. After: steps 1–2.
   - Files: `python/dive.py` (new)
   - Do: shared memory, failure log, best-idea-wins rounds, stopping
     rules, per-task report numbers.
   - Done when: `python3 -m unittest test_dive -v` passes, including a
     test where the loop solves a task only after a failure is logged and
     a test where it stops at max rounds unsolved.
   - Don't touch: tasks, backends, BaseRSI.

4. **BaseRSI loop.** Where: cloud. Model: fast. Size: S. After: steps 1–2.
   - Files: `python/basesi.py` (new)
   - Do: propose entries, leave-one-out acceptance gate, accepted-entry
     list; inner loop as a stub that raises a clear not-implemented error
     on backends without activations, with a written note of what a real
     implementation needs.
   - Done when: `python3 -m unittest test_basesi -v` passes, including a
     test that an entry which only helps its tuning tasks is rejected and
     a test that the inner loop refuses a chat-only backend.
   - Don't touch: tasks, backends, DiVE.

5. **Demo runner and tests.** Where: cloud. Model: fast. Size: S.
   After: steps 1–4.
   - Files: `python/demo.py` (new), `python/test_*.py` (new)
   - Do: one command runs either method on the task set with the fake
     backend and prints a report labelled SIMULATION; unit tests for
     every module, stdlib unittest only.
   - Done when: `python3 -m unittest discover -s python -v` passes and
     `python3 python/demo.py --method dive` and
     `python3 python/demo.py --method basesi` both print a report.
   - Don't touch: loop logic except to fix a failing test.

6. **Docs and repo files.** Where: cloud. Model: fast. Size: XS.
   After: steps 1–5.
   - Files: `README.md` (new), `LICENSE` (new), `.gitignore` (new),
     `plans/dive-basesi-tryout.md` (this file, mark Building then Done)
   - Do: README explains from zero what DiVE and BaseRSI are, how to run
     it, what is real vs stub, honest limits; MIT license, Copyright
     (c) 2026 Aileen Zhou; gitignore covers caches, .env, checkpoints.
   - Done when: README names every stub honestly, and a fresh read of the
     repo finds no claim of a real-model run.
   - Don't touch: python code.

## Checks

- Quick: `cd ~/workspace/dive-basesi-tryout/python && python3 -m unittest discover -v`
- Full: same, plus `python3 demo.py --method dive` and
  `python3 demo.py --method basesi` (both must print SIMULATION reports).
- By hand: open README.md and check that every stub is labelled and no
  real-model result is claimed.

## Risks

- **The paper numbers get repeated as our results.** Settles it: the demo
  report header always says SIMULATION, and the README separates "the
  papers' numbers" from "this repo's numbers (none yet on a real model)".
- **BaseRSI's inner loop gets faked.** Settles it: it raises
  not-implemented on chat backends instead of pretending; the README
  states what a real implementation needs.
- **A small model is assumed to self-rewrite weights.** Settles it: the
  README and the code both state the 27B-only evidence and forbid the
  claim for Inkling 2 Mini/Small.
- **A real backend is assumed to work untested.** Settles it: HTTP
  backends are labelled UNVERIFIED against live servers in code and README.
- **Model code from a candidate runs unsafely.** Settles it: code tasks
  run in a subprocess with a timeout, never in-process.

## Picks for you

1. First real backend to try: Ollama + quantized 8B open model (suggested
   Qwen3 8B, q4_k_m) — pick, because it is the smallest size DiVE's paper
   actually tested and it runs locally and cheap.
2. Inkling 2 Mini/Small via Tinker or vLLM as the second try, marked as an
   experiment — pick, because it is far smaller than anything in either
   paper and may not show the effect at all.
3. Task set stays at six small tasks until a real-model run proves the loop
   works — pick, because a bigger benchmark costs calls before the loop is
   known to work.

## Cold read

Skipped — Aileen approved building immediately on 8 Dec 2026 ("都试试",
"来试试看"), so the plan was written and built in the same session.
