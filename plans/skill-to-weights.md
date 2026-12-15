---
tags: [training, sft, lora, skill-to-weights, fireworks, inkling-2-small, inference-cost]
status: plan-only; branch plan/skill-to-weights pushed to nanocode repo
sequence: 2 of 4 (swarm smoke -> Fireworks skill-to-weights -> pi adapter -> multi-harness)
cost_band: free training window on Fireworks through 2027-01-07; eval cost only
acceptance_gate: adapter within 5 points of prompt arm, held-out 40+ questions x4, score+tokens+cost+latency, 95% CI
depends_on: Fireworks account/key setup (unconfirmed); skill = acceptance evidence closer (locked)
index: training-plans-index-2026-12-15.md
---

> **HANDOFF — REFERENCE / TODO (added 2026-12-15 at Aileen's request)**
> Status: TODO, plan-only (branch `plan/skill-to-weights` pushed to nanocode repo). Any coding tool (Devin or other) picking this up: read `training-plans-index-2026-12-15.md` first, then implement from this file. Acceptance gate: adapter within 5 points of prompt arm on held-out 40+ questions x4, score+tokens+cost+latency together, 95% CI. Rules: do not push, merge, deploy, spend money, or sign up for anything without Aileen's explicit approval for that step; no Devin attribution anywhere in outputs (no 'Written by Devin', no devin.ai links, no co-author lines); report verified numbers only, flag anything unrun as unrun.
>
> Copy-paste prompt for another tool:
> `Read training-plans-index-2026-12-15.md first, then implement the plan in skill-to-weights-plan-2026-12-15.md step by step. Acceptance gate: adapter within 5 points of the prompt arm, held-out 40+ questions x4, score+tokens+cost+latency with 95% CI. Local branch only; do not push/merge/deploy or spend without my explicit approval; no Devin attribution in any output. Report verified numbers and flag anything unrun.`



# Skill-to-weights experiment — plan

Status: PLAN ONLY. No training run, no code, nothing pushed.
Home: `plans/skill-to-weights.md` in `lilaclilac09/nanocode-inkling-2-small`,
on a local branch; push only on Aileen's separate go-ahead.
Written 2026-12-15, in parallel with KeyShield Shipmas work, per Aileen:
"写吧 可以同时做". Placed in the repo the same day on her approval:
"批准：本地处理 nanocode 仓库，放进计划；skill 选验收 closer，门槛 5 分".

## Why this experiment

Fireworks announced on 2026-12-07 that Inkling 2 Small and GLM-5.3-Flash
are free to train on Fireworks through **January 7** (Training SDK 1.2.44
required). Their demonstration: take a skill file, generate training data
by rejection sampling (prompt the base model *with* the skill, keep only
responses that pass the skill's checks), LoRA SFT on those answers *without*
the skill file, then test on held-out requests with no skill file present.

Their numbers:

| Skill | Base, no skill | Base + skill in prompt | SFT adapter, no skill | Input tokens saved / request | Serving cost change |
|---|---|---|---|---|---|
| Caveman (concise answers) | 12.5% | 71.9% | 73.4% | −1,086 | −51% ($81 → $40 per 1M requests) |
| PEP 8 (Python style) | 60.9% | 85.9% | 84.4% | −665 | −42% ($93 → $54 per 1M requests) |

Data scale: 24 training questions → 57 (Caveman) / 76 (PEP 8) kept
examples. Each run, data generation included, took at most 40 minutes and
cost under $2. Their own caveats, which this plan must not repeat silently:
the held-out eval was only 16 questions × 4 samples, scores varied between
runs, and the cost figures are estimates from saved tokens, not billing
records.

The claim under test, in Aileen's terms: harness/skill behaviour can move
from prompt into weights — same behaviour, fewer tokens, lower cost. This
repo already measures the harness with the model fixed (Eval + Acceptance);
this experiment is the complementary arm: fix the behaviour, move where it
lives, and report score and cost together.

## Decisions

Every decision is either made below or marked **pick** for Aileen.

1. **Model: Inkling 2 Small on Fireworks** (made). It is the free-training
   model that matches this repo, and the comparison against her Tinker-side
   LoRA work is the point. GLM-5.3-Flash is out of scope for run 1.
2. **Skill under test: acceptance evidence closer** (picked by Aileen,
   2026-12-15). Candidates considered:
   - **Acceptance evidence closer (chosen)** — every task report ends
     with the eight-field fenced txt block from `ACCEPTANCE.md` §8, fields
     in order, nonempty, `safe to merge` exactly one of the three allowed
     values, no forbidden claims. Why first: the checks are almost entirely
     programmatic (field presence, order, allowed values, forbidden
     phrases), so rejection sampling and held-out scoring need little or no
     judge model; it is also the behaviour this repo already enforces by
     machine check, so a weights version is directly comparable to the
     prompt/rule version.
   - **run_sensors order** — compile, behaviour, style, always in that
     order, never only the last failed sensor; each returns pass or a
     failure message with numbers and a fix. Checks are partly programmatic
     (order, presence of numbers) and partly judgement (is the fix right).
   - **Three-layer explanation format** — rough picture; statistics with
     ranking; hidden machinery. Most judgement-heavy to score; weakest
     programmatic checks. Better as run 2 once the pipeline is proven.
3. **Three arms, same held-out set** (made):
   - Arm A: base Inkling 2 Small, no skill anywhere.
   - Arm B: base + skill file in prompt (the current way).
   - Arm C: LoRA SFT adapter trained as below, no skill file at inference.
4. **Held-out size: 40+ questions** (made, as proposed). Deliberately larger than Fireworks' 16. Four samples per
   question, same sampling settings across arms. Held-out questions are
   written before data generation and never used for training.
5. **Score and cost together, no single headline index** (made). Report per
   arm: pass rate with 95% confidence interval, mean input tokens per
   request, mean output tokens, estimated serving cost per 1M requests at
   Fireworks serverless base-model prices (adapter loading carries no added
   charge under their Specialized Model Inference), and wall-clock latency
   if the API exposes it. Cost is labelled an estimate, with the token
   counts it came from shown next to it.
6. **Tie rule** (made): if Arm C's pass-rate confidence interval overlaps
   Arm B's, the result is reported as a tie on score, and cost/tokens decide
   the practical verdict. No winner declared inside the noise.
7. **Acceptance gate for the experiment** (made; margin picked by Aileen,
   2026-12-15): the adapter counts as "behaviour carried over" if Arm C
   pass rate is within **5 points** of Arm B **and** Arm C mean input
   tokens per request are lower than Arm B by at least the skill file's
   token length minus 10%. Failing the gate is a publishable result, not a
   reason to rerun until it passes; at most one rerun, declared in advance,
   if a run is invalidated by a pipeline bug (not by a disappointing score).
8. **Data generation by rejection sampling with programmatic checks first**
   (made). Prompt base + skill on training questions; keep only responses
   passing every check. Where a check cannot be programmatic, use a judge
   with a written rubric and spot-check a sample by hand; report judge
   agreement on the spot-check. Training prompts have the skill file
   removed; the kept answer is the target.
9. **Training-set size** (made): start from 40–60 training questions,
   target 80–150 kept examples — larger than Fireworks' 57/76, still
   inside a sub-hour run. If rejection rate is so high that kept examples
   fall below 50, stop and report; do not loosen checks to fill the set.
10. **Capability-degradation probe** (made): a small fixed set of general
    questions unrelated to the skill (10–15), run on Arm A and Arm C.
    Report both scores; a drop is reported, not hidden. This guards the
    "taught the skill, broke the model" failure.
11. **Where results live** (made): a results note in this repo next to the
    Eval + Acceptance material, with raw per-question outcomes kept, so any
    number in a post can be traced to its rows. Public write-up only after
    Aileen accepts the numbers.
12. **Fireworks account / SDK setup: pick.** Free training needs the latest
    Training SDK (1.2.44) and presumably a Fireworks account/API key.
    Who creates the account and where the key lives is Aileen's call; no
    key is pasted into chat or committed. If account setup blocks, the
    fallback is the same design on Tinker (paid, her existing balance) —
    pick only if Fireworks setup fails.

## Steps

Each step is one handoff with a checkable "Done when". No step starts
before the previous step's Done-when is evidenced.

### Step 1 — Skill choice and checks written down
Write the chosen skill as a standalone skill file (if it does not already
exist in that form) and its checks as an explicit list, each check labelled
programmatic or judge-scored, with the judge rubric written out.
Done when: the check list for the acceptance evidence closer exists in
the repo working tree with every check labelled.

### Step 2 — Question sets frozen
Write training questions (40–60) and held-out questions (40+), plus the
10–15 degradation-probe questions. Held-out and probe sets are frozen and
hashed/recorded before any generation.
Done when: three question files exist, held-out/probe marked frozen, and no
held-out question appears in the training set (checked mechanically by
exact-match and eyeballed for near-duplicates).

### Step 3 — Baseline arms measured
Run Arm A and Arm B on the held-out set (4 samples/question). Score with
the Step 1 checks; record tokens and cost inputs per request.
Done when: per-question raw outcomes for A and B are saved, with pass
rates, confidence intervals, and token means computed from those rows.

### Step 4 — Rejection-sampling data generation
Generate candidate answers on training questions with base + skill; keep
only full-pass responses; strip the skill from training prompts.
Done when: kept-example count and rejection rate are reported, kept set is
80–150 examples (or the stop-and-report rule in Decision 9 has fired), and
a hand spot-check of at least 10 kept examples is recorded.

### Step 5 — LoRA SFT on Fireworks (free window)
Train the adapter on Inkling 2 Small via Fireworks Training SDK 1.2.44,
inside the free window ending January 7. Record training configuration,
duration, and actual charge (expected: free; report what the bill shows,
not what the announcement promised).
Done when: an adapter exists, its training run record is saved, and the
charge is evidenced from the account, not assumed.

### Step 6 — Adapter arm measured
Run Arm C on the identical held-out set, same sampling settings, no skill
file. Run the degradation probe on Arm A and Arm C.
Done when: Arm C raw outcomes are saved in the same format as Step 3, and
probe scores for A and C are recorded.

### Step 7 — Verdict against the gate
Apply Decision 6 (tie rule) and Decision 7 (acceptance gate). Produce the
comparison table: score with intervals, tokens, estimated cost, latency,
probe delta. State plainly whether the behaviour carried over.
Done when: the table exists, every number traces to saved raw rows, and
the verdict sentence follows the pre-declared gate rather than post-hoc
framing.

### Step 8 — Write-up draft for Aileen
Draft the public post/note: same behaviour, prompt vs weights, score and
cost together, small-sample caveats stated, failures counted. Nothing
posted without her approval of the exact text.
Done when: draft exists and Aileen has accepted, edited, or shelved it.

## Schedule

- KeyShield Shipmas (live link by 19 Dec PT) and Roblox assessments
  (19 Dec 20:00 Shanghai) come first; this plan is written in parallel,
  execution is not.
- 20–22 Dec: Steps 1–3 (checks, question sets, baselines).
- 23–29 Dec: Steps 4–5 (data generation, training run) — deliberately
  well before the January 7 free-window deadline, leaving buffer for one
  declared rerun if a pipeline bug invalidates the first run.
- 30 Dec – 3 Jan: Steps 6–8 (adapter eval, verdict, write-up draft).
- Hard stop: if training has not happened by 5 Jan, escalate to Aileen the
  same day; do not let the free window lapse silently.

## Risks

- **Reward hacking / check gaming.** Rejection sampling keeps whatever
  passes the checks, including degenerate answers that satisfy form
  without substance (e.g. an evidence closer with empty-but-nonempty
  fields). Mitigation: checks include substance floors where programmatic
  (minimum content per field, forbidden-claim list), hand spot-check in
  Step 4, and held-out scoring uses the same checks so gaming shows up as
  a score/cost result, not hidden.
- **Capability degradation.** SFT on a narrow behaviour can erode general
  ability. Mitigation: Decision 10 probe, reported either way.
- **Small-sample variance.** 40 questions × 4 samples is better than 16 × 4
  but still small; intervals will be wide and ties likely. Mitigation:
  pre-declared tie rule; no winner inside noise; report intervals, not
  just point scores.
- **Judge bias** where checks are judge-scored. Mitigation: programmatic
  checks preferred (a reason the evidence closer is recommended), written
  rubric, hand spot-check with agreement reported.
- **Cost-estimate drift.** Fireworks' −51%/−42% are estimates from saved
  tokens, excluding training and unrecorded reasoning tokens. Mitigation:
  label estimates as estimates, show token counts, report actual training
  charge separately.
- **Free-window / account friction.** SDK version, account, or key setup
  could eat the buffer. Mitigation: Step 5 scheduled in December, 5 Jan
  escalation, Tinker fallback as a pick.
- **Skill leakage into held-out.** Near-duplicate questions would inflate
  Arm C. Mitigation: freeze and de-duplicate in Step 2 before generation.
- **Overclaiming from one skill.** One skill carrying over does not prove
  all harness behaviour does. Mitigation: write-up scopes the claim to the
  tested skill; run 2 (a judgement-heavy skill) is named as future work,
  not assumed.

## Picks: decided and open

Decided by Aileen, 2026-12-15: skill = acceptance evidence closer;
acceptance-gate margin = within 5 points of the prompt arm; held-out
size stays 40+ as proposed.

Still open:

1. Fireworks account/key setup: who creates it, where the key lives;
   Tinker fallback yes/no if setup blocks.
2. Push: this plan is on a local branch; pushing the branch (and any
   later PR) needs her separate go-ahead.
