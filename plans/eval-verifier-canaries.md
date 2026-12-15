# Eval verifier canaries + difficulty filtering — plan

Status: PLAN ONLY. No code, no training run, nothing pushed.
Intended home: `plans/eval-verifier-canaries.md` in
`lilaclilac09/nanocode-inkling-2-small`, local branch
`plan/eval-verifier-canaries`; push only on Aileen's separate go-ahead.
Written 2026-12-15 per Aileen: verification and benchmark are the important
part — "加进去" (add it in).

## Why this plan exists

The harness is only as good as its measurement. Two failure modes decide
whether any Eval + Acceptance number in this repo means anything:

1. **The verifier (判卷人) can be gamed.** If deleting tests, editing
   reward files, or submitting the unfixed checkout earns credit, training
   teaches cheating and the score rises while capability does not.
2. **The benchmark (考场) can be empty of signal.** Tasks the base model
   always solves and tasks it never solves both give GRPO zero advantage
   variance; leaked or eval-overlapping tasks give inflated scores.

TRL's OpenEnv coding-task pipeline is a worked reference for fixing both
before training, not after. This plan imports its two gates — four-control
verifier canaries and mixed-outcome difficulty filtering — into this repo's
Eval + Acceptance design, alongside the RRSI acceptance gate, the
Terminal-Bench 2.1 + DeepSWE ruler, and Flex-RSI splits.

## Source facts (TRL, fetched 2026-12-15)

Source: https://trl-lib-trl-recipes.static.hf.space/guides/openenv-coding-tasks/index.html
"RL Environment Pipeline" — prepare verifiable coding tasks for TRL's
`AsyncGRPOTrainer` with OpenEnv. Before training, confirm two things: the
verifier separates valid fixes from broken checkouts, and the base model
gets a mix of passes and failures so GRPO has learning signal.

Task pool:

- 871 tasks in `final_v1`: 847 Hub tasks (490 Python + 227 Go from
  SWE-smith bug injection, 130 SWE-Gym issue repairs) screened for training
  eligibility, duplicates, repository caps, and eval-repo overlap; plus 24
  Tasksmith tasks generated from merged PRs covering underrepresented
  skills (filesystem operations, HTTP streaming, serialization).
- 463 of 871 had complete base-model scores; the 177 with both successful
  and failed attempts form the `final_best_v1` shortlist.
- Caveat from the source: repository caps and eval-repo exclusions applied
  to the Hub selection only; three Tasksmith tasks share the `cattrs`
  repository with DeepSWE and must be excluded if evaluating on DeepSWE.

Verifier controls (per task, before admission):

| Trial | Reward | What it tests |
|---|---|---|
| Reference repair | 1 | The intended repair can earn full credit |
| Reference replay | 1 | A second trial gives the same score |
| No edit | 0 | Leaving the bug in place loses credit |
| Original bug, deleted tests, stale reward | 0 each | These three submissions cannot collect credit |

These controls prove an unchanged checkout fails and tampering with tests
or reward files cannot collect credit. They do not test a plausible
partial repair (fixing subqueries while breaking other SQL expressions);
the source recommends adding domain-specific partial-fix canaries.

Difficulty filter:

- Scoring protocol: Qwen3.8-27B on the broken checkout with oracle and
  grading assets withheld, temperature 0.7, thinking disabled, up to 48
  turns and 1,800 s per attempt, 4 or 8 valid attempts per task.
  Provider/sandbox errors leave a task incomplete, not scored zero.
- Of 463 scored tasks: 123 zero solves, 163 always solved, 177 mixed.
- Rule: drop all-pass and all-fail tasks; keep mixed-outcome only.
  Re-score when base model, harness, or generation budget changes —
  four attempts give a noisy pass-rate estimate.

Training ablation (32 tasks, LoRA, TRL `AsyncGRPOTrainer`, one 8× H200 job,
up to 48 model calls per attempt, binary verifier rewards):

| Run and task selection | First five steps | Last five steps | Checkpoint step |
|---|---|---|---|
| Unvalidated (24 accepted, 8 rejected by the gate) | 63.8% | 67.1% | 40 |
| Validated (32 accepted, no difficulty labels) | 56.2% | 70.4% | 50 |
| Unqualified (32 accepted, all or zero attempts solved) | 60.2% | 63.1% | 25 |
| Qualified (validated + difficulty-filtered) | 62.4% | 81.2% | 50 |

Qualified vs validated at step 50: +10.8 points of training reward from
difficulty filtering alone; qualified vs unvalidated: +14.1 points at the
last window. The model did not change; the measurement and task selection
did. Source caveats, which this plan must not repeat silently: published
rows still mark training admission as `false`; corpus-wide leakage and
alternative-solution audits remain open; transfer to Terminal-Bench 2.1
requires a separate held-out evaluation; two runs timed out early
(steps 48 and 26), so last-window comparisons are not all at equal steps.

## Decisions

Every decision is either made below or marked **pick** for Aileen.

1. **Canaries gate admission, not just reporting** (made). A task whose
   verifier fails any of the four controls is excluded from training and
   from the ruler until fixed. This is the RRSI leakage screen made
   concrete: RRSI asks "could this gain be leakage or noise?"; the canary
   set answers it per task, before any run.
2. **Four controls minimum, partial-fix canary required** (made). Reference
   fix = 1, second valid solution = 1, no edit = 0, and the three cheat
   submissions (original bug resubmitted, deleted tests, stale reward
   file) = 0 each. Plus at least one domain partial-fix canary per task
   family: a plausible fix that breaks something else must score 0 (or
   strictly less than 1 under partial credit — see pick 3).
3. **Reward shape: binary first** (pick). TRL used binary verifier rewards.
   Binary is harder to game and matches the canary table exactly. Partial
   credit only where a task family demonstrably needs gradient, and then
   canaries must bound it: partial fix < reference, cheats = 0.
   Recommendation: binary for run 1.
4. **Difficulty filter on the actual training configuration** (made).
   Score candidate tasks with the same base model, harness, temperature,
   and attempt budget that training will use; keep mixed-outcome tasks
   only. Minimum 4 valid attempts per task, 8 where budget allows.
   Infrastructure errors are logged separately and never counted as
   zero-reward attempts.
5. **Re-score triggers** (made). Any change to base model, harness
   adapter, or generation budget invalidates difficulty labels; re-score
   before the next training run. Labels carry the config hash they were
   measured under.
6. **Benchmark hygiene** (made). Exclude eval-repository overlap between
   training tasks and every ruler (Terminal-Bench 2.1, DeepSWE v1.1,
   SWE-bench Pro); cap tasks per repository so one repo cannot dominate;
   deduplicate near-identical tasks; keep hidden inputs hidden — grading
   assets and oracle solutions never enter model context, per the
   RSI-Exam hidden-input lesson already in the Eval design.
7. **Composition with existing rulers** (made). Terminal-Bench 2.1 +
   DeepSWE v1.1 remain the headline ruler (model fixed, harness measured,
   score and cost together); Flex-RSI dev/validation/test splits decide
   promotion, test touched once at the end. Canaries and difficulty
   filtering govern the *training* task pool and any *internal* eval set;
   they never tune against the headline ruler. Transfer claims require a
   held-out ruler result, exactly as TRL's caveat states.
8. **Skill-to-weights reuse** (made). The acceptance-closer experiment
   (`plans/skill-to-weights.md`) uses the same pattern at small scale:
   programmatic checks are its verifier, and its held-out set must include
   canary responses (missing field, wrong field order, forbidden claim,
   stale copied block) that must all fail, plus mixed-difficulty prompts
   so neither arm saturates.
9. **Numbers reported every run** (made). Canary pass/fail per control;
   tasks admitted / rejected by canaries; difficulty distribution
   (zero / mixed / always) with attempt counts; training reward first vs
   last window with checkpoint step; held-out ruler score and cost
   together; infrastructure failures counted separately. No number
   without its denominator.

## Steps

Each step is one handoff with a checkable "Done when". No code in this
plan; implementation follows Aileen's go-ahead per step.

1. **Inventory the current task pool and verifiers.**
   List every internal eval/training task, its verifier, and whether
   grading assets are withheld from model context.
   Done when: a table exists with one row per task and no task lacks a
   named verifier.
2. **Author canaries per task family.**
   For each family: reference fix, second valid solution, no edit, three
   cheat submissions, one partial-fix canary.
   Done when: every admitted task has all seven artefacts, or is marked
   excluded with the missing artefact named.
3. **Run the canary gate.**
   Execute all controls in fresh sandbox workspaces; record rewards.
   Done when: admitted tasks show 1 / 1 / 0 / 0 / 0 / 0 and partial-fix
   < 1; every failure is either fixed and re-run or the task is excluded.
4. **Difficulty-score the surviving pool.**
   Base model + current harness, temperature and budget matching the
   planned training run, 4–8 valid attempts per task, oracle withheld.
   Done when: every surviving task is labelled zero / mixed / always with
   attempt counts, and infra errors are listed separately, not as zeros.
5. **Freeze the qualified set.**
   Mixed-outcome, canary-passing, hygiene-screened (eval-repo overlap,
   per-repo caps, dedup) tasks only; record config hash and freeze date.
   Done when: the frozen set is versioned and any later change creates a
   new version, never edits in place.
6. **Train / evaluate against the frozen set.**
   GRPO or harness-adapter training on the qualified set; promotion
   decided on Flex-RSI validation, headline claim only on the held-out
   ruler (Terminal-Bench 2.1 + DeepSWE), score and cost together.
   Done when: the run report contains every number in Decision 9 and the
   evidence closer from `ACCEPTANCE.md` §8.
7. **Write up honestly, including failures.**
   Publishable either way: if qualified-set training does not beat the
   unvalidated baseline on held-out transfer, that is the result.
   Done when: a draft exists with canary, difficulty, and transfer
   numbers, and nothing is posted without Aileen's approval.

## Risks

- **Canary theatre**: controls pass but a smarter cheat exists. Mitigate
  with partial-fix canaries per family and by treating any suspicious
  reward jump as a verifier bug until proven otherwise.
- **Difficulty-label noise**: 4 attempts is a coarse estimate; borderline
  tasks will be mislabelled. Mitigate with 8 attempts where budget allows
  and by reporting label confidence, not just the label.
- **Overfitting to the qualified set**: filtering selects tasks the
  current harness half-solves; gains may not transfer. Mitigate with the
  held-out ruler rule in Decision 7 — no transfer claim without it.
- **Leakage through shared repositories**: training tasks from a ruler's
  repository inflate scores silently (TRL's `cattrs`/DeepSWE note).
  Mitigate with Decision 6 overlap exclusion, checked mechanically.
- **Cost of scoring**: difficulty scoring is 4–8 rollouts per candidate
  task before training starts. Budget it explicitly; it is cheaper than
  training on unqualified tasks, per the ablation gap (81.2% vs 67.1%).

## Open picks for Aileen

1. Reward shape for run 1: binary (recommended) or partial credit.
2. Difficulty attempts per task: 4 (TRL minimum) or 8 (less label noise,
   double scoring cost).
3. Whether the first qualified-set run is GRPO training or a harness-adapter
   eval-only pass, given the Shipmas/Roblox deadlines this week.
