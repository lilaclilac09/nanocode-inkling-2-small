---
tags: [training, grpo, harness-adapter, inkling-2-mini, pi, eval]
status: plan-only, awaiting Aileen go/no-go (no spending)
sequence: 3 of 4 (swarm smoke -> Fireworks skill-to-weights -> pi adapter -> multi-harness)
cost_band: $100-400 effort-none h200x2; $300-1200 preset 4xB200; planning budget $250-700
acceptance_gate: Terminal-Bench 2.1 avg@3 >= 56.9% released adapter, score+tokens+cost together, 95% CI
depends_on: eval-verifier-canaries filtering; HF Jobs bucket/login or Modal port
index: training-plans-index-2026-12-15.md
---

> **HANDOFF — REFERENCE / TODO (added 2026-12-15 at Aileen's request)**
> Status: TODO, plan-only, awaiting Aileen's go/no-go. Any coding tool (Devin or other) picking this up: read `training-plans-index-2026-12-15.md` first, then implement from this file. Acceptance gate: Terminal-Bench 2.1 avg@3 >= 56.9% with score+tokens+cost reported together, 95% CI. Rules: do not push, merge, deploy, spend money, or sign up for anything without Aileen's explicit approval for that step; no Devin attribution anywhere in outputs (no 'Written by Devin', no devin.ai links, no co-author lines); report verified numbers only, flag anything unrun as unrun.
>
> Copy-paste prompt for another tool:
> `Read training-plans-index-2026-12-15.md first, then implement the plan in inkling-pi-adapter-training-plan-2026-12-15.md step by step. Acceptance gate: TB2.1 avg@3 >= 56.9%, score+tokens+cost together with 95% CI. Local branch only; do not push/merge/deploy or spend without my explicit approval; no Devin attribution in any output. Report verified numbers and flag anything unrun.`


# Inkling-2-Mini pi Harness Adapter — Own Training Plan + Cost Estimate

Prepared 2026-12-15 at Aileen's request: plan and costs first, she decides whether to run. No spending, no signups made.

## Goal

Train her own pi harness adapter for Inkling-2-Mini and match or beat the released adapter:
Terminal-Bench 2.1 avg@3 44.2% (base) → 56.9% (released pi-adapted, step 100), pass@3 56.2 → 70.8%, output tokens −40%.
Differentiator: her verifier-canaries filtering (four-control canaries + difficulty filtering from plans/eval-verifier-canaries.md) applied to the task pool before training — the released run filtered always-solved tasks; hers additionally screens verifier reliability. That is the publishable delta, not just a rerun.

Reference: TRL recipe, Inkling-2-Mini pi preset (LoRA attention-only r32 α64, experts frozen, lr 2e-5, 8 rollouts/task, tool-efficiency bonus + length penalty on solved rollouts, effort high, temp 1.0, 65,536 window, b200x4; effort-none variant h200x2, 32,768 window). Nanbeige recipe lesson: stop early (step 40 of a 100-step schedule) and filter tasks by difficulty/reliability before training.
Index check 2026-12-15: 8 models listed (Nanbeige4.3-3B, Qwen4-35B-A3B, Inkling-2-Mini, Qwen3.8-Flash-Next, Qwen3.8-27B, LFM2.5-24B-A2B, LFM3-1.7B, TwIL-8B); all r32 LoRA, 8 rollouts; Inkling is the only one with six harnesses released.

## Routes

### Route A — HF Jobs, pi-adapted preset (b200x4, 65k window)
Closest to released run. Recipe warns presets have not run as written on HF Jobs (released runs: vLLM TP on 2 GPUs + trainer on 2, on B300s). HF Jobs price list checked 2026-12-15: H200 $5.00/GPU-hr, 2×H200 $10/hr, 4×H200 $20/hr, billed per minute; B200 not on the Jobs list found (B200 $9.25/hr appears on HF Endpoints AWS list) — b200x4 availability/price on Jobs must be confirmed in her account before budgeting precisely.

### Route B — HF Jobs, effort-none (h200x2, 32k window)
Cheaper, scripted path. $10/hr. Effort none + smaller window will likely score below the released high-effort adapter; good as a pipeline smoke + canaries-filter A/B at small scale, not as the headline run.

### Route C — Modal, she runs it herself (token stays on her MacBook)
Modal list rates checked 2026-12-15 (Dec 2026 rate card): H100 SXM $4.29/hr, H200 $4.99/hr, B200 $7.49/hr per GPU, CPU/memory extra, per-second billing, region pin multiplies 1.15–1.75×, preemptible by default. 4×B200 ≈ $29.96/hr GPU-only; 2×H200 ≈ $9.98/hr; 2×H100 ≈ $8.58/hr (80GB — window may shrink vs H200).
Caveat: recipe launchers target HF Jobs/SLURM + HF Sandboxes for Harbor tasks; Modal route means porting launcher + sandbox task execution herself — engineering time, not just GPU money. Modal balance: memory says $30 budget / $4.79 left (Nov) — UNVERIFIED current state; she must check. Either way it does not cover a full run; top-up = payment, her approval click.

## Cost scenarios (training wall-clock is the unknown; recipe gives no runtime)

Eval is known: Terminal-Bench 2.1 full ≈ 1h job, SWE-bench Pro hard-51 ≈ 2h job, per checkpoint evaluated.

| Route | $/hr | 10h train | 20h train | 40h train | + eval (TB+SBP, 2 ckpts) |
|---|---|---|---|---|---|
| A b200x4 (Modal-rate proxy) | ~$30 | $300 | $600 | $1,200 | ~$180 |
| B h200x2 HF Jobs | $10 | $100 | $200 | $400 | ~$60 |
| C Modal 2×H200 | ~$10+CPU | ~$110 | ~$220 | ~$440 | ~$66 |
| C Modal 4×B200 | ~$30+CPU | ~$330 | ~$660 | ~$1,320 | ~$198 |

Planning number: budget $250–700 for a serious attempt (Route B smoke first ~$100–200, then Route A/C headline if smoke works). Nanbeige processed 159.8M tokens by step 40 on h200x8 — order-of-magnitude only, different model.

## Prerequisites
- HF account with Jobs pay-as-you-go credits + a private bucket (BUCKET) for runs/evals; hf CLI login. (Route A/B)
- Modal: check balance, decide top-up; she deploys from her MacBook. (Route C)
- Task pool: pi_adapted_tasks (1,431) minus canaries-screened unreliable/always-pass/always-fail; keep filtered list + screening report as evidence.
- TRL main bcd020ca, transformers 5.24.0, vLLM nightly — pinned by recipe launcher.

## Schedule
After Shipmas (19 Dec PT) and Roblox (19 Dec 20:00 Shanghai). Late Dec alongside Fireworks skill-to-weights (free window ends 7 Jan): smoke run first (Route B, few steps), headline run only if smoke + eval loop verified. Do not start headline run before eval harness reproduces base 44.2% ± CI.

## Acceptance gate
- Primary: TB2.1 avg@3 ≥ 56.9% (match) — claim "beat" only if 95% CI excludes 56.9 or paired task wins are decisive.
- Together, never alone: output tokens/solved task (target ≤ released −40% vs base), training $ and wall-clock, SWE-bench Pro hard-51 as secondary.
- Report base, released adapter, and hers side by side, same harness/effort/temp; failures counted.

## Risks
- Preset untested as written on HF Jobs; first run may burn hours on launcher/sandbox issues — smoke first, cap spend per attempt, her approval per payment.
- Effort-none results not comparable to released high-effort numbers.
- Modal porting effort + preemption on long GRPO runs; checkpoint every 10 steps mitigates.
- UltraTerminal rows seen earlier were quarantine_only / not training-admissible in the public viewer — confirm training task list admissibility before training on it.
- Score variance: 87–89 TB tasks, avg@3 — small deltas are noise; CI gate above.
# RL references appendix — draft for the pi-adapter training plan

Prepared 2026-12-15 evening, after Aileen sent the Training Swarms post and the
RL Environments Guide. Draft only: not merged into the training plan, not pushed
anywhere. She decides.

## The connection that changes the picture

The Multi-Harness RL guide (the natural next read after the RL Environments
Guide) is co-authored by **Joel Niklaus** — the same person who runs the
Harness Leaderboard and whom Aileen approved emailing on 2026-12-15 (send
failed on Gmail auth, nothing sent). So today's three links and the leaderboard
outreach are one thread, not four.

## Three references, ranked for her late-December queue

### 1. Training Swarms (HF blog, 2026-11-26) — run first, it is the cheap smoke test
https://huggingface.co/blog/training-swarms
- 4 agents share one Qwen3-0.6B policy, each privately holds a number 1–99,
  team wins if at least one submits all four sorted. Reward = success ×
  (1 − 0.25 × token share of a 36,864-token team allowance); no bonus for
  messaging itself.
- 75 GRPO updates: success 6.6% → 82.3%, tokens/team ~12,827 → ~8,026
  (−37.4%); held-out checkpoint 75 solved 26/32 (81.25%).
- Reproduction: TRL `async_grpo_s3_aggregation` on HF Jobs, 2×H200, ~5h, ~$50.
- Caveats (authors' own): the untrained best-of-8 comparison (37.5% at ~103k
  tokens) uses training problems, and the synthetic task cannot by itself
  prove cooperation beats one agent at equal budget.
- Judgement: this is the pipeline smoke test before pi-adapter money —
  async GRPO + score-and-cost reward, $50 instead of $250–700, and it
  produces a postable number. It does not replace the pi run.

### 2. RL Environments Guide (Adithya S Kolavi) — map, not a run
https://huggingface.co/spaces/AdithyaSK/rl-environments-guide
- Every framework is the same five parts: tasks, harness, reward, rollout
  collection, trainer. Framework choice follows her existing stack; no FOMO.
- Judgement: keep as the map. Her verifier-canaries work is the thin spot on
  that map (is the reward itself trustworthy), which is exactly her delta.

### 3. Multi-Harness RL guide — phase 2, after the pi-only run
https://huggingface.co/spaces/FineEnvs/multi-harness-rl
- Same weights, different harness: LFM2.5-2.6B solved 62.1% under one coding
  agent and 33.2% under another. Training one policy across four harnesses
  (OpenCode, Claude Code, Codex, Mini-SWE-Agent) via an OpenEnv capture proxy
  + Harbor tasks + TRL async GRPO lifted held-out pass@1 42.2% → 54.2%.
- Caveat worth her standard: the multi-harness run processed ~451M training
  tokens vs ~162M for the single-harness run (2.8× exposure), so the gain is
  not yet separated from simply training on more tokens. Score without cost
  again — her canaries + cost accounting is the fix.
- Judgement: do not switch the December plan to multi-harness. Pi-only first
  (comparable to the released 44.2% → 56.9%, cheapest headline), multi-harness
  as the follow-up once she has her own adapter numbers.

## Suggested late-December order
1. Swarm reproduction (~$50, ~5h) — pipeline + reward-design smoke test.
2. Fireworks skill-to-weights (free window ends 2027-01-07).
3. Pi adapter smoke (Route B h200x2), then headline only if base reproduces.
4. Multi-harness variant — only after 3 produces her own numbers.

## Joel outreach draft — one correction before any send
The 2026-12-14 draft says "In my Pi adapter, Terminal-Bench 2.1 moved
44.2% → 56.9%". That is the **released** adapter's published number, not hers
yet (confirmed 2026-12-15 from the TRL recipe page). Sending it as-is would
misclaim. Corrected opening line, if she wants it:

> Hi Joel — I work on harness adapters for Inkling 2 Mini. The released Pi
> adapter's Terminal-Bench 2.1 move (44.2% → 56.9%, tokens −40%) is the bar I
> am training against, with verifier-reliability screening added to the task
> pool. Your multi-harness guide and the leaderboard's score+cost+time
> reporting are the standard I am building to.

Nothing sent. Gmail sending still needs fixing, or she sends it herself.
