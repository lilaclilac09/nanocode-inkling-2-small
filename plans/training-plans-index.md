# Training plans index — 2026-12-15

Uniform tags applied 2026-12-15 per Aileen: "把这些计划都统一的去标记一下".
Sequence: 0 verifier gate → 1 swarm smoke → 2 Fireworks skill-to-weights →
3 pi adapter → 4 multi-harness (phase 2). All plans are plan-only; no
spending without her approval per payment.


## How to hand off (added 2026-12-15 at Aileen's request)

These files are REFERENCE / TODO plans written so any coding tool (Devin or
other) can pick them up cold. To hand off: give the tool this index first,
then the one plan file for the step you want built. Each plan carries its own
HANDOFF block with status, acceptance gate, rules, and a ready copy-paste
English prompt. Standing rules for whoever implements: do not push, merge, deploy, spend money, or sign up for anything without Aileen's explicit approval for that step; no Devin attribution anywhere in outputs (no 'Written by Devin', no devin.ai links, no co-author lines); report verified numbers only, flag anything unrun as unrun.
Sequence stays 0 verifier gate -> 1 swarm smoke -> 2 Fireworks
skill-to-weights -> 3 pi adapter -> 4 multi-harness; do not skip the gate.

| # | Plan | Tags | Cost band | Status | Acceptance gate |
|---|------|------|-----------|--------|-----------------|
| 0 | [eval-verifier-canaries-plan-2026-12-15.md](eval-verifier-canaries-plan-2026-12-15.md) | #eval #verifier #canaries #difficulty-filtering #grpo | negligible | branch `plan/eval-verifier-canaries` pushed | four controls pass; mixed-outcome tasks only |
| 1 | Swarm smoke (in [rl-refs-appendix-2026-12-15.md](rl-refs-appendix-2026-12-15.md)) | #references #swarms #multi-agent | ~$50 (2×H200 ~5h) | reference only, not scheduled | pipeline reproduces success/token trend |
| 2 | [skill-to-weights-plan-2026-12-15.md](skill-to-weights-plan-2026-12-15.md) | #training #sft #lora #fireworks #inference-cost | free window to 2027-01-07 | branch `plan/skill-to-weights` pushed; Fireworks setup unconfirmed | adapter within 5 pts of prompt arm, held-out 40+×4 |
| 3 | [inkling-pi-adapter-training-plan-2026-12-15.md](inkling-pi-adapter-training-plan-2026-12-15.md) | #training #grpo #harness-adapter #pi #eval | $100–400 cheap / $300–1,200 preset; budget $250–700 | awaiting her go/no-go | TB2.1 avg@3 ≥ 56.9%, score+tokens+cost, 95% CI |
| 4 | Multi-harness RL (in appendix) | #references #multi-harness | TBD | phase 2 | gain separated from 2.8× token cost |

Repo copies (nanocode-inkling-2-small): `plans/skill-to-weights.md` on
`plan/skill-to-weights`, `plans/eval-verifier-canaries.md` on
`plan/eval-verifier-canaries` — not yet tagged in-repo; tagging them needs a
branch update + push, awaiting her go-ahead.
