# RSI Proposal 001 — Light-Route Reasoning to H0 + Pi Adapter ON for Tool/Code Tasks

## Evidence from Step 3–4 Logs
- On the 20 fixed tasks (`results/harness_vs_no_harness.csv`), `H0` (no tools, no thinking) solved all 5/5 single-step reasoning tasks (`t16..t20`) in **9.4–37.1s** vs **25.1–62.7s** on `H1`, because `H0` avoids prefilling tool JSON schemas.
- On the 15 code/tool tasks, `H1` (Pi) with the real `harness-hub/Inkling-2-Mini-pi-adapted` F16 LoRA (`adapter=on`) matched **100.0% pass rate (20/20)** while cutting median task latency from **63.02s** to **56.78s** and total tokens from **18,814** to **17,455**.

## Proposed Change
- Route `needs_tools=false` single-step tasks directly to `H0 (adapter=off)` instead of `H1 (adapter=off)`.
- Enable `adapter=on` by default on `H1` for `needs_tools=true` code/tool tasks.

## Target Metric & Held-Out Test Plan
- Evaluate on 6 unseen held-out tasks (`eval/heldout_tasks/h01..h06.json`, disjoint from the 20 design tasks): 2 `fix_test`, 2 `tool_use`, 2 `reasoning`.
- Keep ONLY if pass rate improves, OR pass rate ties while total wall-clock latency drops.

## Rollback Plan
- Revert `router/routing_table.yaml` to `h1 / adapter=off` for all task types (`git checkout -- router/routing_table.yaml`).
