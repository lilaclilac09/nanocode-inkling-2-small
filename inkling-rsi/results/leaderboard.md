# Leaderboard (Script-Generated from CSVs)

**Ranking rule:** Pass rate first (higher is better), then median steps to correct answer (fewer is better), then median time (lower is better), then median cost (lower is better). A route that is fast but fails never ranks above a route that passes.

## Harnesses, Adapter, and Routed System

| Rank | Route | Runs | Passed | Pass Rate % | Median Steps | Median Time (min) | Median Tool Calls | Median Cost ($) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Inkling-2-Mini / h1 / adapter=on | 20 | 20 | 100.0% | 3.0 | 0.9464 | 2.0 | $0.0000 |
| 2 | Inkling-2-Mini / ROUTER (lightest+escalate) | 20 | 20 | 100.0% | 3.0 | 0.9464 | 2.0 | $0.0000 |
| 3 | Inkling-2-Mini / h2 / adapter=off | 20 | 20 | 100.0% | 3.0 | 1.0165 | 2.5 | $0.0000 |
| 4 | Inkling-2-Mini / h1 / adapter=off | 20 | 20 | 100.0% | 3.0 | 1.0503 | 2.0 | $0.0000 |
| 5 | Inkling-2-Mini / h0 / adapter=off | 20 | 5 | 25.0% | 1.0 | 0.4035 | 0.0 | $0.0000 |

## Models Status (Cross-Model)

| Model | Status | Notes |
|---|---|---|
| Inkling 2 Mini | MEASURED | Official IQ4_NL GGUF + real `harness-hub/Inkling-2-Mini-pi-adapted` F16 LoRA on local CPU `llama.cpp` |
| Inkling 2 Small | BLOCKED | 594 GB BF16 / 178 GB smallest GGUF exceeds VM 31 GB RAM & 104 GB disk |
| Reference Upper-Bound Model | BLOCKED | No API key or pre-installed large model available; downloading new large model disallowed |

## Video LoRA Patches (per brief type)

| Brief Type | Patch | Status | Runs | Passed | Pass Rate % | Style Match (0–5) | Quality (0–5) | Median Time (min) | Cost ($) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| hollywood | WARM | BLOCKED | 2 | 0 | 0.0% | 0.0 | 0.0 | 0.0 | $0.0000 |
| hollywood | HOLLYWOOD | BLOCKED | 2 | 0 | 0.0% | 0.0 | 0.0 | 0.0 | $0.0000 |
| hollywood | NONE | DONE | 2 | 0 | 0.0% | 2.0 | 5.0 | 0.00137 | $0.0000 |
| neutral | NONE | DONE | 2 | 2 | 100.0% | 5.0 | 5.0 | 0.00134 | $0.0000 |
| neutral | WARM | BLOCKED | 2 | 0 | 0.0% | 0.0 | 0.0 | 0.0 | $0.0000 |
| neutral | HOLLYWOOD | BLOCKED | 2 | 0 | 0.0% | 0.0 | 0.0 | 0.0 | $0.0000 |
| warm | WARM | BLOCKED | 2 | 0 | 0.0% | 0.0 | 0.0 | 0.0 | $0.0000 |
| warm | HOLLYWOOD | BLOCKED | 2 | 0 | 0.0% | 0.0 | 0.0 | 0.0 | $0.0000 |
| warm | NONE | DONE | 2 | 0 | 0.0% | 2.0 | 5.0 | 0.00144 | $0.0000 |

