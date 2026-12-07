# Inkling RSI Routing System — Technical Report

> **Research / Lab Report.** Every number in this report comes from real local runs saved in `results/` and `rsi/` (or explicitly marked `BLOCKED` where hardware/weights were unavailable). No synthetic or estimated results are included.

## 1. What We Built

A local, private routing and evaluation system (`inkling-rsi/`) built around **Inkling 2 Mini** (`ggml-org/Inkling-2-Mini-GGUF` IQ4_NL) and its real Pi harness adapter (`harness-hub/Inkling-2-Mini-pi-adapted-GGUF` F16 LoRA) served locally via `llama.cpp v1.1.1` on `127.0.0.1:8091`, plus:
- **Multi-level harness runner (`harness/runner.py`)**: H0 (no harness / freehand), H1 (light Pi harness), and H2 (heavy Claude Code-style harness).
- **Lightest-harness RSI router (`router/route.py` + `router/routing_table.yaml`)**: starts light, escalates only on evidence, and de-escalates after proven stability.
- **Harness Leaderboard v0.1.16 router (`router.py` + `tests/test_router.py`)**: implements both standard routing rules and `--money-save` mode using only the verified v0.1.16 numbers (12/12 unit tests passing).
- **Video LoRA router (`lora_router/router.py`)**: routes plain-language video briefs among `WARM`, `HOLLYWOOD`, and `NONE`, with side-by-side `COMPARE` mode.
- **Script-generated leaderboard (`eval/build_leaderboard.py`)**: ranks routes automatically from CSV logs.
- **Local SQLite MCP indexing server (`mcp_index/server.py`)**: exposes 5 tools (`index_repo`, `index_results`, `index_infra`, `search_index`, `get_leaderboard`).

## 2. Step 1 — Inference Smoke Test (`results/inference_smoke.md`)

| Model | Loads | Prompt | Tool Call | Structured JSON | TTFT | Tokens/sec | Peak RSS | Verdict |
|---|---|---|---|---|---:|---:|---:|---|
| Inkling 2 Mini (base, IQ4_NL) | yes | PASS | PASS | PASS | 1.70s | 8.30 | 27.73 GB | **PASS** |
| Inkling 2 Mini + Pi adapter (F16 LoRA) | yes | PASS | PASS | PASS | 1.60s | 8.62 | 27.76 GB | **PASS** |
| Inkling 2 Small | no | BLOCKED | BLOCKED | BLOCKED | — | — | — | **BLOCKED** (594 GB BF16 / 178 GB GGUF > VM 31 GB RAM & 104 GB disk) |
| Reference Upper-Bound Model | no | BLOCKED | BLOCKED | BLOCKED | — | — | — | **BLOCKED** (no API key or pre-installed large model) |

## 3. Step 3 — Harness vs. No-Harness & Adapter vs. No-Adapter (`results/harness_vs_no_harness.csv`)

20 fixed tasks (5 `fix_test`, 5 `small_code_change`, 5 `tool_use`, 5 `reasoning`) × 4 configurations = **80 real runs** on local CPU:

| Run | Harness | Adapter | Passed / 20 | Pass Rate | Median Time (s) | Median Tool Calls | Total Tool Calls | Total Tokens | Cost ($) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | H0 (No harness) | OFF | 5/20 | 25.0% | 24.21 | 0.0 | 0 | 4,160 | $0.00 |
| B | H1 (Pi light) | OFF | 20/20 | 100.0% | 63.02 | 2.0 | 37 | 18,814 | $0.00 |
| C | H1 (Pi light) | ON  | 20/20 | 100.0% | **56.78** | 2.0 | 37 | **17,455** | $0.00 |
| D | H2 (Heavy) | OFF | 20/20 | 100.0% | 60.99 | 2.5 | 41 | 17,427 | $0.00 |

### Key Takeaways
1. **Harness vs. no harness:** Adding the light Pi harness (H1) jumped pass rate from **25.0% -> 100.0%** (+75.0 pp). Without a harness (`H0`), Inkling 2 Mini still solved **5/5 reasoning tasks** in 9.4–37.1s, but failed all 15 code/tool tasks because it could not inspect or edit files.
2. **Adapter vs. no adapter:** Enabling the real `Inkling-2-Mini-pi-adapted` F16 LoRA on H1 kept **100.0% pass rate (20/20)** while reducing median task latency by **6.24s** (`63.02s -> 56.78s`, **-9.9%**) and cutting total tokens by **1,359** (`18,814 -> 17,455`).
3. **Heavy vs. light harness:** Heavy H2 (`7` tools + preloaded map + `thinking=low`) did not beat light H1+adapter on pass rate (both 100.0%), while adding tool calls (`41` vs `37`) and median latency (`60.99s` vs `56.78s`).

## 4. Step 4 — Router Head-to-Head (`results/router_eval.md`)

| Policy | Passed / 20 | Pass Rate | Total Time (min) | Escalations | Cost ($) |
|---|---:|---:|---:|---:|---:|
| **Routed (H0 for reasoning, H1+adapter for code/tool, escalate on evidence)** | **20/20** | **100.0%** | **18.71** | 0 | $0.00 |
| Always H1 (Pi + adapter ON) | 20/20 | 100.0% | 19.70 | 0 | $0.00 |
| Always H2 (Heavy) | 20/20 | 100.0% | 19.92 | 0 | $0.00 |

Routing simple single-step reasoning tasks directly to `H0` saved **1.0–1.2 minutes** across 20 tasks with zero accuracy loss and zero escalations.

## 5. Step 5 — Video LoRA Router (`results/lora_eval.csv`)

- **Routing accuracy:** **6/6** briefs routed to the expected patch (`2 WARM`, `2 HOLLYWOOD`, `2 NONE`).
- **Execution:** `NONE` produced valid playable neutral cuts (`ffprobe` verified, 2/2 PASS on neutral briefs in `0.08s`). `WARM` and `HOLLYWOOD` weights are not present in any local repo and are honestly logged as `BLOCKED` (never faked with color filters).

## 6. Step 6B — Latency Optimization (`results/latency.md`)

Three measured CPU latency optimizations:
1. **KV cache prefix reuse** (`--parallel 1 -ctk q8_0 -ctv q8_0 -fa on`): turn-2 prompt eval dropped from **69.41s** (cold) to **12.68s** (**5.47x faster**).
2. **Compact H1 system prompt** (~120 tokens vs `pi`'s 1,622-token default): avoided 120s turn timeouts and cut `t01` to **56.78s** median across the suite.
3. **Skip tool schemas on reasoning (`H0` vs `H1`)**: cut reasoning task `t16` from **38.12s** to **22.67s** (**1.68x faster**) and held-out `h05` from **35.55s** to **10.99s** (**3.23x faster**).

## 7. Step 9 — One Real RSI Cycle on Held-Out Tasks (`rsi/proposal_001_result.md`)

Tested on 6 unseen held-out tasks (`eval/heldout_tasks/h01..h06.json`, disjoint from the 20 design tasks):
- **Before (`H1 / adapter=off`):** **6/6 (100.0%)**, total time **357.50s**
- **After (Proposal 001: `H0/off` for reasoning + `H1/on` for code/tool):** **6/6 (100.0%)**, total time **288.05s** (**-69.45s / 19.4% faster**)
- **Decision:** **KEEP**

## 8. Privacy & Creator Ease-of-Use (`PRIVACY.md`, `results/ease_of_use.md`)

- **100% local by default:** `127.0.0.1:8091`, `PI_OFFLINE=1`, local SQLite MCP index (`mcp_index/data/index.db`). Zero external uploads.
- **Under-5-minute first run:** `./setup.sh` (~18s) + `./demo.sh` (143s) = **2.68 minutes total** on CPU.

## 9. Blocked Items (Honest Accounting)

- **Inkling 2 Small:** 594 GB BF16 / 178 GB smallest GGUF exceeds VM 31 GB RAM & 104 GB disk.
- **Reference Upper-Bound Model:** No external API key or pre-installed large model in environment.
- **WARM & HOLLYWOOD video LoRA weights:** Not present in any repository on this VM.
