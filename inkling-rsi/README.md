# Inkling RSI Router

A local, private routing system for Inkling 2 Mini and multi-harness workflows that picks the lightest harness that passes your task, benchmarks adapters and LoRA patches on a script-generated leaderboard, and indexes all results locally via MCP. Everything runs on your own machine by default with zero telemetry or cloud uploads.

## Quick start (under 5 minutes, excluding model download)

1. **Setup (checks dependencies & local inference):**
   ```bash
   ./setup.sh
   ```
2. **Run the 1-task demo (picks harness, runs task, shows pass/fail, time, cost, leaderboard row):**
   ```bash
   ./demo.sh
   ```
   The demo runs the live RSI path. It executes the selected route, tries one
   heavier route after a verification failure or harness timeout, and stops on
   infrastructure errors. Only give it trusted task definitions: Pi and shell
   verifiers run with the local user's permissions. Run one live evaluation at a
   time; llama-server's adapter scale is shared across requests.
3. **Run on your own task:**
   ```bash
   python3 router.py --model Inkling-2-Mini --task-type terminal-bench --budget balanced
   ```
   Or in money-save mode:
   ```bash
   python3 router.py --model GLM-5.2 --task-type general --money-save
   ```

---

## Live RSI policy and latency

```sh
python3 live.py run --task-json eval/tasks/t01.json
python3 live.py latency
python3 live.py promote --policy /path/to/proposed-policy.json
python3 live.py rollback
```

State and attempt logs live under `INKLING_STATE_DIR` (default
`${XDG_STATE_HOME:-$HOME/.local/state}/inkling-rsi`). Three consecutive successful
fallbacks followed by a successful lighter primary are recorded as a
de-escalation; these observations never silently rewrite the active policy.
A candidate policy is a JSON object keyed by task type; for example,
`{"reasoning":{"harness":"h0","adapter":"off","escalation_harness":"h1","escalation_adapter":"off"}}`.
Promotion reruns the checked-in held-out tasks on both policies with alternating
order, requires no previously passing task to regress and lower total wall time,
and saves the paired evidence. Rollback restores the last policy.

`python3 eval/smoke_test.py` measures cold-prefix (cache disabled) and warm-prefix
TTFT, and reports decode tokens/sec from server timing or token usage; missing
token timing is reported as unavailable. `live.py latency` reports p50/p95 for
full jobs including fallbacks. Each attempt logs adapter switch, verification,
total harness time and the Pi startup proxy (process launch to first JSON
event, unavailable if no event appears).

Start with stable prompt prefixes and one slot (`--parallel 1`) to reuse the KV
cache. Benchmark `-ctk q8_0 -ctv q8_0 -fa on` against default cache precision
before keeping it. On a CUDA-enabled llama.cpp installation with adequate VRAM,
benchmark layer offload with `-ngl N`, increasing `N` within the memory budget.
These are upstream llama.cpp settings; there are no model kernels in this repo.

### Reproduce a latency comparison

Start a CUDA-enabled `llama-server` with the checkpoint and offload settings
that fit your GPU. Use the same weights, alias, context size, prompt, and
token limit for both runs and change one server setting at a time (e.g. KV
cache precision). Wait for `/health` to return ready before each command; run
without other clients or adapter switches. From this directory:

```sh
prompt='List the integers from 1 to 32, separated by commas.'
# Run against the baseline server.
python3 eval/benchmark.py inference --model inkling-2-mini --prompt "$prompt" \
  --runs 100 --warmup 5 --max-tokens 128 --cache-prompt --output before.json
# Restart with the one candidate setting, then rerun the same workload.
python3 eval/benchmark.py inference --model inkling-2-mini --prompt "$prompt" \
  --runs 100 --warmup 5 --max-tokens 128 --cache-prompt --output after.json
```

Omit `--cache-prompt` on **both** runs for the no-prefix-cache workload. JSON
contains raw measured samples and nearest-rank p50/p95/p99 for time to first
token, end-to-end request latency, and decode tokens/sec. Warmup requests are
excluded; missing throughput samples are not counted as zero. Record the
server commands, model revision and GPU alongside the reports. Check prompt,
tool-call, and JSON quality with `python3 eval/smoke_test.py` before treating a
latency improvement as a win.

**Verified locally (synthetic CPU tests):** The replay test excludes one
warmup and, over 100 injected TTFT samples, returns p50/p95/p99 of 50/95/99
seconds as expected. These inputs are intentionally synthetic, not model
latencies. Reproduce with `python3 -m pytest -q tests/test_live.py -k benchmark`
from this directory.

For hosted Inkling 2 Small with `TINKER_API_KEY` set, run from this directory
with `requests` and `pyyaml` installed:

```sh
python3 eval/benchmark_tinker.py --runs 30 --warmup 2 --output tinker-connections.json
python3 eval/benchmark_tinker.py --runs 30 --warmup 2 \
  --candidate-model "$TINKER_SAMPLER_CHECKPOINT" --output tinker-adapter.json
```

The first command alternates fresh and reused HTTP connections on the same
base model. The second alternates base and adapter on the same connection pool.
Both report request-observed TTFT, time to first answer text, total latency,
and effective output tokens/sec (server-reported output tokens divided by
request time). This is not GPU decode throughput: the hosted endpoint or
network can buffer streamed events. Check raw answers and token counts before
comparing the distributions.

**Verified with hosted Inkling 2 Small (2026-12-12):** The connection A/B
command returned the exact requested list in all 60 measured responses.
The fresh-connection baseline had TTFT p50/p95/p99 of
**0.492/1.221/1.708 s**, end-to-end **1.071/1.881/2.132 s**, and effective
throughput **117.6/153.7/156.7 tokens/s**. These are measurements from one
client and region, not a device-level performance claim.

## How a harness works (in plain words)

- A harness is the loop around the model. The model alone only writes text.
- **Step 1:** You give it a task.
- **Step 2:** The model picks a tool (read a file, run a command, edit code).
- **Step 3:** The harness runs that tool for real and feeds the result back.
- **Step 4:** The model picks the next tool. Repeat until it answers without a tool, or hits a limit.
- Around the loop: sensors (compile check, behaviour check, style check), caps (max steps, max time, max cost), memory (what it remembers), and the router below.

---

## Harness Leaderboard v0.1.16 Router (`router.py`)

Verified numbers from Harness Leaderboard v0.1.16 (All models, All efforts, 112K trials, $37,489 total):

| Harness | Macro % | Terminal-Bench % | DeepSWE % | $/trial | $/solve |
|---|---:|---:|---:|---:|---:|
| Copilot CLI | 53.2% | 63.6% | 42.7% | $0.40 | $0.82 |
| OpenCode | 52.9% | 60.3% | 45.5% | $0.36 | $0.76 |
| Kimi Code | 52.3% | 60.5% | 44.1% | $0.43 | $0.91 |
| mini-swe-agent | 51.9% | 61.2% | 42.6% | $0.41 | $0.92 |
| Grok Build | 51.7% | 58.0% | 45.4% | $0.46 | $1.07 |
| DeepSeek Harness | 51.3% | 56.2% | 46.4% | $0.39 | $0.89 |
| Pi | 51.1% | 59.5% | 42.8% | $0.37 | $0.79 |
| ZCode | 51.0% | 58.8% | 43.2% | $0.39 | $0.90 |
| Claude Code | 50.7% | 58.1% | 43.3% | $0.44 | $1.04 |
| Cline | 50.4% | 61.0% | 39.9% | $0.33 | $0.76 |
| Hermes Agent | 49.9% | 56.2% | 43.7% | $0.42 | $0.93 |
| Codex | 49.9% | 61.9% | 37.8% | $0.36 | $0.77 |
| OpenHands SDK | 48.0% | 58.4% | 37.7% | $0.26 | $0.67 |
| oh-my-pi | 47.7% | 54.0% | 41.3% | $0.53 | $1.29 |
| Antigravity CLI | 46.8% | 51.9% | 41.8% | $0.61 | $3.75 |
| OpenClaw | 46.4% | 52.4% | 40.4% | $0.26 | $0.78 |
| Reasonix | 46.0% | 57.4% | 34.6% | $0.37 | $1.00 |
| Qwen Code | 44.6% | 54.2% | 35.1% | $0.36 | $0.90 |
| fx | 43.4% | 51.8% | 35.0% | $0.40 | $1.11 |
| Mistral Vibe | 41.2% | 48.9% | 33.5% | $0.24 | $0.69 |

### Standard Router Rules (in order)

1. If model is **Inkling**, use **Pi** (24.5% macro, ahead of Copilot CLI 23.1% and OpenCode 21.3%). If a Pi adapter is available, use **Pi + adapter**.
2. Else if task is **Terminal-Bench / shell / terminal**, use **Copilot CLI** (63.6% Terminal-Bench).
3. Else if task is **DeepSWE / real repo**, use **DeepSeek Harness** (46.4% DeepSWE), fallback **OpenCode** (45.5%).
4. Else if **cost matters most** (`budget=low`), use **OpenHands SDK** ($0.67/solve), fallback **OpenClaw** ($0.78) or **Cline** ($0.76).
5. Else if **highest score matters most**, use **Copilot CLI** (53.2% macro).
6. Every routing decision is logged to `results/router_decisions.jsonl`.

### Money-Save Mode (`--money-save` / `mode="money-save"`)

1. Default: **OpenHands SDK** ($0.67/solve, $0.26/trial, cheapest on the board).
2. If OpenHands SDK fails twice on the same task: switch to **OpenClaw** ($0.78/solve, $0.26/trial).
3. Real repo task with small extra budget: **OpenCode** ($0.76/solve, 52.9% macro).
4. Model is Inkling: **Pi** ($0.79/solve, 24.5% macro).
5. Never used in money-save mode: **Antigravity CLI** ($3.75/solve), **oh-my-pi** ($1.29), **Grok Build** ($1.07), **Claude Code** ($1.04).
6. Cap every run: max 3 attempts, max $1.00 per task, stop and report if hit.

## More docs

- `PRIVACY.md` — private-by-default guarantees and one-command local data deletion
- `harness/README.md` — H0 / H1 / H2 harness levels
- `mcp_index/README.md` — local MCP indexing server
- `REPORT.md` — full benchmark report and leaderboard analysis
- `STATUS.md` & `DECISIONS.md` — run checklist and engineering choices
