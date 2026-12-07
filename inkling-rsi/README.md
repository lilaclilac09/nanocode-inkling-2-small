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
3. **Run on your own task:**
   ```bash
   python3 router.py --model Inkling-2-Mini --task-type terminal-bench --budget balanced
   ```
   Or in money-save mode:
   ```bash
   python3 router.py --model GLM-5.2 --task-type general --money-save
   ```

---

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
