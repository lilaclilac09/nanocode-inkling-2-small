# DECISIONS — Inkling RSI Routing System

Every default or engineering choice not fully specified in the prompt is logged here with rationale.

## D001 — Subdirectory placement inside `auto-research-framework`
- **Choice:** Place the new system under `inkling-rsi/` inside `lilaclilac09/auto-research-framework` on branch `devin/1796566314-inkling-rsi-router`.
- **Why:** `auto-research-framework` is the only repo on this machine that references Inkling and LoRA evals, and keeping all new deliverables in `inkling-rsi/` avoids breaking existing `loop.py`, `tasks/`, and `runs/`.

## D002 — Local inference stack: `llama.cpp` v1.1.1 + official GGUFs on CPU
- **Choice:** Serve `ggml-org/Inkling-2-Mini-GGUF` (`Inkling-2-Mini-IQ4_NL.gguf`, 17.63 GB, rev `0bdc580634ceac4c4d921f452777bf44228de9af`) and `harness-hub/Inkling-2-Mini-pi-adapted-GGUF` (`Inkling-2-Mini-pi-adapted-lora-F16.gguf`, 27 MB, rev `610e917bb610be98cbfd0873ad1f28c56775cea5`) using `llama-server` built from `llama.cpp` tag `v1.1.1` (commit `1579b02545274244eb159d204218d8dfab37baf0`) on CPU (8 vCPU, 31 GB RAM).
- **Why:** This VM has no GPU (user declined GPU attachment) and 31 GB RAM. `Inkling-2-Mini` is a 26B-total / ~3B-active MoE model; `IQ4_NL` (17.63 GB) fits cleanly in 31 GB RAM with room for KV cache and OS, whereas BF16 (52 GB) and Q8_0 (27.8 GB) do not leave enough headroom. `llama.cpp` is explicitly documented on the `harness-hub/Inkling-2-Mini-pi-adapted` model card as a supported serving path with `--lora`.
- **Note:** The model card notes that lower-bit quants can drift from the BF16 weights on which the LoRA was trained; this is recorded honestly in `REPORT.md`.

## D003 — Hardware & environment blockers logged honestly (no substitutions)
- **Inkling 2 Small:** `thinkingmachines/Inkling-2-Small` is 594 GB in BF16 and 178 GB even in its smallest `UD-IQ1_M` GGUF, exceeding this VM's 31 GB RAM and 104 GB free disk. Marked `BLOCKED` — not substituted.
- **Strong reference model:** No external API keys (`list_secrets` returned empty; no API keys in env) and no pre-installed large local model exist on this VM. Downloading a new large model is disallowed by spec. Marked `BLOCKED` — not substituted.
- **Video LoRA patches (WARM, HOLLYWOOD):** No Inkling video LoRA weights exist in this repo or environment (only `evals/lora_eval.py` pointing to an absent `/home/hatch/workspace/inkling-recap`). The LoRA router (`lora_router/`), rubric (`eval/rubric.md`), 6 fixed briefs, and `NONE` (base/ffmpeg neutral cut) path are built and tested; WARM and HOLLYWOOD weight inference is marked `BLOCKED` — never faked.

## D004 — Harness implementation: one runner (`harness/runner.py`), three YAML configs (`h0.yaml`, `h1.yaml`, `h2.yaml`)
- **Choice:** Use `@earendil-works/pi-coding-agent` v1.8.0 (installed globally, invoked with `PI_OFFLINE=1` and `--no-session --mode json`) as the single execution engine behind `harness/runner.py --harness h0|h1|h2`.
  - **H0 (No harness / Freehand):** `--tools bash --no-context-files --no-extensions --no-skills --no-prompt-templates --no-mcp` + minimal 1-line system prompt. Bare model + one shell tool, zero scaffolding.
  - **H1 (Light harness / Pi):** Default Pi 4 tools (`read,bash,edit,write`), `--no-context-files --no-extensions --no-skills --no-mcp`. Standard Pi coding assistant prompt.
  - **H2 (Heavy harness / Claude Code-style):** Full Pi tool set (`read,bash,edit,write,grep,find,ls`) + preloaded project map & task conventions injected via `--append-system-prompt`.
- **Why:** Directly uses the real `pi` CLI that `Inkling-2-Mini-pi-adapted` was trained for, keeps all three harnesses as pure YAML config differences on one runner, and emits structured JSONL events for exact tool-call, token, and step accounting.

## D005 — Reasoning effort & turn budgets for CPU timebox
- **Choice:** Start with `--thinking low` (or `off` for latency profiling) and a 15-turn / 180-second per-task timeout so 20 tasks x 4 conditions can complete within the 45-minute per-experiment cap on CPU. Exact settings are pinned in `harness/h*.yaml` and verified during Step 1 smoke test before Step 3 begins.

## D006 — Privacy defaults
- **Choice:** `privacy.share` defaults to `false` in `config.yaml`; `PI_OFFLINE=1` is always exported by `harness/runner.py`; `llama-server` binds strictly to `127.0.0.1`; MCP index uses local SQLite in `mcp_index/data/index.db`. No external calls after initial model download.
