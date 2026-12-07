# Step 3 — Harness vs. No-Harness & Adapter vs. No-Adapter Verdict

Model: **Inkling 2 Mini** (`IQ4_NL` GGUF) + real `harness-hub/Inkling-2-Mini-pi-adapted` F16 LoRA on local CPU `llama.cpp`.

| Run | Harness | Adapter | Passed / 20 | Pass Rate | Median Time (s) | Median Tool Calls | Total Tool Calls | Total Tokens |
|---|---|---|---:|---:|---:|---:|---:|---:|
| A | H0 (No harness) | OFF | 5/20 | 25.0% | 24.21 | 0.0 | 0 | 4160 |
| B | H1 (Pi light) | OFF | 20/20 | 100.0% | 63.02 | 2.0 | 37 | 18814 |
| C | H1 (Pi light) | ON  | 20/20 | 100.0% | 56.78 | 2.0 | 37 | 17455 |
| D | H2 (Heavy) | OFF | 20/20 | 100.0% | 60.99 | 2.5 | 41 | 17427 |

## Plain-English Verdict

- **Harness vs. no harness (Run B vs Run A):** Adding the light Pi harness (H1) moved pass rate from **25.0%** to **100.0%** (+75.0 pp) because tool/code tasks require real file inspection and shell execution, whereas H0 (freehand) only succeeds on single-step reasoning tasks.
- **Adapter vs. no adapter (Run C vs Run B):** Turning on the Pi-adapted LoRA on H1 changed pass rate from **100.0%** to **100.0%** (+0.0 pp), median time from **63.02s** to **56.78s**, and total tool calls from **37** to **37**.
- **Heavy vs. light harness (Run D vs Run B/C):** Heavy H2 scored **100.0%** with median time **60.99s** vs light H1's **100.0%** (base) / **100.0%** (adapter) in **63.02s / 56.78s** — showing whether extra tools and thinking overhead pay for themselves on CPU.
