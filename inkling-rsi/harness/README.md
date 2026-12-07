# Harness Definitions (H0 / H1 / H2)

One runner (`harness/runner.py --harness h0|h1|h2`) drives `@earendil-works/pi-coding-agent` v1.8.0 (with `PI_OFFLINE=1` and `--no-session --mode json`) using three fixed YAML configs.

| Level | Name | Config | Tools Given | Context Preloaded | Expected Cost / Latency Trade-off |
|---|---|---|---|---|---|
| **H0** | No harness / Freehand | `harness/h0.yaml` | `bash` only (1 tool) | None (1-line minimal prompt) | Lowest prompt tokens and fastest TTFT; relies on the model alone to inspect and edit via shell commands. |
| **H1** | Light harness / Pi | `harness/h1.yaml` | `read`, `bash`, `edit`, `write` (4 tools) | Standard Pi system prompt only | Balanced prompt size and tool ergonomics; default for Inkling 2 Mini (especially with the Pi LoRA adapter). |
| **H2** | Heavy harness (Claude Code-style) | `harness/h2.yaml` | `read`, `bash`, `edit`, `write`, `grep`, `find`, `ls` (7 tools) | Preloaded directory tree + file listing + structured inspect-plan-verify prompt | Highest prompt tokens and slowest TTFT/latency, reserved for escalation when H0 and H1 fail. |
