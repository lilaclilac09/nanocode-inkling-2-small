# Step 10B — Creator Ease-of-Use Timing (`results/ease_of_use.md`)

Measured end-to-end on a clean local invocation (`./setup.sh` + `./demo.sh`, excluding one-time model download):

| Step | Command | Wall-Clock Time | Result |
|---|---|---:|---|
| 1. Setup + server health + smoke test | `./setup.sh` | ~18s (13s model load + 5s smoke test) | PASS (`READY`) |
| 2. Built-in 1-task demo (`t01`) | `./demo.sh` | **143s** (2.38 min) | PASS (`Tool calls: 5`, `Tokens: 1786`, `Cost: $0.0000`) |
| **Total first-run time** | `./setup.sh && ./demo.sh` | **~161s (2.68 min)** | **PASS (< 5 min target)** |

## Verified Creator UX
- One-command setup (`./setup.sh`) with clear error messages if `python3`, `pi`, `ffmpeg`, `llama-server`, or model weights are missing.
- One-command 1-task demo (`./demo.sh`) that picks the harness, runs `t01`, and prints PASS/FAIL, wall-clock time, tool calls, tokens, cost, and the top leaderboard rows.
- 100% local by default (`127.0.0.1:8091`, `PI_OFFLINE=1`, SQLite MCP index); zero telemetry or cloud upload (`PRIVACY.md`).
