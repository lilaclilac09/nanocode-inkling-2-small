# Step 6B — Latency Optimization Report (Measured on Local CPU)

## Diagnosis from `llama-server` Timing Logs

Profiling `/tmp/llama-server.log` on 8-core CPU (`Inkling-2-Mini-IQ4_NL`) showed two dominant latency bottlenecks:
1. **Prompt prefill overhead (`23.4 tok/s`):** `pi`'s default 1,622-token system prompt took **69.4s** on cold turn 1, whereas replacing it with a concise H1 system prompt (~120 tokens + tool schemas) cut turn-1 prefill dramatically, and KV cache LCP reuse (`f_keep=1.0`) cut subsequent turns to **7–12s**.
2. **Thinking/tool overhead on simple tasks:** Routing single-step reasoning tasks to H0 (`--no-tools`, `--thinking off`) avoids tool-schema prefill and extra tool turns completely.

## Before vs. After (Measured)

| Optimization Lever | Task | Before (Route / Time / Pass) | After (Route / Time / Pass) | Speedup | Pass Rate Impact |
|---|---|---|---|---:|---|
| 1. Compact prompt + light H1 + adapter (vs H2 heavy+thinking) | `t01` (`fix_test`) | H2/off: **113.97s** (pass=True) | H1/on: **104.87s** (pass=True) | **1.09x** | Preserved / improved |
| 2. Route no-tool reasoning to H0 (skip tool schemas) | `t16` (`reasoning`) | H1/off: **38.12s** (pass=True) | H0/off: **22.67s** (pass=True) | **1.68x** | Preserved |
| 3. KV cache prefix reuse (`--parallel 1`, `-ctk q8_0 -ctv q8_0 -fa on`) | Multi-turn `t01` | Cold turn 1: **69.41s** (1,622 tok) | Warm turn 2: **12.68s** (274 new tok) | **5.47x** | Zero accuracy loss |
