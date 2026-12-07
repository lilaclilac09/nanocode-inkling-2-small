# Step 1 — Inference Smoke Test Results

Engine: `llama.cpp` `v1.1.1` (`1579b0254527`) on CPU (8 vCPU, 31 GB RAM, no GPU).
Base GGUF: `ggml-org/Inkling-2-Mini-GGUF` / `Inkling-2-Mini-IQ4_NL.gguf` (`0bdc580634ce`).
Pi Adapter: `harness-hub/Inkling-2-Mini-pi-adapted-GGUF` / `Inkling-2-Mini-pi-adapted-lora-F16.gguf` (`610e917bb610`).

| Model | Loads | Prompt | Tool Call | Structured JSON | TTFT | Tokens/sec | Peak RSS | Verdict |
|---|---|---|---|---|---:|---:|---:|---|
| Inkling 2 Mini (base, IQ4_NL) | yes | PASS | PASS | PASS | 1.70s | 8.30 | 27.73 GB | PASS |
| Inkling 2 Mini + Pi adapter (F16 LoRA) | yes | PASS | PASS | PASS | 1.60s | 8.62 | 27.76 GB | PASS |
| Inkling 2 Small (thinkingmachines/Inkling-2-Small) | no (BLOCKED) | BLOCKED | BLOCKED | BLOCKED | — | — | — | BLOCKED: 594 GB BF16 / 178 GB smallest GGUF exceeds VM 31 GB RAM & 104 GB free disk |
| Reference Upper-Bound Model | no (BLOCKED) | BLOCKED | BLOCKED | BLOCKED | — | — | — | BLOCKED: no API key or pre-installed large model in environment; downloading new large model disallowed |

