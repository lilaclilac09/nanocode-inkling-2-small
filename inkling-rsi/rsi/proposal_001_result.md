# RSI Proposal 001 Result — Decision: **KEEP**

Evaluated on 6 unseen held-out tasks (`eval/heldout_tasks/h01..h06.json`, never used during proposal design) on local CPU `llama.cpp` (`Inkling-2-Mini-IQ4_NL` + real Pi F16 LoRA):

| Task | Type | Before (`H1 / adapter=off`) | After (Proposal 001) | Delta |
|---|---|---|---|---:|
| `h01` | `fix_test` | PASS (67.99s) | `h1/on`: PASS (64.89s) | -3.10s |
| `h02` | `fix_test` | PASS (83.58s) | `h1/on`: PASS (93.20s) | +9.62s |
| `h03` | `tool_use` | PASS (62.14s) | `h1/on`: PASS (55.62s) | -6.52s |
| `h04` | `tool_use` | PASS (84.93s) | `h1/on`: PASS (53.83s) | -31.10s |
| `h05` | `reasoning` | PASS (35.55s) | `h0/off`: PASS (10.99s) | -24.56s |
| `h06` | `reasoning` | PASS (23.31s) | `h0/off`: PASS (9.52s) | -13.79s |

- **Before (`H1/off`):** **6/6 passed (100.0%)**, total time **357.50s**
- **After (Proposal 001):** **6/6 passed (100.0%)**, total time **288.05s** (**-69.45s / 19.4% faster**)
- **Decision:** **KEEP** (100% pass rate preserved while cutting held-out wall-clock latency by 19.4%).
