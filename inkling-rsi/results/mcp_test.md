# Step 8 — Local MCP Indexing Server Verification (`results/mcp_test.md`)

- `index_repo('.')`: `{"indexed_repo_files": 53, "db": "/home/ubuntu/repos/auto-research-framework/inkling-rsi/mcp_index/data/index.db"}`
- `index_results()`: `{"indexed_result_entries": 221, "db": "/home/ubuntu/repos/auto-research-framework/inkling-rsi/mcp_index/data/index.db"}`
- `index_infra()`: `{"indexed_infra_files": 6, "db": "/home/ubuntu/repos/auto-research-framework/inkling-rsi/mcp_index/data/index.db"}`
- `get_leaderboard()`: returned 36 lines from `results/leaderboard.md`.

## 3 Required Retrieval Questions

### Q: Which harness won on task 7?

- `results/mcp_test.md` (`results`, score=80): # Step 8 — Local MCP Indexing Server Verification (`results/mcp_test.md`)
- `results/leaderboard.md` (`results`, score=72): ## Harnesses, Adapter, and Routed System
- `results/harness_vs_no_harness.csv#row56` (`results`, score=70): task_id=t16 task_type=reasoning model=Inkling-2-Mini harness=h1 adapter=on passed=True timed_out=False time_min=0.5312 time_sec=31.87 tool_c
- `results/harness_vs_no_harness.csv#row57` (`results`, score=70): task_id=t17 task_type=reasoning model=Inkling-2-Mini harness=h1 adapter=on passed=True timed_out=False time_min=0.7846 time_sec=47.08 tool_c
- `results/harness_vs_no_harness.csv#row58` (`results`, score=70): task_id=t18 task_type=reasoning model=Inkling-2-Mini harness=h1 adapter=on passed=True timed_out=False time_min=0.5283 time_sec=31.7 tool_ca

### Q: Which LoRA patch worked best on warm briefs?

- `results/mcp_test.md` (`results`, score=107): # Step 8 — Local MCP Indexing Server Verification (`results/mcp_test.md`)
- `results/leaderboard.md` (`results`, score=99): | 1 | Inkling-2-Mini / h1 / adapter=on | 20 | 20 | 100.0% | 3.0 | 0.9464 | 2.0 | $0.0000 |
- `results/leaderboard.csv#row14` (`results`, score=91): rank=14 category=lora_warm route=video:warm | NONE model=Inkling-video harness=local-cut adapter_or_patch=NONE runs=2 passed=0 pass_rate_pct
- `eval/run_all.py` (`repo`, score=90): #!/usr/bin/env python3
- `results/lora_decisions.jsonl` (`results`, score=85): {"brief_id": "b01", "brief_type": "warm", "brief": "Cut a 4-second sunset caf\u00e9 vlog intro with warm golden-hour atmosphere, gentle stor

### Q: What is the fastest route that still passes?

- `results/mcp_test.md` (`results`, score=90): - `README.md` (`repo`, score=45): A local, private routing system for Inkling 2 Mini and multi-harness workflows that picks the lightest har
- `results/leaderboard.md` (`results`, score=86): **Ranking rule:** Pass rate first (higher is better), then median steps to correct answer (fewer is better), then median time (lower is bett
- `eval/run_all.py` (`repo`, score=63): import statistics
- `eval/build_leaderboard.py` (`repo`, score=62): 1. Pass rate (higher is better)
- `results/leaderboard.csv#row2` (`results`, score=59): rank=2 category=routed_system route=Inkling-2-Mini / ROUTER (lightest+escalate) model=Inkling-2-Mini harness=routed adapter_or_patch=dynamic
