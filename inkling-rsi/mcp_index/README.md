# Local MCP Indexing Server (`mcp_index/`)

Indexes repository files, benchmark CSV/MD results, and inference/latency configs into a local SQLite database (`mcp_index/data/index.db`). Zero external vector DB, zero paid API, zero uploads.

## Start command

```bash
python3 mcp_index/server.py
```

## Tools exposed (5 total)

1. `index_repo(path)` — index code, README, configs, harness definitions, LoRA metadata
2. `index_results()` — index every CSV/MD/JSONL in `results/`
3. `index_infra()` — index inference configs, serving commands, latency profiles, infra notes
4. `search_index(query)` — return ranked hits with file path and one-line reason
5. `get_leaderboard()` — return the current script-generated leaderboard from `results/leaderboard.md`
