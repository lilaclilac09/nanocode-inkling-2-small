# Privacy — Private by Default

This tool is built for individual creators, video editors, and small teams running on their own machine or account.

## What stays local (default)

By default (`privacy.share: false` in `config.yaml`, `PI_OFFLINE=1` in the harness runner, and `127.0.0.1` binding on the local inference server):

- Your models, LoRA patches, videos, code, prompts, tasks, results, leaderboard, and MCP SQLite index (`mcp_index/data/index.db`) stay strictly on your machine.
- **No telemetry, no analytics, no auto-uploads, no public leaderboard submission, and no automatic share links.**
- No outbound API calls send your code, prompts, videos, or results anywhere.
- No secrets, API keys, or tokens are written to `results/`, `mcp_index/data/`, logs, or `REPORT.md`.

## What can leave (only with explicit opt-in)

- Nothing leaves during normal runs after models are downloaded.
- Initial model/adapter downloads from Hugging Face happen only when you run setup to fetch pinned GGUF weights locally.
- Any future sharing or cloud feature requires an explicit opt-in flag (`--share` or setting `privacy.share: true` in `config.yaml`), which defaults to **OFF** and is logged in `DECISIONS.md` if ever enabled.

## Delete all local data and the index in one command

```bash
rm -rf results/ mcp_index/data/index.db router/decision_log.jsonl
```
