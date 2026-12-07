#!/usr/bin/env bash
# Built-in 1-task first-run demo (Step 10B: picks harness, runs task, prints pass/fail + time + cost + leaderboard row).
set -euo pipefail
cd "$(dirname "$0")"

echo "=== Inkling RSI Router: 1-Task Demo ==="
TASK="eval/tasks/t01.json"
echo "Task: $TASK (fix failing unit test in math_utils.py)"

ROUTE_JSON=$(python3 router/route.py --task-json "$TASK")
HARNESS=$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d['harness'])" "$ROUTE_JSON")
ADAPTER=$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d['adapter'])" "$ROUTE_JSON")
REASON=$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d['reason'])" "$ROUTE_JSON")

echo "Router chose: harness=$HARNESS, adapter=$ADAPTER ($REASON)"
OUT=$(python3 harness/runner.py --harness "$HARNESS" --adapter "$ADAPTER" --task-json "$TASK")
python3 -c "
import json, sys
r = json.loads(sys.argv[1])
print(f\"Result: {'PASS' if r['passed'] else 'FAIL'} | Time: {r['time_sec']}s | Tool calls: {r['tool_calls']} | Tokens: {r['total_tokens']} | Cost: \${r['cost_usd']:.4f}\")
" "$OUT"

if [ -f results/leaderboard.md ]; then
  echo ""
  echo "Top leaderboard rows:"
  grep -E '^\| (Rank|---|1 |2 |3 )' results/leaderboard.md | head -5
fi
