#!/usr/bin/env bash
# Built-in 1-task first-run demo (Step 10B: picks harness, runs task, prints pass/fail + time + cost + leaderboard row).
set -euo pipefail
cd "$(dirname "$0")"

echo "=== Inkling RSI Router: 1-Task Demo ==="
TASK="eval/tasks/t01.json"
echo "Task: $TASK (fix failing unit test in math_utils.py)"

STATUS=0
OUT=$(python3 live.py run --task-json "$TASK") || STATUS=$?
if [ -z "$OUT" ]; then exit "$STATUS"; fi
python3 -c "
import json, sys
r = json.loads(sys.argv[1])
print(f\"Router: {r['reason']} | Final route: {r['harness']}/{r['adapter']} | Fallback: {r['escalated']}\")
print(f\"Result: {'PASS' if r['passed'] else 'FAIL'} | Time: {r['time_sec']}s | Tool calls: {r['tool_calls']} | Tokens: {r['total_tokens']} | Cost: \${r['cost_usd']:.4f}\")
for a in r['attempts']:
    if not a['passed']:
        print(f\"{a['harness']}/{a['adapter']}: {a['error']}\")
" "$OUT"

if [ -f results/leaderboard.md ]; then
  echo ""
  echo "Top leaderboard rows:"
  grep -E '^\| (Rank|---|1 |2 |3 )' results/leaderboard.md | head -5
fi
exit "$STATUS"
