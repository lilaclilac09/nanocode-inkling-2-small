#!/usr/bin/env bash
# One-command setup for Inkling RSI Router (Step 10B: <5 min excluding model download).
set -euo pipefail
cd "$(dirname "$0")"

fail() { echo "Setup failed: $*" >&2; exit 1; }

echo "[1/4] Checking Python, Node, Pi CLI, curl, and ffmpeg..."
command -v python3 >/dev/null || fail "Missing python3. Install Python 3.10+."
command -v node >/dev/null || fail "Missing node. Install Node.js for Pi."
command -v pi >/dev/null || fail "Missing pi CLI. Run: npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.8.0"
command -v curl >/dev/null || fail "Missing curl. Install curl."
command -v ffmpeg >/dev/null || fail "Missing ffmpeg. Install ffmpeg."

echo "[2/4] Checking Python packages (pyyaml, mcp)..."
python3 -c "import yaml, mcp" 2>/dev/null || fail "Run: python3 -m pip install pyyaml mcp"

echo "[3/4] Checking local llama-server and pinned Inkling 2 Mini GGUF weights..."
MODEL_FILE="${INKLING_MODEL_FILE:-$HOME/models/Inkling-2-Mini-IQ4_NL.gguf}"
LORA_FILE="${INKLING_LORA_FILE:-$HOME/models/Inkling-2-Mini-pi-adapted-lora-F16.gguf}"
LLAMA_BIN="${LLAMA_SERVER_BIN:-$HOME/llama.cpp/build/bin/llama-server}"

missing=0
[ -s "$MODEL_FILE" ] && [ -r "$MODEL_FILE" ] || {
  echo "Missing base GGUF at $MODEL_FILE. Set INKLING_MODEL_FILE to the local Inkling 2 Mini IQ4_NL GGUF." >&2
  missing=1
}
[ -s "$LORA_FILE" ] && [ -r "$LORA_FILE" ] || {
  echo "Missing Pi LoRA GGUF at $LORA_FILE. Set INKLING_LORA_FILE to the local Pi-adapted F16 LoRA GGUF." >&2
  missing=1
}
[ "$missing" -eq 0 ] || exit 1

health_url=http://127.0.0.1:8091/health
ready() { curl -fsS --max-time 2 "$health_url" 2>/dev/null | grep '"ok"' >/dev/null; }
if ! ready; then
  [ -x "$LLAMA_BIN" ] || fail "llama-server not found at $LLAMA_BIN. Build llama.cpp v1.1.1 or set LLAMA_SERVER_BIN."
  log_dir="${INKLING_STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/inkling-rsi}"
  mkdir -p "$log_dir"
  echo "Starting local llama-server on 127.0.0.1:8091 (private, localhost-only)..."
  nohup "$LLAMA_BIN" \
    -m "$MODEL_FILE" \
    --lora "$LORA_FILE" \
    --lora-init-without-apply \
    --host 127.0.0.1 --port 8091 \
    -c 8192 -t 8 --parallel 1 \
    -ctk q8_0 -ctv q8_0 -fa on \
    --alias inkling-2-mini \
    > "$log_dir/llama-server.log" 2>&1 &
  server_pid=$!
  for i in $(seq 1 60); do
    ready && break
    kill -0 "$server_pid" 2>/dev/null || fail "llama-server exited; inspect $log_dir/llama-server.log."
    sleep 1
  done
  ready || fail "llama-server did not become ready at $health_url; inspect $log_dir/llama-server.log."
fi

echo "[4/4] Running inference smoke test..."
python3 eval/smoke_test.py
echo "READY — run ./demo.sh to try a 1-task demo."
