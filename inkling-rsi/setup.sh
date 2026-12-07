#!/usr/bin/env bash
# One-command setup for Inkling RSI Router (Step 10B: <5 min excluding model download).
set -euo pipefail
cd "$(dirname "$0")"

echo "[1/4] Checking Python, Node, Pi CLI, and ffmpeg..."
command -v python3 >/dev/null || { echo "Missing python3. Install Python 3.10+ and re-run ./setup.sh."; exit 1; }
command -v pi >/dev/null || { echo "Missing pi CLI. Run: npm install -g --ignore-scripts @earendil-works/pi-coding-agent"; exit 1; }
command -v ffmpeg >/dev/null || { echo "Missing ffmpeg. Install ffmpeg and re-run ./setup.sh."; exit 1; }

echo "[2/4] Checking Python packages (pyyaml, mcp)..."
python3 -c "import yaml, mcp" 2>/dev/null || pip install -q pyyaml mcp

echo "[3/4] Checking local llama-server and pinned Inkling 2 Mini GGUF weights..."
MODEL_FILE="${INKLING_MODEL_FILE:-$HOME/models/Inkling-2-Mini-IQ4_NL.gguf}"
LORA_FILE="${INKLING_LORA_FILE:-$HOME/models/Inkling-2-Mini-pi-adapted-lora-F16.gguf}"
LLAMA_BIN="${LLAMA_SERVER_BIN:-$HOME/llama.cpp/build/bin/llama-server}"

if [ ! -x "$LLAMA_BIN" ]; then
  echo "llama-server not found at $LLAMA_BIN. Build llama.cpp v1.1.1 or set LLAMA_SERVER_BIN."
  exit 1
fi
if [ ! -f "$MODEL_FILE" ]; then
  echo "Model file not found at $MODEL_FILE. Run: hf download ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-IQ4_NL.gguf --local-dir ~/models"
  exit 1
fi

if ! curl -sf http://127.0.0.1:8091/health >/dev/null 2>&1; then
  echo "Starting local llama-server on 127.0.0.1:8091 (private, localhost-only)..."
  nohup "$LLAMA_BIN" \
    -m "$MODEL_FILE" \
    --lora "$LORA_FILE" \
    --lora-init-without-apply \
    --host 127.0.0.1 --port 8091 \
    -c 8192 -t 8 --parallel 1 \
    -ctk q8_0 -ctv q8_0 -fa on \
    --alias inkling-2-mini \
    > /tmp/llama-server.log 2>&1 &
  echo $! > /tmp/llama-server.pid
  for i in $(seq 1 60); do
    if curl -sf http://127.0.0.1:8091/health | grep -q '"ok"'; then
      break
    fi
    sleep 1
  done
fi

echo "[4/4] Running inference smoke test..."
python3 eval/smoke_test.py
echo "READY — run ./demo.sh to try a 1-task demo."
