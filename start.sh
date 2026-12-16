#!/usr/bin/env bash
# Start llama-server with the AgriLM model. Override paths with environment variables, e.g.
#   LLAMA_SERVER=/opt/llama.cpp/build/bin/llama-server LLM_MODEL=./models/qwen.gguf ./start.sh
set -euo pipefail

LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}"
LLM_MODEL="${LLM_MODEL:-$HOME/models/qwen2.5-1.5b-instruct-q4_k_m.gguf}"
THREADS="${THREADS:-4}"
CONTEXT="${CONTEXT:-4096}"

for f in "$LLAMA_SERVER" "$LLM_MODEL"; do
  [[ -e "$f" ]] || { echo "Not found: $f (set LLAMA_SERVER / LLM_MODEL)" >&2; exit 1; }
done

exec "$LLAMA_SERVER" \
  -m "$LLM_MODEL" \
  --host 127.0.0.1 \
  --port 8080 \
  -t "$THREADS" \
  -c "$CONTEXT" \
  -b 512 \
  -np 1 \
  --flash-attn on \
  --mlock
