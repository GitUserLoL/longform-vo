#!/usr/bin/env bash
# Download model weights with automatic resume.
#
# Hugging Face connections stall on large files often enough to be annoying.
# `hf download` resumes from the partial blob, so retrying in a loop gets there
# even on a flaky link. Safe to re-run; completed models return immediately.
set -uo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python"
HF=".venv/bin/hf"
[ -x "$HF" ] || { echo "Run ./setup.sh first." >&2; exit 1; }

MODELS=("${@:-Qwen/Qwen3-TTS-12Hz-1.7B-Base}")
MAX_ATTEMPTS="${MAX_ATTEMPTS:-40}"

for model in "${MODELS[@]}"; do
  echo "==> $model"
  for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
    if HF_HUB_ENABLE_HF_TRANSFER=0 "$HF" download "$model" >/dev/null 2>&1; then
      echo "    complete"
      break
    fi
    echo "    attempt $attempt stalled or failed; resuming…"
    sleep 3
  done
done
