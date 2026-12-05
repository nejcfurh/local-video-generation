#!/usr/bin/env bash
# Starts ComfyUI on 127.0.0.1. Extra arguments go to ComfyUI's main.py.
#   LVG_NO_GPU_ONLY=1  drop --gpu-only (fallback if the model test fails)
#   LVG_PORT=8188      listen port
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -x "$ROOT/.venv/bin/python" ] || { echo "launch: run scripts/install.sh first" >&2; exit 1; }
mkdir -p "$ROOT/models" "$ROOT/output" "$ROOT/input"
export PYTORCH_ENABLE_MPS_FALLBACK=1

args=(
  --listen 127.0.0.1 --port "${LVG_PORT:-8188}"
  --preview-method auto
  --models-directory "$ROOT/models"
  --output-directory "$ROOT/output"
  --input-directory "$ROOT/input"
)
[ "${LVG_NO_GPU_ONLY:-0}" = 1 ] || args=(--gpu-only "${args[@]}")

echo "UI: http://127.0.0.1:${LVG_PORT:-8188}/lvg"
exec "$ROOT/.venv/bin/python" "$ROOT/ComfyUI/main.py" "${args[@]}" "$@"
