#!/usr/bin/env bash
set -euo pipefail

# One-click launcher for macOS (dev/mock) or WSL2/Linux (RTX 5080).
# Usage:
#   ./scripts/start_studio.sh          # Use config.yaml settings
#   ./scripts/start_studio.sh --mock   # Force mock_mode=true for offline Mac dev

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

if [ ! -x ".venv/bin/uvicorn" ]; then
  echo "[ERROR] .venv/bin/uvicorn not found. Run: python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'"
  exit 1
fi

RELOAD_FLAG=""
if [ "${1:-}" = "--mock" ]; then
  export COMFYUI_MOCK_MODE=true
  RELOAD_FLAG="--reload"
  echo "[INFO] Starting in Mock Mode (no GPU required)"
elif [ "$(uname -s)" = "Darwin" ]; then
  RELOAD_FLAG="--reload"
fi

echo "[INFO] Launching ComfyUI + LoRA Studio at http://127.0.0.1:8000"
exec ".venv/bin/uvicorn" backend.main:app --host 0.0.0.0 --port 8000 $RELOAD_FLAG
