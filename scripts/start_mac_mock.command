#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

# Open browser after a short delay once uvicorn starts
(sleep 2 && open "http://127.0.0.1:8000") >/dev/null 2>&1 &

exec "$SCRIPT_DIR/start_studio.sh" --mock
