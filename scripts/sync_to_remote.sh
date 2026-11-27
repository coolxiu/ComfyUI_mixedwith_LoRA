#!/usr/bin/env bash
set -euo pipefail

# Sync this workspace from macOS to your Windows/WSL2 RTX 5080 host via rsync over SSH.
# Usage:
#   ./scripts/sync_to_remote.sh user@192.168.1.50:~/comfyui-lora-studio

if [ $# -lt 1 ]; then
  echo "Usage: $0 <user@host:/remote/path>"
  echo "Example: $0 zhang@192.168.1.50:~/comfyui-lora-studio"
  exit 1
fi

REMOTE_TARGET="$1"

rsync -avz --delete \
  --exclude '.venv/' \
  --exclude '.git/' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude 'data/' \
  --exclude '*.log' \
  --exclude '.DS_Store' \
  ./ "$REMOTE_TARGET"

echo "Synced successfully to $REMOTE_TARGET"
