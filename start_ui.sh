#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HOME/.local/share/youtube-video-venv/bin/python"
PORT="${1:-8765}"

echo "Starting VidMaker Multi-Channel Studio at http://127.0.0.1:${PORT}"
exec "$PY" -m uvicorn server:app --app-dir "$ROOT_DIR/ui" --host 127.0.0.1 --port "$PORT"
