#!/usr/bin/env bash
# Node A 실행. 뒤에 붙인 옵션은 main.py 에 그대로 전달된다.
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-$HOME/ai_lab_env}"
if [ -f "$VENV/bin/activate" ]; then . "$VENV/bin/activate"; fi
cd "$ROOT/node_a"
exec python3 main.py --port "${PORT:-/dev/ttyAMA4}" "$@"
