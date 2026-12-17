#!/usr/bin/env bash
# Node B 실행. 뒤에 붙인 옵션은 node_b_main.py 에 그대로 전달된다.
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-$HOME/ai_lab_env}"
if [ -f "$VENV/bin/activate" ]; then . "$VENV/bin/activate"; fi
cd "$ROOT/node_b"
exec python3 node_b_main.py --port-a "${PORT_A:-/dev/ttyAMA1}" --port-c "${PORT_C:-/dev/ttyAMA2}" "$@"
