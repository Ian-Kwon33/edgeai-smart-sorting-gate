#!/usr/bin/env bash
# Node A 환경 설정. 사용법: bash node_a/setup.sh   (가상환경 위치를 바꾸려면 VENV=경로 를 앞에 붙인다)
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-$HOME/ai_lab_env}"

# --system-site-packages : apt 로 설치한 시스템 패키지(picamera2, lgpio 등)를 가상환경에서도 import 할 수 있게 한다.
[ -f "$VENV/bin/activate" ] || python3 -m venv --system-site-packages "$VENV"
. "$VENV/bin/activate"
pip install -r "$HERE/requirements.txt"

# 아래는 시스템 설정이라 자동으로 바꾸지 않고 알려 주기만 한다.
python3 -c "import picamera2" 2>/dev/null || echo "[확인] picamera2 가 없습니다: sudo apt install python3-picamera2"
echo "[확인] /boot/firmware/config.txt 에 dtoverlay=uart4-pi5 를 넣고 재부팅"
echo "[확인] 사용자 그룹 dialout, video : sudo usermod -aG dialout,video \$USER (다시 로그인)"
