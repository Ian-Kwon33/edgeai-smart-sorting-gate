#!/usr/bin/env bash
# Node C 환경 설정. 사용법: bash node_c/setup.sh   (가상환경 위치를 바꾸려면 VENV=경로 를 앞에 붙인다)
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-$HOME/ai_lab_env}"

# --system-site-packages : apt 로 설치한 시스템 패키지(picamera2, lgpio 등)를 가상환경에서도 import 할 수 있게 한다.
[ -f "$VENV/bin/activate" ] || python3 -m venv --system-site-packages "$VENV"
. "$VENV/bin/activate"
pip install -r "$HERE/requirements.txt"

# 아래는 시스템 설정이라 자동으로 바꾸지 않고 알려 주기만 한다.
echo "[확인] /boot/firmware/config.txt : dtparam=uart0=on, dtparam=i2c_arm=on (넣은 뒤 재부팅)"
echo "[확인] 로그인 콘솔 끄기 : sudo systemctl disable --now serial-getty@ttyAMA0"
echo "[확인] 사용자 그룹 dialout, i2c : sudo usermod -aG dialout,i2c \$USER (다시 로그인)"
