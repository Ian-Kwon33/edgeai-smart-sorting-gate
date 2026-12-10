"""
capture.py — Node A 학습용 사진 자동 촬영 (간격 촬영 + 카운트다운 + 장수 제한)
==========================================================================
정해진 간격(기본 0.7초)마다 한 장씩 저장하고, 정한 장수가 차면 멈춘다.
찍히는 사이사이에 물건의 위치·방향·거리를 바꾸거나 다른 실물로 바꿔 놓는다.

  $ source ~/ai_lab_env/bin/activate
  $ python3 capture.py --cls can --session s1 --light ceiling --who tae
  $ python3 capture.py --cls empty --session s1 --light ceiling --who tae --count 30
  $ python3 capture.py --cls can --session s2 --focus 4.5     # 초점을 숫자로 고정 (세션끼리 같게)

저장 위치 : ../data/raw/<세션>/<클래스>/<클래스>_<세션>_001.jpg  (기존 번호 뒤에 이어서 저장)
촬영 기록 : ../data/raw/capture_log.csv  (시각, 세션, 클래스, 파일, 조명, 촬영자, 밝기, 선명도)
실시간 보기 : PC 브라우저에서 http://<Pi이름>.local:8000  (끄려면 --no-web)
미리보기 : ../data/preview.jpg  (방금 찍은 사진)

촬영 중 키 (Enter 없이 바로 동작)
  space : 일시정지 / 다시 시작      u : 방금 찍은 사진 지우기      q : 그만 찍기
"""
import argparse
import csv
import os
import select
import sys
import time

import cv2

from camera import Camera
from cam_utils import exposure_info, set_focus, sharpness, start_webview

# ── 폴더 위치 : 이 파일(node_a/) 옆의 data/ 폴더 ──
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "data"))

# ── 명령줄 인자 ──
p = argparse.ArgumentParser(description="Node A 사진 자동 촬영")
p.add_argument("--cls", required=True, help="클래스 이름 (예: can, pet, cup, empty)")
p.add_argument("--session", required=True, help="세션 이름 (예: s1). 조명·촬영자가 바뀌면 새 세션")
p.add_argument("--light", default="", help="조명 설명 (예: ceiling, desk, window) → 기록용")
p.add_argument("--who", default="", help="촬영자 이름 → 기록용")
p.add_argument("--count", type=int, default=30, help="이번에 찍을 장수 (기본 30)")
p.add_argument("--interval", type=float, default=0.7, help="촬영 간격(초) (기본 0.7)")
p.add_argument("--countdown", type=int, default=3, help="시작 전 카운트다운(초) (기본 3)")
p.add_argument("--warmup", type=float, default=2.0, help="노출 안정 시간(초). 이 동안 프레임은 버림")
p.add_argument("--blur", type=float, default=60.0, help="선명도가 이 값보다 낮으면 '흐림?' 경고")
p.add_argument("--focus", default="auto",
               help="초점 : auto(시작할 때 한 번 맞추고 고정) | 숫자(렌즈 위치 = 1/거리[m], 예: 5 → 20cm)")
p.add_argument("--source", default=None, help="카메라 선택 : 생략(자동) | pi | usb | 이미지 파일")
p.add_argument("--allow-fake", action="store_true", help="카메라 없이 합성 영상으로 시험할 때만 사용")
p.add_argument("--beep", action="store_true", help="찍을 때마다 터미널 벨 울리기")
p.add_argument("--port", type=int, default=8000, help="웹 실시간 보기 포트 (기본 8000)")
p.add_argument("--no-web", action="store_true", help="웹 실시간 보기 끄기")
a = p.parse_args()

# ── 저장 폴더 만들기 ──
save_dir = os.path.join(DATA_DIR, "raw", a.session, a.cls)
os.makedirs(save_dir, exist_ok=True)
log_path = os.path.join(DATA_DIR, "raw", "capture_log.csv")
preview_path = os.path.join(DATA_DIR, "preview.jpg")


def next_number(folder):
    """폴더 안 사진 번호 중 가장 큰 값 + 1 (이미 찍은 사진을 덮어쓰지 않기 위해)"""
    biggest = 0
    for name in os.listdir(folder):
        if name.endswith(".jpg"):
            num = name.rsplit("_", 1)[-1].replace(".jpg", "")
            if num.isdigit():
                biggest = max(biggest, int(num))
    return biggest + 1


# ── 키 입력 : 터미널에서 Enter 없이 한 글자씩 읽기 ──
use_terminal_keys = sys.stdin.isatty()
old_term = None
if use_terminal_keys:
    import termios
    import tty
    old_term = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())   # 한 글자 누르면 바로 읽히는 모드


def read_key(wait_sec):
    """wait_sec 동안 기다리며 눌린 키 하나를 돌려준다 (없으면 '')"""
    if use_terminal_keys:
        ready, _, _ = select.select([sys.stdin], [], [], wait_sec)
        if ready:
            return sys.stdin.read(1).lower()
        return ""
    time.sleep(wait_sec)
    return ""


cam = None
view = None         # 웹 실시간 보기
saved = []          # 이번에 저장한 사진 기록 (u 키로 지우면 여기서도 뺀다)


def show(frame, lines):
    """웹 실시간 보기에 프레임을 넘긴다 (꺼져 있으면 아무것도 안 함)"""
    if view is not None:
        view.update(frame, lines)


def wait_with_view(seconds, lines):
    """seconds 동안 카메라를 계속 읽으며 웹 화면을 갱신한다 (그동안 사진은 저장 안 함)"""
    t0 = time.time()
    while time.time() - t0 < seconds:
        show(cam.read(), lines)


try:
    # ① 카메라 열기
    cam = Camera(source=a.source)
    print(f"카메라 종류 : {cam.kind}")
    if cam.kind == "synthetic" and not a.allow_fake:
        print("카메라가 없어서 합성 영상이 선택됐습니다 → 중지 (가짜 사진이 섞이면 안 됨)")
        print("카메라 연결 확인 : rpicam-hello --list-cameras")
        sys.exit(1)
    if not a.no_web:
        view = start_webview(a.port)

    # ② 노출 안정 : 켜자마자 나오는 프레임은 어둡거나 색이 틀어져서 버린다
    print(f"노출 안정 중 ({a.warmup:.1f}초)...")
    wait_with_view(a.warmup, ["warming up..."])

    # ②-1 초점 고정 (검사대 위에 물건을 올려 둔 상태에서 실행할 것)
    lens = set_focus(cam, a.focus)
    lens_text = "-" if lens is None else f"{lens:.2f}"
    if lens is not None:
        print(f"초점 고정 : 렌즈 위치 {lens:.2f}  → 다음 세션도 같게 하려면  --focus {lens:.2f}")

    # ③ 카운트다운
    num = next_number(save_dir)
    print(f"\n[{a.session}/{a.cls}] {a.count}장, {a.interval}초 간격, {num:03d}번부터 저장")
    print("키 : space=일시정지  u=방금 사진 지우기  q=그만")
    for s in range(a.countdown, 0, -1):
        print(f"  {s}...", flush=True)
        wait_with_view(1.0, [f"{a.session}/{a.cls}", f"start in {s}"])
    print("  시작!\n")

    # ④ 간격 촬영
    paused = False
    last_shot = 0.0
    while len(saved) < a.count:
        key = read_key(0.05)
        if key == "q":
            print("q → 그만 찍습니다")
            break
        if key == " ":
            paused = not paused
            print("  [일시정지] space 로 다시 시작" if paused else "  [다시 시작]")
        if key == "u" and saved:
            last = saved.pop()
            os.remove(last["path"])
            num -= 1
            print(f"  지움 : {os.path.basename(last['path'])}  ({len(saved)}/{a.count})")

        frame = cam.read()          # 계속 읽어서 항상 최신 프레임을 쓴다
        status = "PAUSED (space)" if paused else ("* SAVED" if time.time() - last_shot < 0.2 else "")
        show(frame, [f"{a.session}/{a.cls}  {len(saved)}/{a.count}", f"lens {lens_text}", status])
        if paused or time.time() - last_shot < a.interval:
            continue

        # 저장
        name = f"{a.cls}_{a.session}_{num:03d}.jpg"
        path = os.path.join(save_dir, name)
        cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(preview_path, frame)
        last_shot = time.time()
        num += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bright = gray.mean()
        sharp = sharpness(gray)
        exp_us, gain = exposure_info(cam)
        saved.append({
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "session": a.session, "cls": a.cls, "file": name, "path": path,
            "light": a.light, "who": a.who,
            "lens": "" if lens is None else round(lens, 2),
            "exposure_us": exp_us, "gain": None if gain is None else round(gain, 1),
            "brightness": round(bright, 1), "sharpness": round(sharp, 1),
        })
        warn = "  ← 흐림?" if sharp < a.blur else ""
        exp_text = ""
        if exp_us is not None:
            exp_text = f"  노출 {exp_us / 1000:4.0f}ms 게인 {gain:4.1f}"
            if exp_us > 40000:
                warn += "  ← 어두워서 흔들릴 수 있음"
        bell = "\a" if a.beep else ""
        print(f"{bell}  {len(saved):3d}/{a.count}  {name}  밝기 {bright:5.1f}  선명도 {sharp:6.1f}{exp_text}{warn}",
              flush=True)

finally:
    # ⑤ 정리 : 터미널 모드 되돌리기, 카메라 닫기, 기록 저장
    if old_term is not None:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_term)
    if cam is not None:
        cam.close()
    if view is not None:
        view.close()
    if saved:
        new_file = not os.path.exists(log_path)
        fields = ["time", "session", "cls", "file", "light", "who", "lens",
                  "exposure_us", "gain", "brightness", "sharpness"]
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            if new_file:
                w.writeheader()
            w.writerows(saved)
        total = len([n for n in os.listdir(save_dir) if n.endswith(".jpg")])
        print(f"\n이번에 {len(saved)}장 저장 → {save_dir}")
        print(f"이 폴더 전체 : {total}장   기록 : {log_path}")
