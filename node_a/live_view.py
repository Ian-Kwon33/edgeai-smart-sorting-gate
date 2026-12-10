"""
live_view.py — 카메라 실시간 보기 (촬영 지그 맞출 때 사용, 저장은 안 함)
==========================================================================
  $ source ~/ai_lab_env/bin/activate
  $ python3 live_view.py                 # 자동 초점 한 번 → 고정
  $ python3 live_view.py --focus 4.5     # 초점을 숫자로 고정해서 보기

PC 브라우저에서 http://<Pi이름>.local:8000 을 연다. 끝낼 때는 Ctrl+C.
화면 가운데 노란 십자 = 사진 중앙, 파란 정사각형 = CNN이 보게 될 영역.
왼쪽 위 = 밝기, 선명도, 렌즈 위치.
※ 카메라는 한 프로그램만 쓸 수 있으므로 capture.py 실행 전에 꼭 끈다.
"""
import argparse
import time

import cv2

from camera import Camera
from cam_utils import set_focus, sharpness, start_webview

p = argparse.ArgumentParser(description="카메라 실시간 보기")
p.add_argument("--focus", default="auto", help="auto | 렌즈 위치 숫자 (1/거리[m])")
p.add_argument("--port", type=int, default=8000)
p.add_argument("--source", default=None, help="생략(자동) | pi | usb | 이미지 파일")
a = p.parse_args()

cam = Camera(source=a.source)
print(f"카메라 종류 : {cam.kind}")
view = start_webview(a.port)
try:
    # 노출 안정 후 초점 고정
    t0 = time.time()
    while time.time() - t0 < 1.5:
        frame = cam.read()
        if view:
            view.update(frame, ["focusing..."])
    lens = set_focus(cam, a.focus)
    lens_text = "-" if lens is None else f"{lens:.2f}"
    print("보는 중... 끝내려면 Ctrl+C")

    while True:
        frame = cam.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lines = [f"bright {gray.mean():5.1f}",
                 f"sharp  {sharpness(gray):6.1f}",
                 f"lens   {lens_text}"]
        if view:
            view.update(frame, lines)
        time.sleep(0.02)
except KeyboardInterrupt:
    print("\n끝")
finally:
    cam.close()
    if view:
        view.close()
