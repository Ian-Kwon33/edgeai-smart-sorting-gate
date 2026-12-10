"""
camera.py — 카메라 공용 모듈 (Pi 카메라 → USB 웹캠 → 이미지 파일 순으로 자동 선택)
==========================================================================
cam = Camera()           # 자동 선택
frame = cam.read()       # 항상 OpenCV 형식(BGR, uint8, H×W×3) 으로 돌려준다
cam.close()

※ Picamera2 의 "RGB888" 포맷은 이름과 달리 메모리 상 [B, G, R] 순서이므로
  OpenCV 와 그대로 호환된다. 모델에 넣을 때는 cv2.cvtColor(..., BGR2RGB) 가 필요.
"""
import os

import cv2
import numpy as np


class Camera:
    def __init__(self, size=(640, 480), source=None):
        """source : None(자동) | 'pi' | 'usb' | 이미지 파일 경로"""
        self.kind = None
        self.size = size
        if source not in (None, "pi", "usb"):
            self.kind, self.img = "file", cv2.imread(source)
            if self.img is None:
                raise FileNotFoundError(source)
            return
        if source in (None, "pi"):
            try:
                from picamera2 import Picamera2
                self.cam = Picamera2()
                cfg = self.cam.create_preview_configuration(
                    main={"size": size, "format": "RGB888"})
                self.cam.configure(cfg)
                self.cam.start()
                self.kind = "pi"
                return
            except Exception as e:  # noqa: BLE001
                if source == "pi":
                    raise
                print(f"[camera] Pi 카메라 사용 불가 → USB 시도 ({type(e).__name__})")
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
            self.cam, self.kind = cap, "usb"
            return
        if source == "usb":
            raise RuntimeError("USB 웹캠을 열 수 없음 (/dev/video0 확인)")
        print("[camera] 카메라 없음 → 합성 테스트 영상 사용")
        self.kind = "synthetic"

    def read(self):
        if self.kind == "pi":
            return self.cam.capture_array("main")[:, :, :3]
        if self.kind == "usb":
            ok, f = self.cam.read()
            if not ok:
                raise RuntimeError("프레임 읽기 실패")
            return f
        if self.kind == "file":
            return self.img.copy()
        return synthetic_frame(self.size)

    def close(self):
        if self.kind == "pi":
            self.cam.stop()
        elif self.kind == "usb":
            self.cam.release()


def synthetic_frame(size=(640, 480)):
    """카메라가 없을 때 쓰는 테스트 영상 (도형 + 글자)"""
    w, h = size
    img = np.full((h, w, 3), 235, np.uint8)
    cv2.rectangle(img, (60, 80), (260, 300), (40, 90, 200), -1)
    cv2.circle(img, (430, 200), 100, (60, 160, 60), -1)
    cv2.putText(img, "RPi5", (220, 420), cv2.FONT_HERSHEY_SIMPLEX, 3, (30, 30, 30), 8)
    return img


def has_display():
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
