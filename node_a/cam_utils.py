"""
cam_utils.py — Node A 카메라 보조 함수 (초점 고정, 선명도, 웹 실시간 보기)
==========================================================================
set_focus(cam, "auto" | 숫자)  : Pi 카메라 모듈 3 초점을 맞추고 고정
sharpness(gray)               : 사진이 얼마나 선명한지 (라플라시안 분산)
WebView(port)                 : PC 브라우저에서 http://<Pi주소>:<port> 로 카메라 영상 보기

Pi에 모니터가 없어서(VS Code 원격 접속) cv2.imshow 창을 띄울 수 없다.
그래서 영상을 JPEG로 바꿔 작은 웹 서버로 계속 보내는 방식(MJPEG)을 쓴다.
"""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2


def set_focus(cam, focus):
    """Pi 카메라 모듈 3(imx708) 초점 맞추기. 기본값은 1m 고정이라 가까운 물체가 흐리다.
    촬영 중에 초점이 계속 움직이면 사진마다 달라지므로, 한 번 맞춘 뒤 고정한다.
    focus : "auto"(한 번 자동으로 맞춤) 또는 렌즈 위치 숫자(= 1/거리[m], 5 → 20cm)
    돌려주는 값 : 고정한 렌즈 위치. 자동초점이 없는 카메라면 None"""
    if cam.kind != "pi" or "AfMode" not in cam.cam.camera_controls:
        return None
    from libcamera import controls
    if focus == "auto":
        cam.cam.set_controls({"AfMode": controls.AfModeEnum.Auto})
        ok = cam.cam.autofocus_cycle()          # 한 번 초점 맞추기 (끝날 때까지 기다림)
        lens = cam.cam.capture_metadata()["LensPosition"]
        print(f"자동 초점 {'성공' if ok else '실패'} → 렌즈 위치 {lens:.2f} (약 {100 / max(lens, 0.01):.0f} cm)")
    else:
        lens = float(focus)
    # 수동 모드로 바꾸고 렌즈 위치를 고정
    cam.cam.set_controls({"AfMode": controls.AfModeEnum.Manual, "LensPosition": lens})
    time.sleep(0.5)                              # 렌즈가 움직일 시간
    return lens


def exposure_info(cam):
    """방금 프레임의 노출 시간(µs)과 아날로그 게인. Pi 카메라가 아니면 (None, None).
    어두운 조명에서는 노출 시간이 길어져(예: 66000µs = 1/15초) 흔들린 사진이 되기 쉽다."""
    if cam.kind != "pi":
        return None, None
    md = cam.cam.capture_metadata()
    return md.get("ExposureTime"), md.get("AnalogueGain")


def sharpness(gray):
    """라플라시안 분산 : 값이 작을수록 흐린 사진 (흔들림·초점 확인용)"""
    return cv2.Laplacian(gray, cv2.CV_64F).var()


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Node A camera</title>
<style>body{margin:0;background:#111;color:#ddd;font-family:sans-serif;text-align:center}
img{max-width:100%;max-height:92vh;margin-top:8px}</style></head>
<body><img src="/stream"><div>Node A 카메라 실시간 보기 (창을 닫아도 촬영에는 영향 없음)</div></body></html>"""


class WebView:
    """가장 최근 프레임을 브라우저로 계속 보내는 작은 웹 서버 (별도 스레드에서 동작)"""

    def __init__(self, port=8000, fps=10):
        self.jpg = None                   # 가장 최근 프레임 (JPEG 바이트)
        self.lock = threading.Lock()      # 두 스레드가 동시에 jpg를 건드리지 않게
        self.period = 1.0 / fps
        self.last_update = 0.0
        view = self                       # 아래 Handler 안에서 쓰기 위해

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    body = PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while True:
                            with view.lock:
                                jpg = view.jpg
                            if jpg is not None:
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                                self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode())
                                self.wfile.write(jpg + b"\r\n")
                            time.sleep(view.period)
                    except (BrokenPipeError, ConnectionResetError):
                        pass                  # 브라우저 탭을 닫으면 여기로 온다
                else:
                    self.send_error(404)

            def log_message(self, *args):
                pass                          # 접속할 때마다 터미널에 찍히는 기록은 끈다

        self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def update(self, frame, lines=()):
        """새 프레임을 넣는다. lines : 화면 왼쪽 위에 쓸 글자(영어·숫자) 목록"""
        now = time.time()
        if now - self.last_update < self.period:
            return                            # 초당 fps번까지만 변환 (CPU 아끼기)
        self.last_update = now
        img = frame.copy()                    # 저장할 원본에는 글자를 쓰지 않는다
        h, w = img.shape[:2]
        cv2.drawMarker(img, (w // 2, h // 2), (0, 255, 255), cv2.MARKER_CROSS, 30, 1)
        # 가운데 정사각형 = CNN이 실제로 보게 될 영역 (학습·추론 모두 이 부분만 잘라 쓸 예정)
        s = min(w, h)
        x0, y0 = (w - s) // 2, (h - s) // 2
        cv2.rectangle(img, (x0, y0), (x0 + s - 1, y0 + s - 1), (255, 200, 0), 2)
        # 3×3 격자 : 사진마다 물건을 다른 칸에 놓도록 돕는 가이드 (저장되는 사진에는 그려지지 않음)
        for k in (1, 2):
            cv2.line(img, (x0 + s * k // 3, y0), (x0 + s * k // 3, y0 + s - 1), (255, 200, 0), 1)
            cv2.line(img, (x0, y0 + s * k // 3), (x0 + s - 1, y0 + s * k // 3), (255, 200, 0), 1)
        for i, text in enumerate(lines):
            y = 28 + 28 * i
            cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self.lock:
                self.jpg = buf.tobytes()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def start_webview(port):
    """웹 보기를 켜고 주소를 알려준다. 포트가 이미 쓰이고 있으면 None (촬영은 계속)"""
    import socket
    try:
        view = WebView(port)
    except OSError as e:
        print(f"[웹 보기] 포트 {port}를 열 수 없음 ({e}) → 실시간 보기 없이 진행")
        return None
    print(f"[웹 보기] PC 브라우저에서 →  http://{socket.gethostname()}.local:{port}")
    return view
