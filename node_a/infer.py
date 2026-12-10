"""
infer.py — Pi 에서 LiteRT 로 물체 분류 (전처리 → 모델 → 클래스·신뢰도·시간)
==========================================================================
  $ python3 infer.py --live 10            # 카메라로 10번 분류해서 출력 (판 위에 물건을 올려 본다)
  $ python3 infer.py --live 0 --web       # 계속 분류 + PC 브라우저 http://<Pi>:8000 에 결과 글자를 겹쳐 보여 준다
  $ python3 infer.py --image 사진.jpg
  $ python3 infer.py --bench              # 모델 4개의 추론 시간 (50회 평균, 중앙값, p95) + 크기 (AI-3)
  $ python3 infer.py --eval               # 모델 4개의 test 정확도 (PC 에서 낸 값과 같은지 확인)

코드에서 :  clf = Classifier(모델경로);  r = clf.classify(frame_bgr)
            r = {"index", "name", "conf"(0~1), "probs", "pre_ms", "infer_ms"}
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from preprocess import CLASS_NAMES, preprocess, to_float  # noqa: E402

MODELS = os.path.join(HERE, "..", "models")
DEFAULT_MODEL = os.path.join(MODELS, "pre_node_a_int8.tflite")


class Classifier:
    def __init__(self, model_path=DEFAULT_MODEL, threads=4):
        from ai_edge_litert.interpreter import Interpreter
        self.name = os.path.basename(model_path)
        self.itp = Interpreter(model_content=open(model_path, "rb").read(), num_threads=threads)
        self.itp.allocate_tensors()
        self.inp = self.itp.get_input_details()[0]
        self.out = self.itp.get_output_details()[0]

    def predict_rgb(self, x_uint8):
        """전처리가 끝난 (96,96,3) uint8 RGB → (확률 4개, 모델 추론 ms)"""
        x = to_float(x_uint8)[None]
        if self.inp["dtype"] == np.int8:                                    # INT8 모델: 입력도 정수로 바꿔서 넣는다
            s, z = self.inp["quantization"]
            x = np.clip(np.round(x / s) + z, -128, 127).astype(np.int8)
        t0 = time.perf_counter()
        self.itp.set_tensor(self.inp["index"], x)
        self.itp.invoke()
        y = self.itp.get_tensor(self.out["index"])[0]
        ms = (time.perf_counter() - t0) * 1000
        if self.out["dtype"] in (np.int8, np.uint8):                        # 출력을 실수 확률로 되돌린다
            s, z = self.out["quantization"]
            y = (y.astype(np.float32) - z) * s
        y = np.maximum(y.astype(np.float32), 0)
        return y / max(float(y.sum()), 1e-9), ms

    def classify(self, frame_bgr):
        t0 = time.perf_counter()
        x = preprocess(frame_bgr)                                           # 학습 때와 같은 함수
        pre_ms = (time.perf_counter() - t0) * 1000
        probs, infer_ms = self.predict_rgb(x)
        k = int(probs.argmax())
        return {"index": k, "name": CLASS_NAMES[k], "conf": float(probs[k]), "probs": probs,
                "pre_ms": pre_ms, "infer_ms": infer_ms}


def _model_files():
    return [f for f in ("pre_node_a_int8.tflite", "pre_node_a_fp32.tflite", "node_a_v2_int8.tflite", "node_a_v2_fp32.tflite",
                        "node_a_int8.tflite", "node_a_fp32.tflite")
            if os.path.exists(os.path.join(MODELS, f))]


def _test_set():
    p = os.path.join(HERE, "..", "data", "processed", "dataset_96.npz")
    d = np.load(p, allow_pickle=False)
    return d["X_test"], d["y_test"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pi 추론")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--live", type=int, default=None, help="카메라로 이 횟수만큼 분류 (0 이면 계속)")
    ap.add_argument("--web", action="store_true", help="--live 와 함께: 브라우저에 결과를 겹쳐 보여 준다")
    ap.add_argument("--image", default=None)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    if a.bench:
        X, _ = _test_set()
        print(f"{'모델':28s}{'크기':>10s}{'평균':>9s}{'중앙값':>9s}{'p95':>9s}   (모델 추론만, {a.runs}회, 스레드 {a.threads})")
        for f in _model_files():
            c = Classifier(os.path.join(MODELS, f), a.threads)
            for _ in range(5):
                c.predict_rgb(X[0])
            ms = np.array([c.predict_rgb(X[i % len(X)])[1] for i in range(a.runs)])
            kb = os.path.getsize(os.path.join(MODELS, f)) / 1024
            print(f"{f:28s}{kb:8.1f}KB{ms.mean():7.2f}ms{np.median(ms):7.2f}ms{np.percentile(ms, 95):7.2f}ms")
        frame = np.zeros((480, 640, 3), np.uint8)
        t0 = time.perf_counter()
        for _ in range(a.runs):
            preprocess(frame)
        print(f"전처리(preprocess) 평균 {(time.perf_counter() - t0) / a.runs * 1000:.2f} ms")

    if a.eval:
        X, y = _test_set()
        for f in _model_files():
            c = Classifier(os.path.join(MODELS, f), a.threads)
            pred = np.array([c.predict_rgb(x)[0].argmax() for x in X])
            print(f"{f:28s} test 정확도 {(pred == y).mean() * 100:.2f} % ({int((pred == y).sum())}/{len(y)})")

    if a.image:
        import cv2
        r = Classifier(a.model, a.threads).classify(cv2.imread(a.image))
        print(f"{r['name']} {r['conf'] * 100:.0f}%  (전처리 {r['pre_ms']:.1f} ms + 모델 {r['infer_ms']:.1f} ms)", dict(zip(CLASS_NAMES, r["probs"].round(2))))

    if a.live is not None:
        from camera import Camera
        from cam_utils import set_focus, start_webview
        clf = Classifier(a.model, a.threads)
        cam = Camera(source="pi")
        t0 = time.time()
        while time.time() - t0 < 2.0:
            cam.read()
        set_focus(cam, "0.9")
        view = start_webview(8000) if a.web else None
        n = 0
        try:
            while a.live == 0 or n < a.live:
                frame = cam.read()
                r = clf.classify(frame)
                n += 1
                print(f"{n:3d}  {r['name']:6s} {r['conf'] * 100:5.1f}%   전처리 {r['pre_ms']:.1f} + 모델 {r['infer_ms']:.1f} ms   "
                      + " ".join(f"{k}:{p * 100:.0f}" for k, p in zip(CLASS_NAMES, r["probs"])), flush=True)
                if view:
                    view.update(frame, [f"{r['name']} {r['conf'] * 100:.0f}%", f"{r['pre_ms'] + r['infer_ms']:.0f} ms"])
                time.sleep(0.5 if a.live else 0.2)
        except KeyboardInterrupt:
            pass
        cam.close()
