"""
trial30.py — 실시간 분류 30회 시험 (PBL 부록 C-1). Node B 없이 A 혼자 한다.
==========================================================================
  $ source ~/ai_lab_env/bin/activate
  $ cd ~/Embedded/PBL/node_a
  $ python3 trial30.py
  $ python3 trial30.py --unknown     # 학습하지 않은 물건(PET병·로션병)과 빈 검사대 시험
                                     # 병은 UNKNOWN, 빈 판은 empty 가 정답. 결과는 ../logs/unknown_<시각>/

PC 브라우저에서 http://<Pi주소>:8000 을 열면 카메라 화면이 보인다 (파란 정사각형 = 모델이 보는 영역).
물건을 올리고 손을 뺀 뒤 Enter → 한 번 촬영·분류 → 결과를 CSV 와 사진으로 남긴다.
  u + Enter : 직전 기록 취소 (손이 찍혔거나 다른 물건을 올렸을 때만. 취소 횟수도 기록에 남는다)
  q + Enter : 중간에 끝내기
결과 위치 : ../logs/trial_<시각>/  (result.csv, summary.txt, 회차별 사진)

판정 : 신뢰도(%) 가 τ 보다 낮으면 UNKNOWN. UNKNOWN 은 틀린 것으로 센다.
"""
import argparse
import csv
import os
import sys
import threading
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cam_utils import set_focus, start_webview   # noqa: E402
from camera import Camera                        # noqa: E402
from infer import DEFAULT_MODEL, Classifier      # noqa: E402

CLASSES = ["snack", "can", "box"]
KOREAN = {"snack": "과자·라면 봉지", "can": "캔", "box": "종이박스",
          "pet": "투명 PET병", "lotion": "로션병", "empty": "아무것도 없는 빈 판"}
EXPECT = {"pet": "UNKNOWN", "lotion": "UNKNOWN"}   # 나머지는 이름 그대로 나와야 맞다
PREDS = ["snack", "can", "box", "empty", "UNKNOWN"]
FIELDS = ["no", "time", "true", "pred", "conf", "correct", "top_class", "tau", "pre_ms", "infer_ms", "total_ms", "image"]

ap = argparse.ArgumentParser(description="실시간 30회 시험")
ap.add_argument("--model", default=DEFAULT_MODEL, help="생략하면 MobileNetV2 INT8")
ap.add_argument("--tau", type=float, default=70.0)
ap.add_argument("--per", type=int, default=10, help="클래스당 횟수")
ap.add_argument("--unknown", action="store_true", help="모르는 물건(PET병·로션병)과 빈 판 시험")
ap.add_argument("--focus", default="0.9")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--log-dir", default=os.path.join(HERE, "..", "logs"))
a = ap.parse_args()
if a.unknown:
    CLASSES = ["pet", "lotion", "empty"]

clf = Classifier(a.model)
cam = Camera(source="pi")
view = start_webview(a.port)

# 카메라는 아래 스레드 한 곳에서만 읽는다 (Enter 를 기다리는 동안에도 웹 화면이 움직이도록)
latest = {"frame": None, "no": 0, "text": ["ready"]}
lock = threading.Lock()
running = True


def reader():
    while running:
        frame = cam.read()
        with lock:
            latest["frame"] = frame
            latest["no"] += 1
            text = latest["text"]
        if view:
            view.update(frame, text)


def fresh_frame():
    """Enter 를 누른 '뒤에' 찍힌 사진을 돌려준다"""
    with lock:
        start = latest["no"]
    while True:
        with lock:
            if latest["no"] >= start + 2:
                return latest["frame"].copy()
        time.sleep(0.005)


t0 = time.time()
while time.time() - t0 < 2.0:                    # 노출 안정
    cam.read()
set_focus(cam, a.focus)
thread = threading.Thread(target=reader, daemon=True)
thread.start()

out = os.path.join(a.log_dir, time.strftime(("unknown" if a.unknown else "trial") + "_%Y%m%d_%H%M%S"))
os.makedirs(out, exist_ok=True)
order = [c for c in CLASSES for _ in range(a.per)]
rows = []
cancelled = 0


def save():
    """지금까지의 기록을 파일에 다시 쓴다 (중간에 꺼져도 남도록 매번)"""
    with open(os.path.join(out, "result.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    lines = [f"model={os.path.basename(a.model)}  tau={a.tau:.0f}%  trials={len(rows)}/{len(order)}  cancelled={cancelled}"]
    right = sum(r["correct"] for r in rows)
    if rows:
        rule = "병은 UNKNOWN, 빈 판은 empty 가 정답" if a.unknown else "UNKNOWN 은 틀림"
        lines.append(f"accuracy = {right}/{len(rows)} = {right / len(rows) * 100:.1f}%  ({rule})")
        if a.unknown:
            moved = sum(1 for r in rows if r["pred"] in ("snack", "can", "box"))
            lines.append(f"게이트가 움직이는 판정(snack/can/box) = {moved}/{len(rows)}")
        lines.append("true \\ pred : " + "  ".join(PREDS))
        for c in CLASSES:
            n = [sum(1 for r in rows if r["true"] == c and r["pred"] == p) for p in PREDS]
            lines.append(f"{c:5s} : " + "  ".join(str(v) for v in n))
        ms = sorted(r["total_ms"] for r in rows)
        lines.append(f"capture+classify ms : median {ms[len(ms) // 2]:.1f}  max {ms[-1]:.1f}")
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return lines


print(f"\n모델 {os.path.basename(a.model)}, τ={a.tau:.0f}%, 총 {len(order)}회. 저장: {os.path.abspath(out)}")
print("물건을 올리고 손을 뺀 뒤 Enter.  u=직전 취소, q=끝내기")
print("같은 물건도 매번 위치·방향을 바꿔서 올린다.\n")
try:
    while len(rows) < len(order):
        no = len(rows) + 1
        truth = order[no - 1]
        cmd = input(f"[{no:2d}/{len(order)}] {truth} ({KOREAN[truth]}) 올리고 Enter > ").strip().lower()
        if cmd == "q":
            break
        if cmd == "u":
            if rows:
                last = rows.pop()
                cancelled += 1
                save()
                print(f"      {last['no']}회 기록을 취소했다")
            continue
        t_start = time.perf_counter()
        frame = fresh_frame()
        r = clf.classify(frame)
        total = (time.perf_counter() - t_start) * 1000
        conf = r["conf"] * 100
        pred = r["name"] if round(conf) >= a.tau else "UNKNOWN"
        ok = int(pred == EXPECT.get(truth, truth))
        name = f"{no:02d}_{truth}.jpg"
        cv2.imwrite(os.path.join(out, name), frame)
        rows.append({"no": no, "time": time.strftime("%H:%M:%S"), "true": truth, "pred": pred, "conf": round(conf, 1),
                     "correct": ok, "top_class": r["name"], "tau": a.tau, "pre_ms": round(r["pre_ms"], 2),
                     "infer_ms": round(r["infer_ms"], 2), "total_ms": round(total, 1), "image": name})
        save()
        right = sum(x["correct"] for x in rows)
        with lock:
            latest["text"] = [f"{no}: {pred} {conf:.0f}%", f"score {right}/{no}"]
        print(f"      → {pred} {conf:.0f}%   {'O' if ok else 'X'}   (누적 {right}/{no})")
except (KeyboardInterrupt, EOFError):
    print("\n중단")
finally:
    running = False
    thread.join(timeout=2)
    print("\n" + "\n".join(save()))
    print("저장:", os.path.abspath(out))
    cam.close()
    if view:
        view.close()
