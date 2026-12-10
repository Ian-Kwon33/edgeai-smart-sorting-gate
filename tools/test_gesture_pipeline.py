"""
test_gesture_pipeline.py — 제스처 수집→학습→실시간 인식 '코드'가 맞게 도는지 확인 (합성 신호 사용)
==========================================================================
  python3 tools/test_gesture_pipeline.py

주의: 여기서 쓰는 신호는 컴퓨터가 만든 가짜(합성) IMU 신호다. 코드가 올바른지 확인하는 용도일 뿐이고,
      이 시험의 정확도는 보고서의 제스처 정확도가 아니다. 보고서에는 팀원 3명이 실제로 모은 데이터로 학습한 결과를 쓴다.
확인하는 것: ① 파일 저장·불러오기 ② k-NN 과 MLP 학습·평가 ③ 가만히 둘 때 오트리거 없음 ④ 동작을 하면 한 번만 발사 + cooldown
"""
import csv
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "node_c"))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import gesture_ml as G  # noqa: E402
import protocol as P  # noqa: E402

rng = np.random.default_rng(0)
FS = 50


def synth(kind, n=WIN if (WIN := G.WINDOW_SIZE) else 50, scale=1.0):
    """8채널(ax ay az gx gy gz roll pitch) 합성 창 하나"""
    t = np.arange(n) / FS
    w = rng.normal(0, 0.01, (n, 8))
    w[:, 2] += 1.0                                              # 중력
    if kind == "circle":
        w[:, 0] += 0.5 * scale * np.sin(2 * np.pi * 1.0 * t)
        w[:, 1] += 0.5 * scale * np.cos(2 * np.pi * 1.0 * t)
        w[:, 5] += 120 * scale * np.sin(2 * np.pi * 1.0 * t)
        w[:, 6] += 25 * scale * np.sin(2 * np.pi * 1.0 * t)
        w[:, 7] += 25 * scale * np.cos(2 * np.pi * 1.0 * t)
    elif kind == "shake":
        w[:, 0] += 1.5 * scale * np.sin(2 * np.pi * 5.0 * t)
        w[:, 3] += 250 * scale * np.sin(2 * np.pi * 5.0 * t)
    elif kind == "tap":
        k = rng.integers(10, n - 10)
        w[k:k + 3, 2] += 2.0 * scale
        w[k:k + 3, 4] += 150 * scale
    return w


def make_dataset(path, people=3, per_class=45):
    kinds = ["idle", "circle", "shake", "tap"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([f"f{i}" for i in range(G.N_FEATURES)] + ["label", "person"] + [f"r{i}" for i in range(G.N_RAW)])
        for p in range(people):
            scale = 0.8 + 0.2 * p
            for c, k in enumerate(kinds):
                for _ in range(per_class // people + 1):
                    win = synth(k, scale=scale * rng.uniform(0.85, 1.15))
                    w.writerow(list(G.extract_features(win)) + [c, f"p{p}"] + [round(float(v), 5) for v in win.ravel()])


ok_all = True


def check(name, cond, extra=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")


tmp = tempfile.mkdtemp(prefix="pbl_gest_")
G.DATA_FILE = os.path.join(tmp, "data.csv")
G.MODEL_FILE = os.path.join(tmp, "model.npz")
make_dataset(G.DATA_FILE)
print("== 학습·평가 (합성 데이터) ==")
G.status()
G.train_and_evaluate()
check("모델 파일이 저장되었다", os.path.isfile(G.MODEL_FILE))
model = G.GestureModel.load()
check("저장한 모델을 다시 불러와 확률이 4개, 합 1", abs(model.predict_proba(G.extract_features(synth("circle")))[0].sum() - 1) < 1e-6)

print("== 실시간 인식 ==")


def run_stream(kind_seq, det):
    """kind_seq: [(종류, 초)] 를 50Hz 로 흘려 보내 발사된 제스처를 모은다. 시간은 가짜 시계로 진행"""
    fired, now = [], 0.0
    for kind, secs in kind_seq:
        n = int(secs * FS)
        win = synth(kind, n=max(n, 50))
        if kind != "idle":                                      # 사람이 동작을 시작할 때처럼 0.4초 동안 서서히 커진다
            g0 = np.array([0, 0, 1, 0, 0, 0, 0, 0], float)
            env = np.clip(np.arange(len(win)) / (0.4 * FS), 0, 1)
            win = g0 + (win - g0) * env[:, None]
        for i in range(n):
            now += 1.0 / FS
            g = det.push(win[i % len(win)], now=now)
            if g:
                fired.append((round(now, 2), P.GESTURE_NAMES[g[0]], g[1]))
    return fired


# 1) 가만히 둔 10초 → 발사 0 회 (오트리거 ≤ 1 회가 목표지만 합성 신호에서는 0 이어야 한다)
det = G.GestureDetector(model, th=0.8, need=5, cooldown=1.5)
idle_fire = run_stream([("idle", 10)], det)
check("가만히 둔 10초 동안 발사 0회", len(idle_fire) == 0, str(idle_fire))

# 2) 각 동작을 3초씩 하면 해당 제스처가 발사되고, cooldown 1.5초 덕분에 3초 동안 2번을 넘지 않는다
for kind in ("circle", "shake", "tap"):
    det = G.GestureDetector(model, th=0.8, need=5, cooldown=1.5)
    fired = run_stream([("idle", 2), (kind, 3)], det)
    names = {f[1] for f in fired}
    check(f"{kind} 동작 → {kind} 발사 (확률 {fired[0][2] if fired else '-'}%)", names == {kind} and 1 <= len(fired) <= 2, str(fired))

# 3) 확률 임계값을 1.01 로 두면 아무것도 발사하지 않는다
det = G.GestureDetector(model, th=1.01, need=5, cooldown=1.5)
check("임계값이 너무 높으면 발사하지 않는다", len(run_stream([("shake", 3)], det)) == 0)

print("\n" + ("전체 PASS" if ok_all else "실패 있음"))
sys.exit(0 if ok_all else 1)
