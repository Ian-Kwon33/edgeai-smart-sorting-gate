"""
gesture_ml.py — 제스처 4종(idle / circle / shake / tap) 수집 · 학습 · 실시간 인식   (IMU-3, IMU-4, IMU-5)
==========================================================================
  python3 gesture_ml.py collect      # 데이터 수집. 팀원 3명이 각자 자기 이름으로, 클래스마다 40번 이상
  python3 gesture_ml.py train        # k-NN 과 NumPy MLP 비교 → models/gesture_model.npz 저장
  python3 gesture_ml.py status       # 사람별·클래스별 수집 개수

제스처 번호 (protocol.py 와 같다): 0 idle, 1 circle, 2 shake, 3 tap
  - 한 번 수집 = 1초(50샘플) 창 하나. 신호는 가속도 3 + 자이로 3 + roll, pitch = 8채널
  - 특징 24개 = 8채널 각각의 평균·표준편차·(최대-최소)

실시간 인식(GestureDetector): 0.1초마다 최근 1초를 예측하고
  ① 확률이 임계값(th) 이상이고 ② 같은 클래스가 need 번 연속으로 나오고 ③ 마지막 발사 후 cooldown 초가 지났을 때만
  제스처로 보낸다 (idle 은 보내지 않는다 → 가만히 둘 때 오트리거를 막는다).
"""
import csv
import os
import sys
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import protocol as P  # noqa: E402
from mlp_numpy import MLP  # noqa: E402

DATA_FILE = os.path.join(HERE, "data", "gesture_dataset_v2.csv")      # 옛 gesture_dataset_4cls.csv(tilt 포함)와 섞지 않는다
MODEL_FILE = os.path.join(HERE, "models", "gesture_model.npz")
WINDOW_SIZE = 50                      # 50Hz × 1초
N_FEATURES = 24
NAMES = P.GESTURE_NAMES               # {0: idle, 1: circle, 2: shake, 3: tap}


# ── 특징 ──
def extract_features(window):
    arr = np.asarray(window, dtype=float)
    return np.concatenate([arr.mean(axis=0), arr.std(axis=0), arr.max(axis=0) - arr.min(axis=0)])


# ── k-NN (직접 구현) ──
def knn_proba(Xtr, ytr, X, k=3, n_class=4):
    """가장 가까운 k 개의 이웃이 투표한 비율을 확률처럼 돌려준다"""
    X = np.atleast_2d(X)
    out = np.zeros((len(X), n_class))
    for i, x in enumerate(X):
        d = np.sqrt(((Xtr - x) ** 2).sum(axis=1))
        for j in np.argsort(d)[:k]:
            out[i, ytr[j]] += 1.0 / k
    return out


class GestureModel:
    """표준화 + (MLP 또는 k-NN). 저장 파일 하나로 실시간 인식까지 쓴다"""

    def __init__(self, mean, std, name, mlp=None, knn_X=None, knn_y=None, k=3):
        self.mean, self.std, self.name, self.mlp, self.knn_X, self.knn_y, self.k = mean, std, name, mlp, knn_X, knn_y, k

    def predict_proba(self, feats):
        Z = (np.atleast_2d(feats) - self.mean) / self.std
        if self.name == "MLP":
            return self.mlp.predict_proba(Z)
        return knn_proba((self.knn_X - self.mean) / self.std, self.knn_y, Z, self.k)

    def save(self, path=None):
        path = path or MODEL_FILE
        os.makedirs(os.path.dirname(path), exist_ok=True)
        d = {"mean": self.mean, "std": self.std, "name": np.array(self.name), "k": np.array(self.k),
             "knn_X": self.knn_X, "knn_y": self.knn_y}
        d.update({"mlp_" + k: v for k, v in self.mlp.state().items()})
        np.savez(path, **d)

    @classmethod
    def load(cls, path=None):
        path = path or MODEL_FILE
        d = np.load(path, allow_pickle=False)
        mlp = MLP.from_state({k[4:]: d[k] for k in d.files if k.startswith("mlp_")})
        return cls(d["mean"], d["std"], str(d["name"]), mlp, d["knn_X"], d["knn_y"], int(d["k"]))


# ── 실시간 인식 ──
class GestureDetector:
    def __init__(self, model, th=0.8, need=5, cooldown=1.5, stride=5):
        self.model, self.th, self.need, self.cooldown, self.stride = model, th, need, cooldown, stride
        self.win = deque(maxlen=WINDOW_SIZE)
        self.hist = deque(maxlen=need)
        self.count = 0
        self.last_fire = -1e9

    def push(self, row, now=None):
        """샘플(8채널) 하나를 넣는다. 제스처가 확정되면 (번호, 확률%) 를, 아니면 None 을 돌려준다"""
        now = time.monotonic() if now is None else now
        self.win.append(row)
        self.count += 1
        if len(self.win) < WINDOW_SIZE or self.count % self.stride:
            return None
        p = self.model.predict_proba(extract_features(self.win))[0]
        g = int(p.argmax())
        if g == P.G_IDLE or p[g] < self.th:                    # 가만히 있거나 자신 없으면 처음부터 다시 센다
            self.hist.clear()
            return None
        self.hist.append((g, p[g]))
        if len(self.hist) < self.need or any(h[0] != g for h in self.hist):
            return None
        if now - self.last_fire < self.cooldown:               # cooldown 동안은 다시 보내지 않는다
            return None
        self.last_fire = now
        prob = float(np.mean([h[1] for h in self.hist]))
        self.hist.clear()
        self.win.clear()                                       # 같은 동작이 두 번 잡히지 않게 창을 비운다
        return g, int(round(prob * 100))


# ── 수집 ──
N_RAW = WINDOW_SIZE * 8               # 원본 신호(50샘플 × 8채널)도 같이 저장한다 (학습 때 시간축으로 밀어 증강하려고)
SHIFTS = (-20, -10, 10, 20)           # 증강: 동작이 창에 일부만 들어온 경우(시작·끝 구간)를 만든다 (±0.4초, ±0.2초)


def load_csv(path=None):
    """특징 X, 라벨 y, 사람 who, 원본 창 R (N,50,8). 원본이 없는 옛 파일이면 R=None"""
    path = path or DATA_FILE
    X, y, who, R = [], [], [], []
    with open(path, encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            X.append([float(v) for v in row[:N_FEATURES]])
            y.append(int(row[N_FEATURES]))
            who.append(row[N_FEATURES + 1])
            if len(row) >= N_FEATURES + 2 + N_RAW:
                R.append(np.array(row[N_FEATURES + 2:N_FEATURES + 2 + N_RAW], dtype=float).reshape(WINDOW_SIZE, 8))
    return np.array(X), np.array(y, dtype=int), np.array(who), (np.array(R) if len(R) == len(y) else None)


def augment(R, y):
    """각 원본 창을 시간축으로 밀어서 '동작이 창에 일부만 들어온' 창을 만든다. 빈 자리는 가장자리 값(가만히 있던 값)으로 채운다.
    실시간에서는 창이 1초씩 미끄러지므로, 동작의 시작·끝 구간을 학습에서 한 번도 못 보면 그 구간을 엉뚱한 제스처로 읽기 쉽다."""
    Xa, ya = [], []
    for w, c in zip(R, y):
        for s in SHIFTS:
            if s > 0:
                v = np.vstack([np.repeat(w[:1], s, axis=0), w[:-s]])
            else:
                v = np.vstack([w[-s:], np.repeat(w[-1:], -s, axis=0)])
            Xa.append(extract_features(v))
            ya.append(c)
    return np.array(Xa), np.array(ya, dtype=int)


def status():
    if not os.path.isfile(DATA_FILE):
        print("아직 수집된 데이터가 없다")
        return
    _, y, who, _ = load_csv()
    print("사람별·클래스별 개수 (목표: 클래스마다 팀 전체 40개 이상, 3명 모두 참여)")
    print(f"{'사람':<10}" + "".join(f"{NAMES[c]:>8}" for c in range(4)))
    for w in sorted(set(who)):
        print(f"{w:<10}" + "".join(f"{int(((who == w) & (y == c)).sum()):>8}" for c in range(4)))
    print(f"{'합계':<10}" + "".join(f"{int((y == c).sum()):>8}" for c in range(4)))


def collect_data():
    from imu_sensor import MPU6050, Ticker, sample_row
    person = input("수집하는 사람 이름(영문/숫자): ").strip() or "anon"
    imu = MPU6050()
    imu.calibrate_gyro(100)
    os.makedirs(os.path.dirname(DATA_FILE), exist_ok=True)
    new = not os.path.isfile(DATA_FILE)
    f = open(DATA_FILE, "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if new:
        w.writerow([f"f{i}" for i in range(N_FEATURES)] + ["label", "person"] + [f"r{i}" for i in range(N_RAW)])
    print("\n=== 제스처 데이터 수집 (idle / circle / shake / tap) ===")
    for k, v in NAMES.items():
        print(f"  {k}: {v}")
    print("  q: 종료")
    try:
        while True:
            cmd = input("\n수집할 클래스 번호(0~3), 종료 q: ").strip()
            if cmd == "q":
                break
            if cmd not in ("0", "1", "2", "3"):
                continue
            label = int(cmd)
            print(f"[{NAMES[label]}] 1초 후 시작합니다...")
            time.sleep(1.0)
            print(">>> 지금 동작! (1초)")
            tk, window = Ticker(), []
            for _ in range(WINDOW_SIZE):
                dt = tk.wait()
                window.append(sample_row(imu.update(dt)))
            w.writerow(list(extract_features(window)) + [label, person] + [round(float(v), 5) for v in np.asarray(window).ravel()])
            f.flush()
            print(f"저장 ({NAMES[label]})")
    finally:
        f.close()
    status()


# ── 학습·평가 ──
def fit_models(X, y, mlp_epochs=400, seed=0):
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-9
    Z = (X - mean) / std
    mlp = MLP((N_FEATURES, 32, 16, 4), seed=seed).fit(Z, y, epochs=mlp_epochs)
    return mean, std, mlp


def evaluate(model, X, y):
    t0 = time.perf_counter()
    p = model.predict_proba(X)
    ms = (time.perf_counter() - t0) / len(X) * 1000
    pred = p.argmax(axis=1)
    cm = np.zeros((4, 4), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    return (pred == y).mean() * 100, cm, ms


def train_and_evaluate():
    if not os.path.isfile(DATA_FILE):
        print("수집된 데이터가 없다. 먼저 collect 로 모은다.")
        return
    X, y, who, R = load_csv()
    people = [str(p) for p in sorted(set(who))]
    print(f"총 {len(y)}개, 사람 {people}, 클래스별 {[int((y == c).sum()) for c in range(4)]}")
    if R is None:
        print("주의: 원본 신호가 없는 옛 형식 파일이라 증강 없이 학습한다 (동작 시작·끝 구간에서 오인식이 늘 수 있다)")
    else:
        print(f"증강: 원본 창을 시간축으로 밀어(±0.2초, ±0.4초) 학습 데이터를 {1 + len(SHIFTS)}배로 늘린다. 평가는 원래 창으로만 한다")

    def train_set(mask):
        if R is None:
            return X[mask], y[mask]
        Xa, ya = augment(R[mask], y[mask])
        return np.vstack([X[mask], Xa]), np.concatenate([y[mask], ya])
    if min(int((y == c).sum()) for c in range(4)) < 40:
        print("주의: 클래스마다 40개 이상이어야 한다 (IMU-3)")
    rng = np.random.default_rng(42)
    if len(people) >= 2:
        print("평가: 사람 하나를 통째로 빼고 학습 → 그 사람으로 시험 (새로운 사람에게도 되는지)")
        folds = [(who != p, who == p) for p in people]
    else:
        print("주의: 사람이 1명뿐이라 같은 사람의 데이터로 나눠 평가한다 (결과가 더 좋게 나온다)")
        te = np.zeros(len(y), bool)
        for c in range(4):
            idx = rng.permutation(np.where(y == c)[0])
            te[idx[:max(1, len(idx) // 4)]] = True
        folds = [(~te, te)]
    res = {"MLP": [], "k-NN": []}
    cms = {"MLP": np.zeros((4, 4), int), "k-NN": np.zeros((4, 4), int)}
    ms = {"MLP": [], "k-NN": []}
    for tr, te in folds:
        Xt, yt = train_set(tr)
        mean, std, mlp = fit_models(Xt, yt)
        models = {"MLP": GestureModel(mean, std, "MLP", mlp, Xt, yt),
                  "k-NN": GestureModel(mean, std, "k-NN", mlp, Xt, yt)}
        for name, m in models.items():
            acc, cm, t = evaluate(m, X[te], y[te])
            res[name].append(acc)
            cms[name] += cm
            ms[name].append(t)
    print("\n================ k-NN vs MLP (보고서용) ================")
    for name in ("k-NN", "MLP"):
        print(f"{name:5s}: 정확도 평균 {np.mean(res[name]):.1f}%  (fold별 {[round(a, 1) for a in res[name]]}), "
              f"샘플당 추론 {np.mean(ms[name]):.3f} ms")
        print("      혼동행렬(행=실제 idle/circle/shake/tap, 열=예측):\n" + "\n".join("       " + str(r) for r in cms[name]))
    best = "MLP" if np.mean(res["MLP"]) >= np.mean(res["k-NN"]) else "k-NN"
    Xt, yt = train_set(np.ones(len(y), bool))
    mean, std, mlp = fit_models(Xt, yt)
    GestureModel(mean, std, best, mlp, Xt, yt).save()
    print(f"\n최종 모델 {best} (전체 데이터로 다시 학습) → {MODEL_FILE}")
    if np.mean(res[best]) < 90:
        print("주의: 목표 정확도 90% 에 못 미친다 — 데이터를 더 모으거나 동작을 더 크게/일정하게 한다")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "collect":
        collect_data()
    elif cmd == "train":
        train_and_evaluate()
    elif cmd == "status":
        status()
    else:
        print(__doc__)
