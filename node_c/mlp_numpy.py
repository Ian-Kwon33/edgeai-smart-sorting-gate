"""
mlp_numpy.py — NumPy 만으로 만든 MLP (IMU-4: 순전파·역전파 직접 구현)
==========================================================================
  구조: 입력 24 → 은닉 32 (ReLU) → 은닉 16 (ReLU) → 출력 4 (Softmax)
  손실: 교차 엔트로피, 학습: 미니배치 SGD + 모멘텀 (sklearn 을 쓰지 않는다)

  net = MLP((24, 32, 16, 4))
  net.fit(X_표준화됨, y)            # y 는 0~3 정수
  p = net.predict_proba(X)         # (N, 4) 확률
"""
import numpy as np


class MLP:
    def __init__(self, sizes=(24, 32, 16, 4), seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = tuple(sizes)
        # He 초기화: ReLU 에서 값이 한쪽으로 쏠리지 않게 √(2/입력수) 로 시작
        self.W = [rng.normal(0.0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    # ── 순전파 ──
    def _forward(self, X):
        acts = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            if i < len(self.W) - 1:
                acts.append(np.maximum(z, 0.0))                 # ReLU
            else:
                z = z - z.max(axis=1, keepdims=True)            # softmax 오버플로 방지
                e = np.exp(z)
                acts.append(e / e.sum(axis=1, keepdims=True))
        return acts

    def predict_proba(self, X):
        return self._forward(np.atleast_2d(X))[-1]

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    # ── 학습(역전파) ──
    def fit(self, X, y, epochs=400, lr=0.05, batch=32, momentum=0.9, l2=1e-4, seed=0):
        rng = np.random.default_rng(seed)
        n, k = len(X), self.sizes[-1]
        Y = np.eye(k)[y]
        vW = [np.zeros_like(w) for w in self.W]
        vb = [np.zeros_like(b) for b in self.b]
        for _ in range(epochs):
            order = rng.permutation(n)
            for s in range(0, n, batch):
                idx = order[s:s + batch]
                acts = self._forward(X[idx])
                delta = (acts[-1] - Y[idx]) / len(idx)          # softmax + 교차엔트로피의 기울기는 (예측 - 정답)
                for i in range(len(self.W) - 1, -1, -1):
                    gW = acts[i].T @ delta + l2 * self.W[i]
                    gb = delta.sum(axis=0)
                    if i > 0:
                        delta = (delta @ self.W[i].T) * (acts[i] > 0)   # ReLU 미분
                    vW[i] = momentum * vW[i] - lr * gW
                    vb[i] = momentum * vb[i] - lr * gb
                    self.W[i] += vW[i]
                    self.b[i] += vb[i]
        return self

    # ── 저장·불러오기 ──
    def state(self):
        d = {f"W{i}": w for i, w in enumerate(self.W)}
        d.update({f"b{i}": b for i, b in enumerate(self.b)})
        d["sizes"] = np.array(self.sizes)
        return d

    @classmethod
    def from_state(cls, d):
        net = cls(tuple(int(x) for x in d["sizes"]))
        net.W = [d[f"W{i}"] for i in range(len(net.W))]
        net.b = [d[f"b{i}"] for i in range(len(net.b))]
        return net


if __name__ == "__main__":
    # 자체 점검: 기울기(역전파)가 수치 미분과 맞는지, 간단한 문제를 푸는지
    rng = np.random.default_rng(1)
    net = MLP((6, 8, 5, 3), seed=2)
    X, y = rng.normal(size=(10, 6)), rng.integers(0, 3, 10)
    Y = np.eye(3)[y]

    def loss():
        p = net.predict_proba(X)
        return -np.mean(np.sum(Y * np.log(p + 1e-12), axis=1))
    acts = net._forward(X)
    delta = (acts[-1] - Y) / len(X)
    gW_last = acts[-2].T @ delta                                # 마지막 층 W 의 해석적 기울기
    num = np.zeros_like(net.W[-1])
    for i in range(num.shape[0]):
        for j in range(num.shape[1]):
            net.W[-1][i, j] += 1e-5
            lp = loss()
            net.W[-1][i, j] -= 2e-5
            lm = loss()
            net.W[-1][i, j] += 1e-5
            num[i, j] = (lp - lm) / 2e-5
    assert np.allclose(gW_last, num, atol=1e-6), np.abs(gW_last - num).max()
    # 3개 덩어리를 구분하는 문제
    c = np.array([[3, 0], [-3, 0], [0, 3]], float)
    yy = rng.integers(0, 3, 300)
    XX = c[yy] + rng.normal(0, 0.5, (300, 2))
    m = MLP((2, 8, 3), seed=0).fit(XX, yy, epochs=100)
    acc = (m.predict(XX) == yy).mean()
    print(f"역전파 기울기 = 수치 미분 확인 OK, 간단한 3분류 정확도 {acc * 100:.1f}%")
    assert acc > 0.95
