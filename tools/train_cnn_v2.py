"""
train_cnn_v2.py — 직접 설계한 CNN 개선판 (사전학습 가중치를 쓰지 않는다, AI-2)
==========================================================================
PC 에서 실행한다 (TensorFlow 필요).

설정 고르기 : 촬영 세션 하나를 빼고 학습해서 그 세션으로 점수를 낸다 (s1, s2, s3 돌아가며).
              test(s4)는 이 단계에서 읽지 않는다.
    $ python train_cnn_v2.py --config C --holdout s1 --out <결과폴더>
최종 모델   : 고른 설정으로 s1+s2+s3 전부 학습 → .tflite 저장 → test(s4) 평가
    $ python train_cnn_v2.py --config C --final --out ../models

기존 train_cnn.py 에서 바뀐 점 : 채널 8 → 16, 학습 횟수 55 → 250 (cosine 학습률),
label smoothing, 가림(cutout) 증강, 설정 C·E 는 블록마다 합성곱 2번.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np

CONFIGS = {   # width = 첫 합성곱 채널 수, convs = 블록당 합성곱 횟수, color = 색 증강 세기, cut = 가림 확률
    "A": dict(width=8,  convs=1, color=0.0,  gray=0.0,  cut=0.0, epochs=55,  smooth=0.0),   # 이전 설정 (비교 기준)
    "B": dict(width=16, convs=1, color=0.15, gray=0.10, cut=0.5, epochs=250, smooth=0.05),
    "C": dict(width=16, convs=2, color=0.15, gray=0.10, cut=0.5, epochs=250, smooth=0.05),
    "E": dict(width=16, convs=2, color=0.30, gray=0.20, cut=0.5, epochs=300, smooth=0.05),
    "F": dict(width=16, convs=1, color=0.0,  gray=0.0,  cut=0.0, epochs=250, smooth=0.0),
}

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser(description="직접 설계 CNN 개선")
p.add_argument("--config", default="C", choices=sorted(CONFIGS))
p.add_argument("--holdout", default="", help="s1/s2/s3 : 그 세션을 빼고 학습해서 그 세션으로 점수를 낸다")
p.add_argument("--final", action="store_true", help="s1+s2+s3 로 학습, tflite 저장, test 평가")
p.add_argument("--data", default=os.path.join(HERE, "..", "data", "processed", "dataset_96.npz"))
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--threads", type=int, default=0)
a = p.parse_args()
assert bool(a.holdout) != a.final, "--holdout 와 --final 중 하나만 준다"
cfg = CONFIGS[a.config]
a.out = os.path.abspath(a.out)
os.makedirs(a.out, exist_ok=True)

import tensorflow as tf  # noqa: E402

if a.threads:
    tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
tf.keras.utils.set_random_seed(a.seed)
L = tf.keras.layers

# ───────── 데이터 ─────────
d = np.load(a.data, allow_pickle=False)
NAMES = [str(n) for n in d["class_names"]]
K = len(NAMES)
X = np.concatenate([d["X_train"], d["X_val"]]).astype(np.float32) / 255.0   # s1, s2, s3
y = np.concatenate([d["y_train"], d["y_val"]])
files = np.concatenate([d["files_train"], d["files_val"]])
session = np.array([str(f).split("/")[0] for f in files])
if a.holdout.startswith("r"):                  # r1/r2/r3 : 세션을 무시하고 무작위 3등분 (Q3 비교용)
    val = np.random.default_rng(123).permutation(len(y)) % 3 == int(a.holdout[1]) - 1
else:
    val = session == a.holdout
Xtr, ytr = X[~val], y[~val]
counts = np.bincount(ytr, minlength=K)
weight = (len(ytr) / (K * counts)).astype(np.float32)


# ───────── 모델 : (Conv–BN–ReLU)×convs → MaxPool 을 4번 → 전역 평균 → Dense ─────────
def build_core():
    layers = [L.Input((96, 96, 3))]
    for i in range(4):
        ch = cfg["width"] * 2 ** i
        for _ in range(cfg["convs"]):
            layers += [L.Conv2D(ch, 3, padding="same"), L.BatchNormalization(momentum=0.9), L.ReLU()]
        layers.append(L.MaxPooling2D(2))
    layers += [L.GlobalAveragePooling2D(), L.Dropout(0.3), L.Dense(K, activation="softmax")]
    return tf.keras.Sequential(layers, name="node_a_cnn_v2")


class ColorAndCutout(L.Layer):
    """조명 색 바꾸기(채널별 곱, 채도, 흑백) + 사진 일부를 네모로 가리기. 학습할 때만."""

    def __init__(self, color, gray, cut, **kw):
        super().__init__(**kw)
        self.color, self.gray, self.cut = color, gray, cut

    def call(self, x, training=None):
        if not training:
            return x
        n = tf.shape(x)[0]
        if self.color > 0:
            s = self.color
            x = x * tf.random.uniform([n, 1, 1, 3], 1 - s, 1 + s)
        mean = tf.reduce_mean(x, axis=-1, keepdims=True)
        if self.color > 0:
            x = mean + (x - mean) * tf.random.uniform([n, 1, 1, 1], max(0.0, 1 - 2 * self.color), 1 + 2 * self.color)
        if self.gray > 0:
            g = tf.cast(tf.random.uniform([n, 1, 1, 1]) < self.gray, x.dtype)
            x = g * mean + (1 - g) * x
        if self.cut > 0:
            size = tf.random.uniform([n, 1], 12, 32)                      # 가리는 네모 한 변 (픽셀)
            cx, cy = tf.random.uniform([n, 1], 0, 96), tf.random.uniform([n, 1], 0, 96)
            r = tf.cast(tf.range(96), tf.float32)[None, :]
            row = tf.cast(tf.abs(r - cy) < size / 2, x.dtype)
            col = tf.cast(tf.abs(r - cx) < size / 2, x.dtype)
            hole = row[:, :, None, None] * col[:, None, :, None]
            hole = hole * tf.cast(tf.random.uniform([n, 1, 1, 1]) < self.cut, x.dtype)
            x = x * (1 - hole) + 0.5 * hole
        return tf.clip_by_value(x, 0.0, 1.0)


augment = tf.keras.Sequential([
    L.RandomFlip("horizontal_and_vertical"),
    L.RandomRotation(0.5, fill_mode="reflect"),
    L.RandomTranslation(0.2, 0.2, fill_mode="reflect"),
    L.RandomZoom(0.15, fill_mode="reflect"),
    L.RandomBrightness(0.3, value_range=(0.0, 1.0)),
    L.RandomContrast(0.2),
    L.GaussianNoise(0.03),
    ColorAndCutout(cfg["color"], cfg["gray"], cfg["cut"]),
], name="augment")

core = build_core()
train_model = tf.keras.Sequential([L.Input((96, 96, 3)), augment, core])
steps = int(np.ceil(len(ytr) / 32))
lr = tf.keras.optimizers.schedules.CosineDecay(1e-4, decay_steps=steps * cfg["epochs"], alpha=0.02,
                                               warmup_target=4e-3, warmup_steps=steps * 5)
smooth = cfg["smooth"]


def loss_fn(y_true, y_pred):
    t = tf.one_hot(tf.cast(tf.reshape(y_true, [-1]), tf.int32), K)
    w = tf.reduce_sum(t * weight, axis=-1)
    return w * tf.keras.losses.categorical_crossentropy(t, y_pred, label_smoothing=smooth)


train_model.compile(optimizer=tf.keras.optimizers.AdamW(lr, weight_decay=0.02), loss=loss_fn, metrics=["accuracy"])
tag = f"{a.config}_{a.holdout or 'final'}_seed{a.seed}"
print(f"[{tag}] 학습 {len(ytr)}장, 파라미터 {core.count_params():,}, {cfg}", flush=True)
t0 = time.time()
hist = train_model.fit(Xtr, ytr, epochs=cfg["epochs"], batch_size=32, verbose=0, shuffle=True,
                       callbacks=[tf.keras.callbacks.LambdaCallback(on_epoch_end=lambda e, lg: print(
                           f"[{tag}] epoch {e + 1}/{cfg['epochs']} loss {lg['loss']:.3f} acc {lg['accuracy']:.3f} "
                           f"{time.time() - t0:.0f}s", flush=True) if (e + 1) % 25 == 0 or e == 0 else None)])


def confusion(t, q):
    m = np.zeros((K, K), int)
    for i, j in zip(t, q):
        m[i, j] += 1
    return m


if a.holdout:                                      # ── 설정 고르기용 점수 ──
    probs = core.predict(X[val], verbose=0)
    acc = float((probs.argmax(1) == y[val]).mean()) * 100
    np.savez(os.path.join(a.out, f"oof_{tag}.npz"), probs=probs, y=y[val], files=files[val])
    print(f"RESULT config={a.config} holdout={a.holdout} seed={a.seed} acc={acc:.2f} time={time.time() - t0:.0f}s")
    print(confusion(y[val], probs.argmax(1)))
    raise SystemExit(0)

# ───────── 최종 : 저장, LiteRT 변환, test 평가 ─────────
core.save(os.path.join(a.out, "node_a_v2.keras"))
rows, total = [], 0
for l in core.layers:
    out = "×".join(str(v) for v in l.output.shape[1:])
    n = l.count_params()
    if isinstance(l, L.Conv2D):
        f = f"(3·3·{l.input.shape[-1]}+1)·{l.filters}"
    elif isinstance(l, L.Dense):
        f = f"({l.input.shape[-1]}+1)·{l.units}"
    elif isinstance(l, L.BatchNormalization):
        c = l.input.shape[-1]
        f = f"4·{c}"
    else:
        f = "0"
    total += n
    rows.append([l.__class__.__name__, out, n, f])
assert total == core.count_params()

base = a.out if a.out.isascii() else "C:/Users/Public"
saved = os.path.join(base, "_node_a_v2_saved")
shutil.rmtree(saved, ignore_errors=True)
core.export(saved)
fp32 = tf.lite.TFLiteConverter.from_saved_model(saved).convert()
rep = np.random.default_rng(a.seed).choice(len(Xtr), size=min(200, len(Xtr)), replace=False)
conv = tf.lite.TFLiteConverter.from_saved_model(saved)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = lambda: ([Xtr[i:i + 1]] for i in rep)
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8
conv.inference_output_type = tf.int8
int8 = conv.convert()
shutil.rmtree(saved, ignore_errors=True)
open(os.path.join(a.out, "node_a_v2_fp32.tflite"), "wb").write(fp32)
open(os.path.join(a.out, "node_a_v2_int8.tflite"), "wb").write(int8)


def tflite_probs(content, data):
    itp = tf.lite.Interpreter(model_content=content)
    itp.allocate_tensors()
    i, o = itp.get_input_details()[0], itp.get_output_details()[0]
    res = []
    for x in data:
        x = x[None]
        if i["dtype"] == np.int8:
            s, z = i["quantization"]
            x = np.clip(np.round(x / s) + z, -128, 127).astype(np.int8)
        itp.set_tensor(i["index"], x)
        itp.invoke()
        v = itp.get_tensor(o["index"])[0].astype(np.float32)
        if o["dtype"] == np.int8:
            s, z = o["quantization"]
            v = (v - z) * s
        res.append(v)
    return np.array(res)


Xte, yte = d["X_test"].astype(np.float32) / 255.0, d["y_test"]
report = {"config": a.config, "cfg": cfg, "params": total, "table": rows, "train_images": int(len(ytr)),
          "size_kb": {"fp32": round(len(fp32) / 1024, 1), "int8": round(len(int8) / 1024, 1)}}
out_probs = {}
for tag2, content in (("fp32", fp32), ("int8", int8)):
    pr = tflite_probs(content, Xte)
    out_probs[tag2] = pr
    m = confusion(yte, pr.argmax(1))
    acc = float((pr.argmax(1) == yte).mean()) * 100
    report[f"test_{tag2}"] = {"acc": acc, "confusion": m.tolist()}
    print(f"[test {tag2}] {acc:.2f} %\n{m}")
np.savez(os.path.join(a.out, "node_a_v2_test_probs.npz"), y=yte, **out_probs)
json.dump(report, open(os.path.join(a.out, "node_a_v2_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("저장 :", a.out)
