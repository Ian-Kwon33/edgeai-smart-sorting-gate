"""
train_cnn.py — Node A 물체 분류 CNN 학습 → FP32 / INT8(.tflite) 변환
==========================================================================
★ PC 또는 Google Colab 에서 실행한다 (TensorFlow 필요). 라즈베리파이에서는 만들어진 .tflite 만 쓴다.

  $ pip install -r requirements_train.txt
  $ python train_cnn.py                    # 학습 + val 점검 + .tflite 저장 (test 는 보지 않는다)
  $ python train_cnn.py --final            # 마지막에 한 번만: test 점수까지 계산

입력 : ../data/processed/dataset_96.npz   (tools/make_dataset.py 가 Pi 에서 만든 파일)
출력 : ../models/node_a_cnn.keras          (학습된 가중치)
       ../models/node_a_fp32.tflite        (32비트 실수 모델)
       ../models/node_a_int8.tflite        (전정수 INT8 양자화 모델)
       ../models/labels.txt                (0 snack / 1 can / 2 box / 3 empty)
       ../models/cnn_param_table.md        (층별 출력 shape·파라미터 수·손계산식, 보고서용)
       ../models/train_report.json, training_curves.png, confusion_*.png

원칙
  - test(s4)는 튜닝 중에 보지 않는다. 모델·하이퍼파라미터는 val(s3)로 고르고, 다 정한 뒤 --final 로 한 번만 본다.
  - 증강(뒤집기·회전·이동·확대·밝기·대비·노이즈)은 학습할 때만 적용한다. 변환되는 모델에는 들어가지 않는다.
  - 빈 검사대(empty)는 학습 사진이 적으므로 클래스 가중치를 준다.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser(description="Node A CNN 학습")
p.add_argument("--data", default=os.path.join(HERE, "..", "data", "processed", "dataset_96.npz"))
p.add_argument("--out", default=os.path.join(HERE, "..", "models"))
p.add_argument("--epochs", type=int, default=150)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--width", type=int, default=8, help="첫 Conv 의 채널 수 (이후 2배씩: 8→16→32→64)")
p.add_argument("--bn", action="store_true", help="BatchNormalization 을 넣는다 (기본은 없음)")
p.add_argument("--holdout", default="", help="s1/s2/s3 중 하나를 val 로 쓰고 나머지 둘로 학습 (설정 비교용, test 는 그대로 안 봄)")
p.add_argument("--color", type=float, default=0.25, help="색 증강 세기 (채널별 밝기 곱하기 ±, 채도 ±)")
p.add_argument("--gray-p", type=float, default=0.15, help="학습 사진을 흑백으로 바꾸는 확률")
p.add_argument("--trainval", action="store_true", help="train+val(s1~s3)를 모두 학습에 쓴다. epochs 를 고정하고 조기 종료는 끈다 (설정을 정한 뒤 최종 모델용)")
p.add_argument("--quick", action="store_true", help="학습과 val 점검만 하고 끝낸다 (설정 비교용, 변환·그림 생략)")
p.add_argument("--final", action="store_true", help="마지막 평가: test 점수도 계산 (한 번만 쓸 것)")
a = p.parse_args()
a.out = os.path.abspath(a.out)         # '..' 이 섞인 경로는 TensorFlow 가 못 읽는다
os.makedirs(a.out, exist_ok=True)
tf.keras.utils.set_random_seed(a.seed)

# ───────── 1. 데이터 ─────────
d = np.load(a.data, allow_pickle=False)
NAMES = [str(n) for n in d["class_names"]]
K = len(NAMES)


def to_float(x):                      # node_a/preprocess.py 의 to_float 와 같은 식 (0~255 → 0~1)
    return x.astype(np.float32) / 255.0


Xtr_u, ytr = d["X_train"], d["y_train"]
Xva_u, yva = d["X_val"], d["y_val"]
files_va = d["files_val"]
if a.holdout:                         # train(s1,s2) + val(s3) 를 합친 뒤, 고른 세션 하나만 val 로 쓴다
    Xall = np.concatenate([d["X_train"], d["X_val"]])
    yall = np.concatenate([d["y_train"], d["y_val"]])
    fall = np.concatenate([d["files_train"], d["files_val"]])
    is_val = np.array([f.split("/")[0] == a.holdout for f in fall])
    assert is_val.any(), f"{a.holdout} 세션이 없다"
    Xtr_u, ytr, Xva_u, yva, files_va = Xall[~is_val], yall[~is_val], Xall[is_val], yall[is_val], fall[is_val]
if a.trainval:                        # 최종 모델 : val 세션까지 학습에 넣는다 (아래 'val' 점수는 학습에 쓴 사진이라 의미 없음)
    Xtr_u = np.concatenate([Xtr_u, Xva_u])
    ytr = np.concatenate([ytr, yva])
    print(f"[trainval] 학습 {len(ytr)}장 (s1+s2+s3). 'val' 점수는 학습에 쓴 사진이므로 참고하지 않는다.")
Xtr, Xva = to_float(Xtr_u), to_float(Xva_u)
Xte, yte = to_float(d["X_test"]), d["y_test"]
IMG = Xtr.shape[1]
print(f"train {Xtr.shape}  val {Xva.shape}  test {Xte.shape}  클래스 {NAMES}")

counts = np.bincount(ytr, minlength=K)
class_weight = {i: float(len(ytr) / (K * counts[i])) for i in range(K)}   # 적은 클래스일수록 크게
print("학습 장수", dict(zip(NAMES, counts.tolist())), "→ 클래스 가중치", {NAMES[i]: round(w, 2) for i, w in class_weight.items()})

# ───────── 2. 모델 (Conv–Pool 4단 + 전역 평균 풀링) ─────────
L = tf.keras.layers
USE_BN = a.bn


def build_core():
    """Conv–(BN)–ReLU–Pool 4단 → 전역 평균 풀링 → Dense. 채널 수는 width, 2·width, 4·width, 8·width"""
    f = a.width
    m = [L.Input((IMG, IMG, 3))]
    for ch in (f, f * 2, f * 4, f * 8):
        m.append(L.Conv2D(ch, 3, padding="same", activation=None if USE_BN else "relu"))
        if USE_BN:
            m.append(L.BatchNormalization(momentum=0.9))    # 층마다 값의 평균·크기를 맞춘다
            m.append(L.ReLU())
        m.append(L.MaxPooling2D(2))                         # 가로·세로 절반
    m.append(L.GlobalAveragePooling2D())                    # 위치에 상관없이 특징만 모은다
    m.append(L.Dropout(0.3))                                # 학습 때만 일부를 끈다
    m.append(L.Dense(K, activation="softmax"))              # 클래스별 확률
    return tf.keras.Sequential(m, name="node_a_cnn")


core = build_core()


class ColorJitter(L.Layer):
    """조명 색이 바뀐 것처럼 만든다 : 색 채널마다 밝기를 다르게 곱하고, 채도를 바꾸고, 가끔 흑백으로 만든다."""

    def __init__(self, strength=0.25, gray_p=0.15, **kw):
        super().__init__(**kw)
        self.strength, self.gray_p = strength, gray_p

    def call(self, x, training=None):
        if not training or self.strength <= 0:
            return x
        n = tf.shape(x)[0]
        s = self.strength
        x = x * tf.random.uniform([n, 1, 1, 3], 1 - s, 1 + s)                    # 노란 불빛·푸른 불빛 흉내
        gray = tf.reduce_mean(x, axis=-1, keepdims=True)
        sat = tf.random.uniform([n, 1, 1, 1], max(0.0, 1 - 2 * s), 1 + 2 * s)    # 채도
        x = gray + (x - gray) * sat
        to_gray = tf.cast(tf.random.uniform([n, 1, 1, 1]) < self.gray_p, x.dtype)
        x = to_gray * gray + (1 - to_gray) * x                                    # 색을 아예 지운 사진
        return tf.clip_by_value(x, 0.0, 1.0)


# 증강 : 학습할 때만 사진에 무작위 변형을 준다 (물건의 방향·위치·밝기·불빛 색이 매번 다르므로)
augment = tf.keras.Sequential([
    L.RandomFlip("horizontal_and_vertical"),
    L.RandomRotation(0.5, fill_mode="reflect"),             # ±180도
    L.RandomTranslation(0.2, 0.2, fill_mode="reflect"),     # 상하좌우 20% 이동
    L.RandomZoom(0.15, fill_mode="reflect"),                # ±15% 확대·축소
    ColorJitter(a.color, a.gray_p),                         # 불빛 색·채도·흑백
    L.RandomBrightness(0.3, value_range=(0.0, 1.0)),        # 밝기 ±30%
    L.RandomContrast(0.2),
    L.GaussianNoise(0.03),                                  # 어두운 조명의 노이즈 흉내
], name="augment")

train_model = tf.keras.Sequential([L.Input((IMG, IMG, 3)), augment, core], name="train_model")
train_model.compile(optimizer=tf.keras.optimizers.Adam(a.lr),
                    loss="sparse_categorical_crossentropy", metrics=["accuracy"])


# ───────── 3. 층별 표 (손계산과 대조) ─────────
def layer_table():
    rows = []
    total = 0
    for l in core.layers:
        out = tuple(l.output.shape[1:])
        n = l.count_params()
        if isinstance(l, L.Conv2D):
            kh, kw = l.kernel_size
            cin = l.input.shape[-1]
            formula = f"({kh}·{kw}·{cin}+1)·{l.filters}"
            assert (kh * kw * cin + 1) * l.filters == n
        elif isinstance(l, L.Dense):
            cin = l.input.shape[-1]
            formula = f"({cin}+1)·{l.units}"
            assert (cin + 1) * l.units == n
        elif isinstance(l, L.BatchNormalization):
            c = l.input.shape[-1]
            formula = f"4·{c} (학습 2·{c} + 통계 2·{c})"
            assert 4 * c == n
        else:
            formula = "0"
            assert n == 0
        total += n
        rows.append((l.__class__.__name__, "×".join(str(v) for v in out), n, formula))
    return rows, total


rows, total = layer_table()
md = ["| 층 | 출력 shape | 파라미터 수 | 손계산식 |", "|---|---|---|---|"]
md += [f"| {r[0]} | {r[1]} | {r[2]:,} | {r[3]} |" for r in rows]
md += [f"| **합계** | | **{total:,}** | 가중치 {total * 4 / 1024:.1f} KB (FP32) |"]
open(os.path.join(a.out, "cnn_param_table.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n" + "\n".join(md) + "\n")
assert total == core.count_params()


# ───────── 4. 학습 ─────────
if a.trainval:                        # val 이 없으므로 조기 종료 없이 정한 epochs 만큼만, 학습 loss 로 학습률을 낮춘다
    cbs = [tf.keras.callbacks.ReduceLROnPlateau(monitor="loss", factor=0.5, patience=8, min_lr=1e-5)]
else:
    cbs = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-5),
    ]
hist = train_model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=a.epochs, batch_size=a.batch,
                       class_weight=class_weight, callbacks=cbs, verbose=2)
core.save(os.path.join(a.out, "node_a_cnn.keras"))


# ───────── 5. 평가 도구 ─────────
def confusion(y_true, y_pred):
    m = np.zeros((K, K), int)
    for t, q in zip(y_true, y_pred):
        m[t, q] += 1
    return m


def show(name, y_true, y_pred):
    m = confusion(y_true, y_pred)
    acc = float((y_true == y_pred).mean()) * 100
    print(f"\n[{name}] 정확도 {acc:.2f} %   (행 = 실제, 열 = 예측: {NAMES})")
    print(m)
    for i in range(K):
        print(f"   {NAMES[i]:6s} {m[i, i]}/{m[i].sum()}  ({m[i, i] / max(m[i].sum(), 1) * 100:.0f} %)")
    return acc, m


def predict_keras(X):
    return core.predict(X, verbose=0).argmax(1)


report = {"classes": NAMES, "params": total, "epochs_run": len(hist.history["loss"])}
acc_va, m_va = show("val  Keras", yva, predict_keras(Xva))
report["val_keras"] = acc_va
wrong = np.nonzero(predict_keras(Xva) != yva)[0]
if len(wrong):
    print("\nval 에서 틀린 사진 (최대 12장):")
    pv = predict_keras(Xva)
    for j in wrong[:12]:
        print(f"   {files_va[j]}  실제 {NAMES[yva[j]]} → 예측 {NAMES[pv[j]]}")

print(f"RESULT holdout={a.holdout or 's3'} width={a.width} bn={USE_BN} color={a.color} gray_p={a.gray_p} | val {acc_va:.2f} % | "
      f"{len(hist.history['loss'])} epochs | 최저 val_loss {min(hist.history['val_loss']):.3f}")
if a.quick:
    sys.exit(0)

# ───────── 6. LiteRT 변환 : FP32, 전정수 INT8 ─────────
# (Keras 3 모델을 바로 변환하면 오류가 나서, SavedModel 로 한 번 내보낸 뒤 변환한다)
import tempfile
# TensorFlow 의 파일 쓰기는 한글이 든 경로를 못 읽는다 → 경로가 영어가 아니면 영어 경로에 잠깐 만들어 쓴다
base = a.out if a.out.isascii() else ("C:/Users/Public" if os.name == "nt" else tempfile.gettempdir())
saved = os.path.join(base, "_node_a_saved_model")
shutil.rmtree(saved, ignore_errors=True)
core.export(saved)
fp32 = tf.lite.TFLiteConverter.from_saved_model(saved).convert()
open(os.path.join(a.out, "node_a_fp32.tflite"), "wb").write(fp32)

rng = np.random.default_rng(a.seed)
rep_idx = rng.choice(len(Xtr), size=min(200, len(Xtr)), replace=False)


def representative():                     # 실수 범위(min/max)를 재기 위한 대표 사진 (증강 안 한 train)
    for i in rep_idx:
        yield [Xtr[i:i + 1]]


conv = tf.lite.TFLiteConverter.from_saved_model(saved)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = representative
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8
conv.inference_output_type = tf.int8
int8 = conv.convert()
open(os.path.join(a.out, "node_a_int8.tflite"), "wb").write(int8)
shutil.rmtree(saved, ignore_errors=True)
open(os.path.join(a.out, "labels.txt"), "w", encoding="utf-8").write(
    "\n".join(f"{i} {n} class_id={[0, 1, 2, 0xFE][i]}" for i, n in enumerate(NAMES)) + "\n")
print(f"\nFP32 모델 {len(fp32) / 1024:.1f} KB / INT8 모델 {len(int8) / 1024:.1f} KB (×{len(fp32) / len(int8):.1f} 작음)")
report["size_kb"] = {"fp32": round(len(fp32) / 1024, 1), "int8": round(len(int8) / 1024, 1)}

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    Interpreter = tf.lite.Interpreter


def predict_tflite(path, X):
    itp = Interpreter(model_content=open(path, "rb").read())    # 한글 경로는 파일로 못 열어서 내용을 읽어 넘긴다
    itp.allocate_tensors()
    i, o = itp.get_input_details()[0], itp.get_output_details()[0]
    out = []
    for x in X:
        x = x[None]
        if i["dtype"] == np.int8:
            s, z = i["quantization"]
            x = np.clip(np.round(x / s) + z, -128, 127).astype(np.int8)
        itp.set_tensor(i["index"], x)
        itp.invoke()
        out.append(int(itp.get_tensor(o["index"])[0].argmax()))
    return np.array(out)


for tag, name in (("fp32", "node_a_fp32.tflite"), ("int8", "node_a_int8.tflite")):
    acc, _ = show(f"val  {tag} tflite", yva, predict_tflite(os.path.join(a.out, name), Xva))
    report[f"val_{tag}_tflite"] = acc

# ───────── 7. 마지막 평가 : test (--final 일 때만) ─────────
m_te = None
if a.final:
    print("\n" + "=" * 60 + "\n최종 평가 : test (s4, 다른 촬영자)\n" + "=" * 60)
    acc_te, m_te = show("test Keras", yte, predict_keras(Xte))
    report["test_keras"] = acc_te
    for tag, name in (("fp32", "node_a_fp32.tflite"), ("int8", "node_a_int8.tflite")):
        acc, _ = show(f"test {tag} tflite", yte, predict_tflite(os.path.join(a.out, name), Xte))
        report[f"test_{tag}_tflite"] = acc
else:
    print("\n(test 는 아직 보지 않았다. 모델을 다 정한 뒤 --final 로 한 번만 실행)")

json.dump(report, open(os.path.join(a.out, "train_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# ───────── 8. 그림 (matplotlib 이 있을 때) ─────────
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(hist.history["loss"], label="train")
    ax[0].plot(hist.history["val_loss"], label="val")
    ax[0].set_title("loss"); ax[0].legend()
    ax[1].plot(hist.history["accuracy"], label="train")
    ax[1].plot(hist.history["val_accuracy"], label="val")
    ax[1].set_title("accuracy"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "training_curves.png"), dpi=130); plt.close(fig)

    for tag, m in (("val", m_va), ("test", m_te)):
        if m is None:
            continue
        fig, axx = plt.subplots(figsize=(4, 3.6))
        axx.imshow(m, cmap="Blues")
        axx.set_xticks(range(K)); axx.set_xticklabels(NAMES, rotation=30)
        axx.set_yticks(range(K)); axx.set_yticklabels(NAMES)
        for i in range(K):
            for j in range(K):
                axx.text(j, i, m[i, j], ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else "black")
        axx.set_xlabel("predicted"); axx.set_ylabel("actual"); axx.set_title(f"confusion ({tag})")
        fig.tight_layout(); fig.savefig(os.path.join(a.out, f"confusion_{tag}.png"), dpi=130); plt.close(fig)
except ImportError:
    print("matplotlib 이 없어 그림은 만들지 않았다")

print("\n저장 위치 :", os.path.abspath(a.out))
