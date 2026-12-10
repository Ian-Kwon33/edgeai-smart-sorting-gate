"""
train_pretrained.py — 공개 모델(ImageNet으로 미리 학습된 MobileNetV2)을 우리 사진으로 이어서 학습 (전이학습)
==========================================================================
직접 설계한 CNN(train_cnn.py)과 같은 데이터·같은 평가 방식으로 비교하려고 만든 스크립트.
PC 또는 Colab 에서 실행한다 (TensorFlow 필요, 처음 한 번 가중치를 인터넷에서 받는다).

  $ python train_pretrained.py --quick --holdout s1     # 설정 비교: s1 을 val 로 빼고 학습 (s2, s3 도 같게)
  $ python train_pretrained.py --trainval --final       # 최종: s1~s3 로 학습하고 test 를 한 번 평가

학습 순서 (2단계)
  1단계 : 미리 학습된 부분(특징 추출기)은 얼려 두고 맨 끝 분류층(4 클래스)만 학습
  2단계 : 특징 추출기도 아주 작은 학습률로 같이 조금씩 고친다 (BatchNorm 통계는 얼려 둔다)

입력 : ../data/processed/dataset_96.npz  (0~255 RGB, 96x96)  → 모델 안에서 -1~1 로 바꾼다
출력 : ../models/pre_*  (직접 설계한 모델 파일과 섞이지 않게 이름 앞에 pre_ 를 붙인다)
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser(description="MobileNetV2 전이학습")
p.add_argument("--data", default=os.path.join(HERE, "..", "data", "processed", "dataset_96.npz"))
p.add_argument("--out", default=os.path.join(HERE, "..", "models"))
p.add_argument("--alpha", type=float, default=0.35, help="MobileNetV2 폭 (0.35, 0.5, 0.75, 1.0). 작을수록 가볍다")
p.add_argument("--epochs1", type=int, default=12, help="1단계 epoch (분류층만)")
p.add_argument("--epochs2", type=int, default=40, help="2단계 epoch (전체 미세조정)")
p.add_argument("--lr1", type=float, default=1e-3)
p.add_argument("--lr2", type=float, default=2e-4)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--holdout", default="", help="s1/s2/s3 중 하나를 val 로 쓰고 나머지 둘로 학습 (설정 비교용)")
p.add_argument("--trainval", action="store_true", help="s1+s2+s3 를 모두 학습에 쓴다 (최종 모델, 조기 종료 끔)")
p.add_argument("--quick", action="store_true", help="학습과 val 점검만 하고 끝낸다")
p.add_argument("--final", action="store_true", help="test 점수도 계산 (최종 모델에서 한 번만)")
p.add_argument("--fixed", action="store_true", help="조기 종료 없이 정한 epochs 만큼 학습 (최종 모델과 같은 방식의 교차검증)")
p.add_argument("--probs", default="", help="val 예측 확률을 저장할 npz (τ 결정용)")
a = p.parse_args()
a.out = os.path.abspath(a.out)
os.makedirs(a.out, exist_ok=True)
tf.keras.utils.set_random_seed(a.seed)
L = tf.keras.layers

# ───────── 1. 데이터 (train_cnn.py 와 같은 규칙) ─────────
d = np.load(a.data, allow_pickle=False)
NAMES = [str(n) for n in d["class_names"]]
K = len(NAMES)
Xtr_u, ytr = d["X_train"], d["y_train"]
Xva_u, yva = d["X_val"], d["y_val"]
files_va = d["files_val"]
if a.holdout:
    Xall = np.concatenate([d["X_train"], d["X_val"]])
    yall = np.concatenate([d["y_train"], d["y_val"]])
    fall = np.concatenate([d["files_train"], d["files_val"]])
    is_val = np.array([f.split("/")[0] == a.holdout for f in fall])
    assert is_val.any(), f"{a.holdout} 세션이 없다"
    Xtr_u, ytr, Xva_u, yva, files_va = Xall[~is_val], yall[~is_val], Xall[is_val], yall[is_val], fall[is_val]
if a.trainval:
    Xtr_u = np.concatenate([Xtr_u, Xva_u])
    ytr = np.concatenate([ytr, yva])
    print(f"[trainval] 학습 {len(ytr)}장 (s1+s2+s3). 'val' 점수는 학습에 쓴 사진이므로 참고하지 않는다.")


def to_float(x):                       # node_a/preprocess.py 의 to_float 와 같다 (0~255 → 0~1)
    return x.astype(np.float32) / 255.0


Xtr, Xva, Xte, yte = to_float(Xtr_u), to_float(Xva_u), to_float(d["X_test"]), d["y_test"]
IMG = Xtr.shape[1]
counts = np.bincount(ytr, minlength=K)
class_weight = {i: float(len(ytr) / (K * counts[i])) for i in range(K)}
print(f"train {Xtr.shape} val {Xva.shape} test {Xte.shape} | 학습 장수 {dict(zip(NAMES, counts.tolist()))}")

# ───────── 2. 모델 : 공개 MobileNetV2 + 우리 분류층 ─────────
base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), alpha=a.alpha, include_top=False, weights="imagenet")
inp = L.Input((IMG, IMG, 3))
x = L.Rescaling(2.0, offset=-1.0)(inp)                  # 0~1 → -1~1 (MobileNetV2 가 학습된 입력 범위)
x = base(x, training=False)                             # BatchNorm 은 항상 '평가 모드' (작은 데이터에서 안정적)
x = L.GlobalAveragePooling2D()(x)
x = L.Dropout(0.3)(x)
out = L.Dense(K, activation="softmax")(x)
core = tf.keras.Model(inp, out, name="node_a_mobilenetv2")

augment = tf.keras.Sequential([                         # train_cnn.py 와 같은 증강 (색 증강은 효과가 없어서 뺐다)
    L.RandomFlip("horizontal_and_vertical"),
    L.RandomRotation(0.5, fill_mode="reflect"),
    L.RandomTranslation(0.2, 0.2, fill_mode="reflect"),
    L.RandomZoom(0.15, fill_mode="reflect"),
    L.RandomBrightness(0.3, value_range=(0.0, 1.0)),
    L.RandomContrast(0.2),
    L.GaussianNoise(0.03),
], name="augment")
train_model = tf.keras.Sequential([L.Input((IMG, IMG, 3)), augment, core], name="train_model")
n_all, n_base = core.count_params(), base.count_params()
print(f"파라미터 전체 {n_all:,} (미리 학습된 부분 {n_base:,} + 분류층 {n_all - n_base:,})")


def compile_model(lr):
    train_model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def callbacks(patience):
    if a.trainval or a.fixed:
        return [tf.keras.callbacks.ReduceLROnPlateau(monitor="loss", factor=0.5, patience=6, min_lr=1e-6)]
    return [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)]


# ───────── 3. 학습 : 1단계(분류층만) → 2단계(미세조정) ─────────
base.trainable = False
compile_model(a.lr1)
h1 = train_model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=a.epochs1, batch_size=a.batch,
                     class_weight=class_weight, callbacks=callbacks(6), verbose=2)
base.trainable = True
for l in base.layers:
    if isinstance(l, L.BatchNormalization):
        l.trainable = False                            # BN 통계는 고정
compile_model(a.lr2)
h2 = train_model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=a.epochs2, batch_size=a.batch,
                     class_weight=class_weight, callbacks=callbacks(12), verbose=2)
ep2 = len(h2.history["loss"])


# ───────── 4. 평가 ─────────
def confusion(y_true, y_pred):
    m = np.zeros((K, K), int)
    for t, q in zip(y_true, y_pred):
        m[t, q] += 1
    return m


def show(name, y_true, y_pred):
    m = confusion(y_true, y_pred)
    acc = float((y_true == y_pred).mean()) * 100
    print(f"\n[{name}] 정확도 {acc:.2f} %   (행 = 실제, 열 = 예측: {NAMES})\n{m}")
    per = [m[i, i] / max(m[i].sum(), 1) * 100 for i in range(K)]
    for i in range(K):
        print(f"   {NAMES[i]:6s} {m[i, i]}/{m[i].sum()}  ({per[i]:.0f} %)")
    return acc, per


pv = core.predict(Xva, verbose=0).argmax(1)
acc_va, per_va = show("val  Keras", yva, pv)
print(f"RESULT holdout={a.holdout or 's3'} alpha={a.alpha} | val {acc_va:.2f} % | " +
      " ".join(f"{NAMES[i]} {per_va[i]:.0f}" for i in range(K)) + f" | 2단계 {ep2} epochs")
if a.probs:
    np.savez(a.probs, probs=core.predict(Xva, verbose=0), y=yva, files=files_va)
if a.quick:
    sys.exit(0)

core.save(os.path.join(a.out, "pre_node_a_mobilenetv2.keras"))
report = {"model": f"MobileNetV2 alpha={a.alpha} (ImageNet)", "params": n_all, "epochs": [len(h1.history['loss']), ep2],
          "val_keras": acc_va}

# ───────── 5. LiteRT 변환 (FP32, INT8) ─────────
base_dir = a.out if a.out.isascii() else ("C:/Users/Public" if os.name == "nt" else tempfile.gettempdir())
saved = os.path.join(base_dir, "_pre_saved_model")
shutil.rmtree(saved, ignore_errors=True)
core.export(saved)
fp32 = tf.lite.TFLiteConverter.from_saved_model(saved).convert()
open(os.path.join(a.out, "pre_node_a_fp32.tflite"), "wb").write(fp32)
rep_idx = np.random.default_rng(a.seed).choice(len(Xtr), size=min(200, len(Xtr)), replace=False)


def representative():
    for i in rep_idx:
        yield [Xtr[i:i + 1]]


conv = tf.lite.TFLiteConverter.from_saved_model(saved)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = representative
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8
conv.inference_output_type = tf.int8
int8 = conv.convert()
open(os.path.join(a.out, "pre_node_a_int8.tflite"), "wb").write(int8)
shutil.rmtree(saved, ignore_errors=True)
print(f"\nFP32 모델 {len(fp32) / 1024:.1f} KB / INT8 모델 {len(int8) / 1024:.1f} KB")
report["size_kb"] = {"fp32": round(len(fp32) / 1024, 1), "int8": round(len(int8) / 1024, 1)}

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    Interpreter = tf.lite.Interpreter


def predict_tflite(path, X):
    itp = Interpreter(model_content=open(path, "rb").read())     # 한글 경로 대응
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


# ───────── 6. 최종 평가 : test (--final 일 때만) ─────────
if a.final:
    print("\n" + "=" * 60 + "\n최종 평가 : test (s4)  ※ 이전 모델 진단 때 s4를 한 번 열어 본 적이 있다\n" + "=" * 60)
    acc, per = show("test Keras", yte, core.predict(Xte, verbose=0).argmax(1))
    report["test_keras"], report["test_keras_per_class"] = acc, dict(zip(NAMES, [round(v, 1) for v in per]))
    for tag in ("fp32", "int8"):
        acc, _ = show(f"test {tag} tflite", yte, predict_tflite(os.path.join(a.out, f"pre_node_a_{tag}.tflite"), Xte))
        report[f"test_{tag}_tflite"] = acc
json.dump(report, open(os.path.join(a.out, "pre_train_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\n저장 위치 :", a.out)
