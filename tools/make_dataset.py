"""
make_dataset.py — 촬영한 사진을 세션 단위로 train / val / test 로 나누고 학습용 npz 로 만든다
==========================================================================
  $ source ~/ai_lab_env/bin/activate
  $ cd ~/Embedded/PBL/tools
  $ python3 make_dataset.py

입력 : ../data/raw/<세션>/<클래스>/*.jpg        (capture.py 가 만든 사진)
출력 : ../data/processed/dataset_<크기>.npz     (X_train, y_train, X_val, y_val, X_test, y_test, 파일 이름들)
       ../data/processed/split_manifest.csv      (사진 하나하나가 어느 split 인지, 보고서용)
       ../data/processed/samples_train.jpg       (전처리된 모습 확인용 시트)

분할 규칙 (AI-1) : 같은 세션의 사진이 두 split 에 섞이지 않도록 "세션 단위"로 나눈다.
  train = s1(천장등) + s2(스탠드 백색)
  val   = s3(스탠드 전구색 + 손전등)
  test  = s4(천장등, 다른 촬영자)
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "node_a"))      # 학습·추론과 같은 전처리 함수를 가져온다
from preprocess import CLASS_NAMES, IMG_SIZE, load_image    # noqa: E402

SPLITS = {"train": ["s1", "s2"], "val": ["s3"], "test": ["s4"]}
MIN_TEST_PER_CLASS = 20        # 문제 조건 : test 는 클래스당 20장 이상

p = argparse.ArgumentParser(description="세션 단위 train/val/test 분할 + 전처리 + npz 저장")
p.add_argument("--raw", default=os.path.join(HERE, "..", "data", "raw"))
p.add_argument("--out", default=os.path.join(HERE, "..", "data", "processed"))
p.add_argument("--size", type=int, default=IMG_SIZE)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

# ── ① 세션이 두 split 에 겹치지 않는지 먼저 확인 ──
all_sessions = [s for ss in SPLITS.values() for s in ss]
assert len(all_sessions) == len(set(all_sessions)), "같은 세션이 두 split 에 들어 있다!"

# ── ② 사진을 읽고 전처리 ──
data = {k: {"x": [], "y": [], "files": [], "sessions": []} for k in SPLITS}
bad = []
for split, sessions in SPLITS.items():
    for s in sessions:
        for label, cname in enumerate(CLASS_NAMES):
            for f in sorted(glob.glob(os.path.join(a.raw, s, cname, "*.jpg"))):
                try:
                    x = load_image(f, a.size)
                except FileNotFoundError:
                    bad.append(f)
                    continue
                d = data[split]
                d["x"].append(x)
                d["y"].append(label)
                d["files"].append(os.path.relpath(f, a.raw).replace("\\", "/"))
                d["sessions"].append(s)
if bad:
    print("읽지 못한 사진:", bad)
    sys.exit(1)

# ── ③ 장수 표와 점검 ──
print(f"\n{'':8}" + "".join(f"{n:>8}" for n in CLASS_NAMES) + f"{'합계':>8}")
ok = True
counts = {}
for split in SPLITS:
    y = np.array(data[split]["y"])
    counts[split] = [int((y == i).sum()) for i in range(len(CLASS_NAMES))]
    print(f"{split:8}" + "".join(f"{c:>8}" for c in counts[split]) + f"{len(y):>8}")
    if min(counts[split]) == 0:
        print(f"  !! {split} 에 사진이 없는 클래스가 있다")
        ok = False
tot = [sum(counts[s][i] for s in SPLITS) for i in range(len(CLASS_NAMES))]
print(f"{'전체':8}" + "".join(f"{c:>8}" for c in tot) + f"{sum(tot):>8}")
for i, c in enumerate(counts["test"]):
    if c < MIN_TEST_PER_CLASS:
        print(f"  !! test 의 {CLASS_NAMES[i]} 가 {c}장 (최소 {MIN_TEST_PER_CLASS}장)")
        ok = False
for i, c in enumerate(tot):
    if c < 100:
        print(f"  !! 전체 {CLASS_NAMES[i]} 가 {c}장 (최소 100장)")
        ok = False

# 같은 파일이 두 split 에 들어갔는지 (이름 겹침) 한 번 더 확인
names = [f for d in data.values() for f in d["files"]]
assert len(names) == len(set(names)), "같은 사진이 두 번 들어갔다!"

# ── ④ npz 저장 ──
out_npz = os.path.join(a.out, f"dataset_{a.size}.npz")
arrays = {"class_names": np.array(CLASS_NAMES)}
for split, d in data.items():
    arrays[f"X_{split}"] = np.stack(d["x"]).astype(np.uint8)        # (N, 크기, 크기, 3) RGB
    arrays[f"y_{split}"] = np.array(d["y"], dtype=np.int64)          # 0 snack, 1 can, 2 box, 3 empty
    arrays[f"files_{split}"] = np.array(d["files"])
np.savez_compressed(out_npz, **arrays)
print(f"\n저장 → {os.path.abspath(out_npz)}  ({os.path.getsize(out_npz) / 1e6:.1f} MB)")
for split in SPLITS:
    print(f"  X_{split} {arrays[f'X_{split}'].shape} {arrays[f'X_{split}'].dtype}")

# ── ⑤ 분할 목록 (보고서용) ──
manifest = os.path.join(a.out, "split_manifest.csv")
with open(manifest, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["split", "session", "class", "label", "file"])
    for split, d in data.items():
        for f, y, s in zip(d["files"], d["y"], d["sessions"]):
            w.writerow([split, s, CLASS_NAMES[y], y, f])
print(f"저장 → {os.path.abspath(manifest)}")

# ── ⑥ 전처리 결과 확인용 시트 (클래스마다 무작위 10장) ──
rng = np.random.default_rng(0)
tile = a.size * 2
rows = []
for i, cname in enumerate(CLASS_NAMES):
    idx = np.nonzero(arrays["y_train"] == i)[0]
    pick = rng.choice(idx, size=min(10, len(idx)), replace=False)
    row = [cv2.resize(cv2.cvtColor(arrays["X_train"][j], cv2.COLOR_RGB2BGR), (tile, tile), interpolation=cv2.INTER_NEAREST) for j in pick]
    while len(row) < 10:
        row.append(np.zeros((tile, tile, 3), np.uint8))
    rows.append(np.hstack(row))
sheet = np.vstack(rows)
cv2.imwrite(os.path.join(a.out, "samples_train.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
print("저장 →", os.path.abspath(os.path.join(a.out, "samples_train.jpg")))

print("\n점검 결과 :", "모두 통과" if ok else "문제 있음 (위의 !! 줄을 확인)")
sys.exit(0 if ok else 1)
