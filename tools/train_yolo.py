"""
M1 symbol detector - training pipeline for the Symbols dataset.

Cleans the 180 raw classes down to 92 using tools/class_mapping.csv,
then trains a YOLO detector.

Runs on Kaggle (Save Version / Commit) or Colab.
Before running:
  - Kaggle: attach dataset fatimsss1111/symbols, enable GPU + Internet,
            then use Save Version (Commit) so the run survives a disconnect.
  - Colab:  set Runtime > T4 GPU. /content is wiped when the session ends,
            so download the weights or save them to Drive.

Results (identical settings, seed=42, imgsz=640, batch=16):
  YOLO11m  mAP@0.5 = 0.487   best epoch 7    1.42 h
  YOLO26m  mAP@0.5 = 0.523   best epoch 28   3.37 h
See tools/YOLO_RESULTS.md
"""

import glob
import os
import shutil

import pandas as pd
import torch
from ultralytics import YOLO

# ---------------------------------------------------------------- config
MODEL = "yolo26m.pt"       # or "yolo11m.pt"
RUN_NAME = "pid_m1_clean"
EPOCHS = 50
IMGSZ = 640
BATCH = 16
PATIENCE = 10
SEED = 42

ON_KAGGLE = os.path.isdir("/kaggle/input")
BASE = "/kaggle/working" if ON_KAGGLE else "/content"
OUT = f"{BASE}/ds"
SPLITS = ["train", "valid", "test"]

# ------------------------------------------------------------- locate data
if ON_KAGGLE:
    SRC = "/kaggle/input"
else:
    import kagglehub
    SRC = kagglehub.dataset_download("fatimsss1111/symbols")

ROOT = os.path.dirname(glob.glob(f"{SRC}/**/data.yaml", recursive=True)[0])
print("Dataset:", ROOT)

# -------------------------------------------------- build the class remap
mapping = pd.read_csv(glob.glob(f"{SRC}/**/class_mapping.csv", recursive=True)[0])
mapping.columns = ["old_id", "old_name", "new_name", "action", "boxes"]

kept = mapping[mapping.action.isin(["keep", "rename_or_merge"])]
names = sorted(kept.new_name.unique().tolist())
old_to_new = {int(row.old_id): names.index(row.new_name) for row in kept.itertuples()}

print(f"Classes after cleaning: {len(names)} (was {len(mapping)})")
print(f"Dropped classes: {len(mapping) - len(old_to_new)}")

# ------------------------------------------------- copy images unchanged
for split in SPLITS:
    src = f"{ROOT}/{split}/images"
    if os.path.isdir(src):
        shutil.copytree(src, f"{OUT}/{split}/images", dirs_exist_ok=True)

# ------------------------------------- rewrite labels with the new ids
total_kept = total_dropped = 0

for split in SPLITS:
    os.makedirs(f"{OUT}/{split}/labels", exist_ok=True)

    for label_file in glob.glob(f"{ROOT}/{split}/labels/*.txt"):
        new_lines = []

        with open(label_file) as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue

                old_id = int(parts[0])
                if old_id in old_to_new:
                    new_lines.append(f"{old_to_new[old_id]} {' '.join(parts[1:])}\n")
                    total_kept += 1
                else:
                    total_dropped += 1

        out_file = f"{OUT}/{split}/labels/" + os.path.basename(label_file)
        with open(out_file, "w") as f:
            f.writelines(new_lines)

print(f"Boxes kept: {total_kept} | dropped: {total_dropped}")

# ------------------------------------------------------ write data.yaml
with open(f"{OUT}/data.yaml", "w") as f:
    f.write(f"train: {OUT}/train/images\n")
    f.write(f"val: {OUT}/valid/images\n")
    f.write(f"test: {OUT}/test/images\n")
    f.write(f"nc: {len(names)}\n")
    f.write(f"names: {names}\n")

print("Setup done")

# ------------------------------------------------------------- training
print("CUDA:", torch.cuda.is_available())

model = YOLO(MODEL)
model.train(
    data=f"{OUT}/data.yaml",
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=BATCH,
    patience=PATIENCE,
    project=f"{BASE}/runs",
    name=RUN_NAME,
    seed=SEED,
    exist_ok=True,
)

print("BEST:", model.trainer.best)
