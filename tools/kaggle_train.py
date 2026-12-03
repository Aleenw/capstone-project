"""YOLO training on Kaggle for the P&ID Symbols R2 dataset, after applying the class mapping.
The code is split into four Kaggle Notebook cells; each cell is marked with a "CELL" comment.
Before running:
  - Dataset fatimsss1111/symbols is added as Input
  - GPU and Internet are turned on in the Notebook settings
"""

# ===== CELL 1: install and locate the dataset =====
import os, csv, subprocess, sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics"], check=True)
print("ultralytics installed")

def find_dir_with(filename, base="/kaggle/input"):
    for root, _, files in os.walk(base):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not find {filename} under {base}")

DATA_ROOT = find_dir_with("data.yaml")
MAP_CSV = os.path.join(find_dir_with("class_mapping.csv"), "class_mapping.csv")
OUT = "/kaggle/working/ds"
print("Dataset folder:", DATA_ROOT)
print("Mapping file:", MAP_CSV)

# ===== CELL 2: apply the class mapping and prepare the dataset =====
rows = list(csv.DictReader(open(MAP_CSV, encoding="utf-8-sig")))
keep_rows = [r for r in rows if r["action"] in ("keep", "rename_or_merge") and r["new_name"]]
kept_names = []
for r in keep_rows:
    if r["new_name"] not in kept_names:
        kept_names.append(r["new_name"])
new_index = {n: i for i, n in enumerate(kept_names)}
remap = {int(r["old_id"]): new_index[r["new_name"]] for r in keep_rows}
print("Final number of classes:", len(kept_names))

for split in ["train", "valid", "test"]:
    src_img = os.path.join(DATA_ROOT, split, "images")
    src_lab = os.path.join(DATA_ROOT, split, "labels")
    dst = os.path.join(OUT, split)
    os.makedirs(os.path.join(dst, "labels"), exist_ok=True)
    if not os.path.exists(os.path.join(dst, "images")):
        os.symlink(src_img, os.path.join(dst, "images"))
    n_boxes = 0
    for f in os.listdir(src_lab):
        if not f.endswith(".txt"):
            continue
        out_lines = []
        with open(os.path.join(src_lab, f), encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                p = line.split()
                if len(p) < 5 or int(p[0]) not in remap:
                    continue
                out_lines.append(" ".join([str(remap[int(p[0])])] + p[1:5]))
        n_boxes += len(out_lines)
        with open(os.path.join(dst, "labels", f), "w") as fo:
            fo.write("\n".join(out_lines) + ("\n" if out_lines else ""))
    print(split, "boxes after filtering:", n_boxes)

# ===== CELL 3: write the YAML file =====
with open(os.path.join(OUT, "data.yaml"), "w", encoding="utf-8") as fy:
    fy.write(f"path: {OUT}\ntrain: train/images\nval: valid/images\ntest: test/images\n")
    fy.write(f"nc: {len(kept_names)}\nnames: {kept_names!r}\n")
print("data.yaml written")

# ===== CELL 4: training =====
from ultralytics import YOLO

EPOCHS = 50  # full training run; use 2 for a quick test
model = YOLO("yolo26n.pt")
model.train(
    data=os.path.join(OUT, "data.yaml"),
    epochs=EPOCHS,
    imgsz=640,
    batch=16,
    project="/kaggle/working/runs",
    name="pid_r2_yolo26n",
)
print("Finished. Best weights at /kaggle/working/runs/pid_r2_yolo26n/weights/best.pt")
