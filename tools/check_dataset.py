"""Checks a YOLO dataset: image and label counts per split, and box count per class.
Usage: python tools\\check_dataset.py data\\raw\\pid-symbols-r2
"""
import os, re, sys, collections

root = sys.argv[1]
yaml_path = os.path.join(root, "data.yaml")
names = {}
if os.path.exists(yaml_path):
    txt = open(yaml_path, encoding="utf-8").read()
    m = re.search(r"^names:\s*\[(.*?)\]", txt, re.M | re.S)   # format: names: ['a', 'b']
    if m:
        items = [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
        names = dict(enumerate(items))
    else:                                                       # format: 0: a
        for m in re.finditer(r"^\s*(\d+):\s*(.+?)\s*$", txt, re.M):
            names[int(m.group(1))] = m.group(2).strip("'\"")
print("Number of classes in data.yaml:", len(names))

counts = collections.Counter()
for split in ["train", "valid", "test"]:
    img_dir = os.path.join(root, split, "images")
    lab_dir = os.path.join(root, split, "labels")
    n_img = len(os.listdir(img_dir)) if os.path.isdir(img_dir) else 0
    n_lab = 0
    if os.path.isdir(lab_dir):
        for f in os.listdir(lab_dir):
            if not f.endswith(".txt"):
                continue
            n_lab += 1
            with open(os.path.join(lab_dir, f), encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    p = line.split()
                    if p:
                        counts[int(p[0])] += 1
    print(f"{split}: images={n_img} label files={n_lab}")

print("Total boxes:", sum(counts.values()), "| classes with boxes:", len(counts))
print("\nTop 10 classes:")
for i, c in counts.most_common(10):
    print(f"  {i:>3} {names.get(i, '?')}: {c}")
print("\nBottom 10 classes:")
for i, c in sorted(counts.items(), key=lambda x: x[1])[:10]:
    print(f"  {i:>3} {names.get(i, '?')}: {c}")
print("\nClasses with fewer than 100 boxes:", sum(1 for c in counts.values() if c < 100))
