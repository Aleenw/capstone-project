"""U-Net finds where the symbols are, VGG16 says what each one is.

Examples
  python unet_vgg16.py --drawing 4 --unet v2
  python unet_vgg16.py --image my_drawing.png

1. The structure U-Net predicts a symbol mask on the whole drawing (same settings as test_unet.py).
2. Each connected region of the mask becomes a box.
3. Each box is cropped from the original image and classified by Muhannad's VGG16 (VGG16/best_vgg16.keras).
   Boxes that VGG16 calls background, connector or crossing are dropped as "not a symbol".

With --drawing the ground truth is used to score two things:
  - VGG16 alone on the ground-truth boxes (how it was tested in its own notebook);
  - the full chain: boxes from U-Net, types from VGG16.

Fair test: VGG16 was trained on OPEN100 drawings 1, 2, 5, 6, 7, 9, 10, 11 and validated on 0, 3, 8.
Only drawing 4 is in its test set. U-Net v2 never saw OPEN100, while U-Net v3 saw all 12.
So drawing 4 with --unet v2 is the only fair OPEN100 test of the two models together.
"""
import argparse, json, os, re, time, zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

import test_unet as tu

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
VGG_CLASSES = ["arrow", "background", "connector", "crossing", "general", "inlet/outlet",
               "instrumentation", "pump", "tank", "valve"]
NOT_SYMBOL = {"background", "connector", "crossing"}
VGG_TRAIN_OPEN100 = {"1", "2", "5", "6", "7", "9", "10", "11"}
VGG_VAL_OPEN100 = {"0", "3", "8"}
MIN_AREA = 200      # smallest symbol region kept, in model-scale pixels
MATCH_IOU = 0.3     # a U-Net box matches a ground-truth box above this IoU
COLORS = {"correct": (0, 160, 0), "wrong type": (0, 0, 230), "extra": (0, 140, 255), "missed": (200, 60, 0)}


def vgg_crop(rgb, box, size=224):
    """Same preprocessing as the VGG16 notebook: 10% margin (at least 4 px), white padding to a square, 224 px."""
    H, W = rgb.shape[:2]
    x1, y1, x2, y2 = box
    m = max(4, 0.1 * max(x2 - x1, y2 - y1))
    x1, y1 = int(max(0, x1 - m)), int(max(0, y1 - m))
    x2, y2 = int(min(W, x2 + m)), int(min(H, y2 + m))
    img = Image.fromarray(rgb[y1:y2, x1:x2])
    return np.asarray(ImageOps.pad(img, (size, size), method=Image.BILINEAR, color=(255, 255, 255)), np.float32)


def classify(vgg, rgb, boxes):
    from tensorflow.keras.applications.vgg16 import preprocess_input
    if not boxes:
        return [], []
    x = preprocess_input(np.stack([vgg_crop(rgb, b) for b in boxes]))
    p = vgg.predict(x, batch_size=32, verbose=0)
    return [VGG_CLASSES[i] for i in p.argmax(1)], p.max(1).tolist()


def unet_boxes(sym_mask, sx, sy):
    """Connected symbol regions at model scale -> boxes in original image pixels."""
    mask = cv2.morphologyEx(sym_mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes = []
    for x, y, w, h, area in stats[1:]:
        if area >= MIN_AREA:
            boxes.append([x / sx, y / sy, (x + w) / sx, (y + h) / sy])
    return boxes


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gt, pred):
    """Greedy one-to-one matching by IoU. Returns {gt index: pred index}."""
    pairs = sorted(((iou(g, p), i, j) for i, (_, g) in enumerate(gt) for j, p in enumerate(pred)), reverse=True)
    used_g, used_p, out = set(), set(), {}
    for v, i, j in pairs:
        if v < MATCH_IOU:
            break
        if i not in used_g and j not in used_p:
            out[i] = j; used_g.add(i); used_p.add(j)
    return out


def per_class(rows):
    """rows: (gt label, ok) -> {label: 'ok/total'}."""
    tot, ok = {}, {}
    for lab, good in rows:
        tot[lab] = tot.get(lab, 0) + 1
        ok[lab] = ok.get(lab, 0) + int(good)
    return {k: f"{ok[k]}/{tot[k]}" for k in sorted(tot)}


def draw(rgb, items, path):
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    t = max(2, img.shape[1] // 1500)
    for box, kind, text in items:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[kind], t)
        cv2.putText(img, text, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, COLORS[kind], t)
    y = 30 * t
    for k, c in COLORS.items():
        cv2.putText(img, k, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * t, c, 2 * t); y += 30 * t
    cv2.imwrite(str(path), img)


def safe_out_dir(base, name):
    """Output folder base/name, with name reduced to safe characters and kept inside base."""
    root = Path(base).resolve()
    out = (root / re.sub(r"[^A-Za-z0-9_.-]", "_", name).lstrip(".")).resolve()
    if root not in out.parents:
        raise ValueError(f"output folder escapes {root}: {out}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drawing", help="OPEN100 drawing number (0-11), read from the PID2Graph zip")
    ap.add_argument("--image", help="any P&ID image (no ground truth, no scores)")
    ap.add_argument("--unet", choices=sorted(tu.MODELS), default="v2")
    ap.add_argument("--vgg", default=str(REPO / "VGG16" / "best_vgg16.keras"))
    ap.add_argument("--zip", default=str(Path.home() / "Downloads" / "PID2Graph.zip"))
    ap.add_argument("--out", default=str(HERE / "test_output"))
    ap.add_argument("--min-conf", type=float, default=0.0, help="drop boxes whose VGG16 confidence is below this")
    a = ap.parse_args()
    if not (a.drawing or a.image):
        ap.error("give --drawing N or --image path")
    if not Path(a.vgg).exists():
        ap.error(f"VGG16 model not found: {a.vgg} (merge the vgg16-model branch or pass --vgg)")

    if a.drawing:
        d = str(a.drawing)
        if not d.isdigit():
            ap.error("--drawing must be a number")
        if d in VGG_TRAIN_OPEN100 or d in VGG_VAL_OPEN100:
            print(f"note: VGG16 {'trained' if d in VGG_TRAIN_OPEN100 else 'was validated'} on drawing {d}, "
                  "so these scores are not a test result (only drawing 4 is in its test set)")
        if a.unet == "v3":
            print("note: U-Net v3 was fine-tuned on every OPEN100 drawing, so use --unet v2 for a fair test")
        z = zipfile.ZipFile(a.zip)
        base = f"PID2Graph/Complete/PID2Graph OPEN100/{d}"
        rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(z.read(base + ".png"), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        nodes, _ = tu.read_graphml(z.read(base + ".graphml"))
        gt = [(lab, b) for lab, b in nodes.values() if lab in tu.SYMBOLS]
        name = f"unet_vgg16_drawing{d}_{a.unet}"
    else:
        rgb = cv2.cvtColor(cv2.imread(a.image, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        gt = None
        name = f"unet_vgg16_{Path(a.image).stem}_{a.unet}"
    out = safe_out_dir(a.out, name)

    gray0 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H0, W0 = gray0.shape
    TW, TH = tu.SHEET_SIZE if W0 >= H0 else tu.SHEET_SIZE[::-1]
    sx, sy = TW / W0, TH / H0
    gray = cv2.resize(gray0, (TW, TH), interpolation=cv2.INTER_CUBIC)
    l, t, r, b = tu.drawing_area(gray0)
    keep = np.zeros(gray.shape, bool); keep[int(t * sy):int(b * sy), int(l * sx):int(r * sx)] = True
    gray = np.where(keep, gray, 255).astype(np.uint8)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unet = tu.load_model(tu.MODELS[a.unet]).to(device)
    print(f"U-Net {a.unet} on {W0}x{H0} (model scale {TW}x{TH}) | device {device}")
    _, _, sym_p = tu.predict(unet, gray, device)
    boxes = unet_boxes(sym_p > tu.SYMBOL_THR, sx, sy)

    import tensorflow as tf
    t0 = time.time()
    vgg = tf.keras.models.load_model(a.vgg, compile=False)
    labels, probs = classify(vgg, rgb, boxes)
    regions = [{"box": bx, "type": lab, "conf": p} for bx, lab, p in zip(boxes, labels, probs)]
    kept = [(bx, lab, p) for bx, lab, p in zip(boxes, labels, probs) if lab not in NOT_SYMBOL and p >= a.min_conf]
    print(f"U-Net regions: {len(boxes)} | VGG16 kept {len(kept)} as symbols ({time.time() - t0:.0f} s)")

    summary = {"drawing": a.drawing or a.image, "unet": a.unet, "min conf": a.min_conf, "unet regions": len(boxes),
               "symbols after VGG16": len(kept),
               "dropped by VGG16 as not a symbol": len(boxes) - len(kept)}
    items = []
    if gt:
        gt_labels, gt_conf = classify(vgg, rgb, [g for _, g in gt])
        alone = [(lab, p == lab) for (lab, _), p in zip(gt, gt_labels)]
        gt_rows = [{"box": g, "true": lab, "vgg": p, "conf": c} for (lab, g), p, c in zip(gt, gt_labels, gt_conf)]
        summary["VGG16 alone on ground-truth boxes: accuracy"] = round(float(np.mean([ok for _, ok in alone])), 3)
        summary["VGG16 alone per type"] = per_class(alone)

        m = match(gt, [bx for bx, _, _ in kept])
        found = [(lab, i in m) for i, (lab, _) in enumerate(gt)]
        right = [(lab, i in m and kept[m[i]][1] == lab) for i, (lab, _) in enumerate(gt)]
        typed = [ok for (_, ok), (_, f) in zip(right, found) if f]
        extra = len(kept) - len(m)
        summary.update({
            "ground-truth symbols": len(gt),
            "chain: found by U-Net (recall)": round(float(np.mean([f for _, f in found])), 3),
            "chain: right type among found": round(float(np.mean(typed)), 3) if typed else 0.0,
            "chain: found and right type": round(float(np.mean([ok for _, ok in right])), 3),
            "chain: extra boxes": extra,
            "chain: found per type": per_class(found),
            "chain: found and right type per type": per_class(right),
        })
        for i, (lab, g) in enumerate(gt):
            if i in m:
                bx, pl, p = kept[m[i]]
                items.append((bx, "correct" if pl == lab else "wrong type",
                              f"{pl} {p:.2f}" if pl == lab else f"{pl} {p:.2f} (is {lab})"))
            else:
                items.append((g, "missed", lab))
        for j, (bx, pl, p) in enumerate(kept):
            if j not in m.values():
                items.append((bx, "extra", f"{pl} {p:.2f}"))
    else:
        items = [(bx, "correct", f"{lab} {p:.2f}") for bx, lab, p in kept]

    for k, v in summary.items():
        print(f"  {k}: {v}")
    draw(rgb, items, out / "boxes.png")
    rnd = lambda r: {k: ([round(v, 1) for v in x] if k == "box" else round(x, 4) if isinstance(x, float) else x) for k, x in r.items()}
    files = {
        "summary.json": summary,
        "symbols.json": {"coords": "original image pixels",
                         "symbols": [{"box": [round(v, 1) for v in bx], "type": lab, "score": round(p, 3)}
                                     for bx, lab, p in kept]},
        "confidence.json": {"unet regions": [rnd(r) for r in regions],
                            "ground truth": [rnd(r) for r in gt_rows] if gt else None},
    }
    for fname, data in files.items():
        with open(out / fname, "w") as f:
            json.dump(data, f, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
