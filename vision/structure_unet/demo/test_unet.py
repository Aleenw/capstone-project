"""Run the structure U-Net on one P&ID drawing and save pictures of what it detects.

Examples
  python test_unet.py --drawing 5
  python test_unet.py --drawing 5 --model v2
  python test_unet.py --drawing 5 --tile 59
  python test_unet.py --image my_drawing.png

--model picks the weights in vision/weights: v3 (default, fine-tuned on all 12 OPEN100 drawings) or v2
(synthetic only). v3 has seen every OPEN100 drawing, so its scores on them are not a test result: the fair
v2 vs v3 comparison is in experiments/exp3_v3/results.

--subset reads another PID2Graph subset (use --tile with it). Validation diagrams of Synthetic and Dataset PID
(experiments/exp2_v2/results/splits.json) were never used to train v3, so they are a fair test for it.

With --drawing the drawing comes from the PID2Graph zip (OPEN100 by default), and its ground truth is used
to score the result and draw what was found, missed and extra.
"""
import argparse, json, math, time, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE.parents[1] / "weights"
MODELS = {"v2": WEIGHTS / "structure_unet_v2_best.pt", "v3": WEIGHTS / "structure_unet_v3_all12.pt"}
SUBSETS = {"open100": ("PID2Graph OPEN100", 8), "synthetic": ("PID2Graph Synthetic", 6), "pid": ("Dataset PID", 5)}
SHEET_SIZE = (7000, 4500)   # OPEN100 tiles were cut from sheets resized to this size: the model works at this scale
WINDOW, OVERLAP = 512, 128
POINT_THR = [0.5, 0.6]      # connector, crossing (tuned on synthetic validation in v2)
SYMBOL_THR = 0.5
POINT_TOL, LINE_TOL = 5, 3
PC = ["connector", "crossing"]
SYMBOLS = {"valve", "instrumentation", "general", "tank", "arrow", "inlet/outlet", "pump"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class UNet3Heads(nn.Module):
    def __init__(self):
        super().__init__()
        base = smp.Unet("resnet34", encoder_weights=None, classes=1)
        self.encoder, self.decoder = base.encoder, base.decoder
        ch = base.segmentation_head[0].in_channels
        self.lines = nn.Conv2d(ch, 3, 3, padding=1)
        self.points = nn.Conv2d(ch, 2, 3, padding=1)
        self.symbols = nn.Conv2d(ch, 1, 3, padding=1)

    def forward(self, x):
        d = self.decoder(self.encoder(x))
        return self.lines(d), self.points(d), self.symbols(d)


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = UNet3Heads()
    m.load_state_dict(ck["model"])
    return m.eval()


@torch.no_grad()
def predict(model, gray, device):
    """Sliding 512 px windows with 128 px overlap; overlapping predictions are averaged."""
    H, W = gray.shape
    if H < WINDOW or W < WINDOW:
        gray = cv2.copyMakeBorder(gray, 0, max(0, WINDOW - H), 0, max(0, WINDOW - W), cv2.BORDER_CONSTANT, value=255)
    Hp, Wp = gray.shape
    ys = list(range(0, Hp - WINDOW, WINDOW - OVERLAP)) + [Hp - WINDOW]
    xs = list(range(0, Wp - WINDOW, WINDOW - OVERLAP)) + [Wp - WINDOW]
    x = torch.from_numpy(((np.repeat(gray[..., None], 3, 2).astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy()).to(device)
    acc = torch.zeros(6, Hp, Wp, device=device)
    cnt = torch.zeros(Hp, Wp, device=device)
    n, t0 = len(ys) * len(xs), time.time()
    for i, y0 in enumerate(ys):
        for x0 in xs:
            l, p, s = model(x[None, :, y0:y0 + WINDOW, x0:x0 + WINDOW])
            acc[:, y0:y0 + WINDOW, x0:x0 + WINDOW] += torch.cat([l.softmax(1), p.sigmoid(), s.sigmoid()], 1)[0]
            cnt[y0:y0 + WINDOW, x0:x0 + WINDOW] += 1
        print(f"\r  windows {(i + 1) * len(xs)}/{n}  ({time.time() - t0:.0f} s)", end="")
    print()
    P = (acc / cnt).cpu().numpy()[:, :H, :W]
    return P[:3], P[3:5], P[5]


def find_points(heats, r=3):
    """Peaks above the class threshold; one point per location (the stronger class wins)."""
    cand = []
    for c in range(2):
        h = heats[c]
        peaks = (h >= cv2.dilate(h, np.ones((2 * r + 1, 2 * r + 1)))) & (h >= POINT_THR[c])
        ys, xs = np.nonzero(peaks)
        cand += [(x, y, c, h[y, x]) for x, y in zip(xs, ys)]
    cand.sort(key=lambda t: -t[3])
    keep = []
    for t in cand:
        if all((t[0] - k[0]) ** 2 + (t[1] - k[1]) ** 2 > r * r for k in keep):
            keep.append(t)
    return keep


def read_graphml(data):
    ns = "{http://graphml.graphdrawing.org/xmlns}"
    root = ET.fromstring(data)
    keys = {k.get("id"): k.get("attr.name") for k in root.iter(ns + "key")}
    nodes, edges = {}, []
    for n in root.iter(ns + "node"):
        d = {keys[x.get("key")]: x.text for x in n.iter(ns + "data")}
        nodes[n.get("id")] = (d["label"], [float(d[k]) for k in ("xmin", "ymin", "xmax", "ymax")])
    for e in root.iter(ns + "edge"):
        edges.append((e.get("source"), e.get("target")))
    return nodes, edges


def center(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def exit_point(p, q, b):
    t = 1.0
    for i, (lo, hi) in enumerate(((b[0], b[2]), (b[1], b[3]))):
        dq = q[i] - p[i]
        if dq > 0: t = min(t, (hi - p[i]) / dq)
        if dq < 0: t = min(t, (lo - p[i]) / dq)
    return p + max(0.0, t) * (q - p)


def ground_truth(nodes, edges, sx, sy, shape, line_px=8):
    """Ground truth at model scale: line mask (lines stop at symbol boxes), points, symbol boxes."""
    S = lambda b: [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
    nodes = {k: (lab, S(b)) for k, (lab, b) in nodes.items()}
    mask = np.zeros(shape, np.uint8)
    for u, v in edges:
        if u not in nodes or v not in nodes:
            continue
        (lu, bu), (lv, bv) = nodes[u], nodes[v]
        p, q = center(bu), center(bv)
        if lu in SYMBOLS: p = exit_point(p, q, bu)
        if lv in SYMBOLS: q = exit_point(q, p, bv)
        cv2.line(mask, tuple(int(round(t)) for t in p), tuple(int(round(t)) for t in q), 1, line_px)
    pts = [(center(b), PC.index(lab)) for lab, b in nodes.values() if lab in PC]
    boxes = [(lab, b) for lab, b in nodes.values() if lab in SYMBOLS]
    return mask, pts, boxes


def near(mask, tol):
    if not mask.any():
        return np.zeros_like(mask, bool)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3) <= tol


def f1(tp_p, n_p, tp_r, n_g):
    p = tp_p / n_p if n_p else 0.0
    r = tp_r / n_g if n_g else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def score(pred_lines, sym_mask, pts, gt_mask, gt_pts, gt_boxes):
    res, used, marks = {}, set(), []
    pl, gl = pred_lines > 0, gt_mask > 0
    res["lines"] = f1((pl & near(gl, LINE_TOL)).sum(), pl.sum(), (gl & near(pl, LINE_TOL)).sum(), gl.sum())
    tp = np.zeros(2); npred = np.zeros(2); ngt = np.bincount([c for _, c in gt_pts], minlength=2).astype(float)
    wrong = 0
    for x, y, c, _ in pts:
        npred[c] += 1
        best = None
        for j, (g, gc) in enumerate(gt_pts):
            d = math.hypot(g[0] - x, g[1] - y)
            if j not in used and d <= POINT_TOL and (best is None or d < best[0]):
                best = (d, j)
        if best:
            used.add(best[1])
            ok = gt_pts[best[1]][1] == c
            tp[c] += ok; wrong += not ok
            marks.append((x, y, c, "found" if ok else "wrong type"))
        else:
            marks.append((x, y, c, "extra"))
    missed = [(g, gc) for j, (g, gc) in enumerate(gt_pts) if j not in used]
    for c, name in enumerate(PC):
        res[name] = f1(tp[c], npred[c], tp[c], ngt[c])
    res["points found"], res["points in ground truth"], res["wrong type"] = int(tp.sum()), len(gt_pts), wrong
    hits = []
    for lab, b in gt_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        reg = sym_mask[max(0, y1):y2 + 1, max(0, x1):x2 + 1]
        hits.append((lab, reg.size > 0 and reg.mean() >= 0.5))
    res["symbols"] = hits
    box_mask = np.zeros(sym_mask.shape, bool)
    for _, b in gt_boxes:
        box_mask[max(0, int(b[1]) - 3):int(b[3]) + 4, max(0, int(b[0]) - 3):int(b[2]) + 4] = True
    res["symbol precision"] = float((sym_mask & box_mask).sum() / max(1, sym_mask.sum()))
    return res, marks, missed


def frame_lines(bw, axis, frac=0.6):
    """Positions of rows (axis 0) or columns (axis 1) holding a straight dark line longer than frac of the image."""
    H, W = bw.shape
    L = int((W if axis == 0 else H) * frac)
    k = np.ones((1, L), np.uint8) if axis == 0 else np.ones((L, 1), np.uint8)
    hit = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
    idx = np.nonzero(hit.any(1) if axis == 0 else hit.any(0))[0]
    groups = []
    for i in idx:
        if groups and i - groups[-1][-1] <= 3:
            groups[-1].append(i)
        else:
            groups.append([i])
    return [int(np.mean(g)) for g in groups]


def drawing_area(gray):
    """Inner drawing frame (left, top, right, bottom). Outside it are the grid marks, the outer border and the title block."""
    H, W = gray.shape
    bw = (gray < 128).astype(np.uint8)
    rows = [r for r in frame_lines(bw, 0) if 5 < r < H - 5]
    cols = [c for c in frame_lines(bw, 1) if 5 < c < W - 5]
    top = min([r for r in rows if r < 0.1 * H], default=0)
    bottom = max([r for r in rows if r > 0.9 * H], default=H)
    left = min([c for c in cols if c < 0.1 * W], default=0)
    right = max([c for c in cols if 0.7 * W < c < 0.97 * W], default=W)
    m = 6   # step inside the frame line itself
    return left + m, top + m, right - m, bottom - m


def text_boxes(ocr_items, sx, sy, pad=4):
    """OCR boxes of real words that are not instrument tags (labels, line numbers, notes, data tables), at model scale.
    Texts shorter than 4 characters are skipped: OCR reads symbol shapes such as a valve's bow-tie as 'X'."""
    return [[b[0] * sx - pad, b[1] * sy - pad, b[2] * sx + pad, b[3] * sy + pad]
            for b, cat, t in ((it["box"], it.get("category"), it.get("text", "")) for it in ocr_items)
            if cat != "instrument_tag" and len(t.replace(" ", "")) >= 4]


def drop_text_symbols(sym_mask, boxes, min_area=400):
    """Cut OCR text boxes (labels, notes, data tables) out of the symbol mask, then drop the small leftovers.
    A symbol next to its label (a valve beside 'V-1-100X') keeps its own pixels."""
    text = np.zeros(sym_mask.shape, bool)
    for x1, y1, x2, y2 in boxes:
        text[max(0, int(y1)):int(y2) + 1, max(0, int(x1)):int(x2) + 1] = True
    cut = sym_mask & ~text
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cut.astype(np.uint8), connectivity=8)
    small = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] < min_area]
    removed = int((sym_mask & text).sum()) + int(np.isin(lab, small).sum())
    return cut & ~np.isin(lab, small), f"{removed} px"


def overlay(gray, lines, sym_mask):
    o = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB) // 2 + 127
    o[sym_mask] = (o[sym_mask] * 0.55 + np.array([255, 170, 60]) * 0.45).astype(np.uint8)
    o[lines == 1] = (0, 160, 0)
    o[lines == 2] = (200, 0, 200)
    return o


def save(img, path, title, circles=(), crosses=()):
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(w / 100, h / 100 + 0.6), dpi=100)
    ax = fig.add_axes([0, 0, 1, h / (h + 60)])
    ax.imshow(img); ax.axis("off")
    r = max(6, w / 400)
    for x, y, color in circles:
        ax.add_patch(plt.Circle((x, y), r, fill=False, ec=color, lw=max(1.5, w / 2500)))
    for x, y in crosses:
        ax.plot(x, y, "x", color="black", ms=r * 1.4, mew=max(1.5, w / 2500))
    fig.suptitle(title, fontsize=max(12, w / 120), y=0.995)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drawing", help="drawing number, read from the PID2Graph zip")
    ap.add_argument("--subset", choices=sorted(SUBSETS), default="open100")
    ap.add_argument("--tile", help="with --drawing: test one 1500 px tile instead of the whole drawing")
    ap.add_argument("--image", help="any P&ID image (no ground truth, no scores)")
    ap.add_argument("--zip", default=str(Path.home() / "Downloads" / "PID2Graph.zip"))
    ap.add_argument("--model", choices=sorted(MODELS), default="v3")
    ap.add_argument("--weights", help="other weights file (overrides --model)")
    ap.add_argument("--out", default=str(HERE / "test_output"))
    ap.add_argument("--keep-frame", action="store_true", help="do not blank the sheet frame and title block")
    ap.add_argument("--ocr", default=str(HERE.parents[2] / "ocr" / "ocr_results.zip"),
                    help="OCR results zip (sheets/<drawing>.json) used to drop symbol regions that are only text")
    ap.add_argument("--no-text-filter", action="store_true")
    a = ap.parse_args()
    if not (a.drawing or a.image):
        ap.error("give --drawing N or --image path")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = a.weights or MODELS[a.model]
    model = load_model(weights).to(device)
    print("model:", weights, "| device:", device)
    if a.drawing and a.subset == "open100" and not a.weights and a.model == "v3":
        print("note: v3 was fine-tuned on this drawing, so these scores are not a test result")

    gt = None
    if a.image:
        gray0 = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
        name = Path(a.image).stem
    else:
        z = zipfile.ZipFile(a.zip)
        if a.subset != "open100" and not a.tile:
            ap.error("--subset synthetic/pid needs --tile (full sheets are not at the model's scale)")
        folder, line_px = SUBSETS[a.subset]
        base = (f"PID2Graph/Patched/{folder}/{a.drawing}/{a.tile}" if a.tile
                else f"PID2Graph/Complete/{folder}/{a.drawing}")
        gray0 = cv2.imdecode(np.frombuffer(z.read(base + ".png"), np.uint8), cv2.IMREAD_GRAYSCALE)
        gt = read_graphml(z.read(base + ".graphml"))
        name = ("" if a.subset == "open100" else a.subset + "_") + f"drawing{a.drawing}" + (f"_tile{a.tile}" if a.tile else "")

    H0, W0 = gray0.shape
    if a.tile:
        gray, sx, sy = gray0, 1.0, 1.0            # tiles are already at the model's scale
    else:
        TW, TH = SHEET_SIZE if W0 >= H0 else SHEET_SIZE[::-1]
        sx, sy = TW / W0, TH / H0
        gray = cv2.resize(gray0, (TW, TH), interpolation=cv2.INTER_CUBIC)
    print(f"image {W0}x{H0} -> model scale {gray.shape[1]}x{gray.shape[0]}")

    cleanup = {}
    if not a.tile and not a.keep_frame:
        l, t, r, b = drawing_area(gray0)
        L, T, R, B = int(l * sx), int(t * sy), int(r * sx), int(b * sy)
        keep = np.zeros(gray.shape, bool); keep[T:B, L:R] = True
        gray = np.where(keep, gray, 255).astype(np.uint8)
        cleanup["frame and title block blanked"] = f"kept x {l}-{r}, y {t}-{b} of {W0}x{H0}"

    lines_p, heats, sym_p = predict(model, gray, device)
    lines = lines_p.argmax(0)
    sym_mask = sym_p > SYMBOL_THR
    pts = find_points(heats)

    ocr_items = None
    if a.drawing and a.subset == "open100" and not a.tile and not a.no_text_filter and Path(a.ocr).exists():
        with zipfile.ZipFile(a.ocr) as zo:
            if f"sheets/{a.drawing}.json" in zo.namelist():
                ocr_items = json.loads(zo.read(f"sheets/{a.drawing}.json"))
    if ocr_items is not None:
        sym_mask, n_drop = drop_text_symbols(sym_mask, text_boxes(ocr_items, sx, sy))
        cleanup["symbol regions dropped as text (OCR)"] = n_drop

    out = Path(a.out) / (name if a.weights else f"{name}_{a.model}")
    out.mkdir(parents=True, exist_ok=True)
    base_img = overlay(gray, lines, sym_mask)
    plain = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    save(plain, out / "1_input.png", "1) input drawing")
    lines_only = np.full_like(plain, 255); lines_only[lines == 1] = (0, 160, 0); lines_only[lines == 2] = (200, 0, 200)
    save(lines_only, out / "2_lines.png", "2) lines: green = solid (pipe), purple = non-solid (signal)")
    save(plain // 2 + 127, out / "3_points.png", "3) points: blue = connector (line -> symbol), red = crossing (line junction)",
         circles=[(x, y, "blue" if c == 0 else "red") for x, y, c, _ in pts])
    sym_only = plain // 2 + 127; sym_only[sym_mask] = (255, 170, 60)
    save(sym_only, out / "4_symbols.png", "4) symbols: orange = where the model sees a symbol")
    save(base_img, out / "5_all.png", "5) everything together",
         circles=[(x, y, "blue" if c == 0 else "red") for x, y, c, _ in pts])

    summary = {"drawing": name, "lines_pixels": int((lines > 0).sum()), "connectors": sum(1 for p in pts if p[2] == 0),
               "crossings": sum(1 for p in pts if p[2] == 1), **cleanup}
    if gt is not None:
        gt_mask, gt_pts, gt_boxes = ground_truth(*gt, sx, sy, gray.shape, line_px=SUBSETS[a.subset][1])
        res, marks, missed = score(lines, sym_mask, pts, gt_mask, gt_pts, gt_boxes)
        colors = {"found": None, "wrong type": "gold", "extra": "magenta"}
        circ = [(x, y, colors[k] or ("blue" if c == 0 else "red")) for x, y, c, k in marks]
        gt_img = plain // 2 + 127; gt_img[gt_mask > 0] = (0, 160, 0)
        for lab, b in gt_boxes:
            cv2.rectangle(gt_img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 140, 0), 3)
        save(gt_img, out / "6_ground_truth.png", "6) ground truth: green = lines, orange box = symbol, blue/red = points",
             circles=[(g[0], g[1], "blue" if c == 0 else "red") for g, c in gt_pts])
        save(base_img, out / "7_compare.png",
             f"7) prediction vs ground truth: found {res['points found']}/{res['points in ground truth']} points | "
             f"black X = missed, magenta = extra, yellow = wrong type", circles=circ, crosses=[g for g, _ in missed])
        by_label = {}
        for lab, hit in res["symbols"]:
            by_label.setdefault(lab, []).append(hit)
        summary.update({
            "line F1 (3 px)": round(res["lines"][2], 3), "line precision": round(res["lines"][0], 3), "line recall": round(res["lines"][1], 3),
            "connector F1": round(res["connector"][2], 3), "crossing F1": round(res["crossing"][2], 3),
            "points found": res["points found"], "points in ground truth": res["points in ground truth"],
            "points of the wrong type": res["wrong type"], "points missed": len(missed),
            "extra points": sum(1 for m in marks if m[3] == "extra"),
            "symbol recall": round(float(np.mean([h for _, h in res["symbols"]])), 3) if res["symbols"] else None,
            "symbol pixel precision": round(res["symbol precision"], 3),
            "symbol recall per type": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_label.items())},
        })
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    points = [{"xy": [round(float(x) / sx, 1), round(float(y) / sy, 1)], "class": PC[int(c)], "score": round(float(s), 3)}
              for x, y, c, s in sorted(pts, key=lambda t: (t[1], t[0]))]
    json.dump({"coords": "original image pixels", "points": points}, open(out / "points.json", "w"), indent=1)
    print("\n".join(f"  {k}: {v}" for k, v in summary.items()))
    print("pictures saved in", out)


if __name__ == "__main__":
    main()
