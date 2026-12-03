"""Stage 01: preprocessing for P&ID drawings.

Converts PDF pages to images and applies cleaning: denoising, background
normalization, contrast stretch and deskew. Output goes to the output folder.
"""
import os, sys, argparse, tempfile
import pymupdf as fitz
import cv2
import numpy as np

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def check_input(path):
    if not os.path.isfile(path):
        raise SystemExit(f"Error: file not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED:
        raise SystemExit(
            f"Error: format {ext or '(no extension)'} is not supported at this stage.\n"
            f"Supported formats: {', '.join(sorted(SUPPORTED))}\n"
            "DWG and XML files must be converted to an image or PDF first."
        )
    return ext


def pdf_to_images(pdf_path, out_dir, dpi=300):
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for i, page in enumerate(fitz.open(pdf_path)):
        p = os.path.join(out_dir, f"page_{i+1}.png")
        page.get_pixmap(dpi=dpi).save(p)
        paths.append(p)
    return paths


def normalize_background(gray, k=121):
    """Evens out the paper background: removes shading and gray edges."""
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), 15)
    return cv2.divide(gray, bg, scale=255)


def stretch_contrast(gray, low=0.5, high=99.5):
    """Stretches contrast: lines get darker and the background whiter, without erasing small symbols."""
    lo, hi = np.percentile(gray, low), np.percentile(gray, high)
    out = (gray.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def line_angle(gray):
    """Skew angle measured from long lines only, so dots and specks do not affect it."""
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 15)
    edges = cv2.Canny(bw, 50, 150)
    h, w = gray.shape
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=200,
                            minLineLength=int(0.25 * w), maxLineGap=10)
    if lines is None:
        return 0.0
    angs = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(a) < 15:
            angs.append(a)
        elif abs(abs(a) - 90) < 15:
            angs.append(a - 90 if a > 0 else a + 90)
    return float(np.median(angs)) if angs else 0.0


def preprocess(in_path, out_path):
    img = cv2.imread(in_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Note: no medianBlur here, because it erodes thin lines and small text.
    gray = cv2.fastNlMeansDenoising(gray, None, h=6,                   # light noise removal only
                                    templateWindowSize=7, searchWindowSize=21)
    gray = normalize_background(gray)                                   # even out the background
    gray = stretch_contrast(gray)                                       # keep symbols and lines sharp
    ang = line_angle(gray)                                              # measure skew
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    gray = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)
    cv2.imwrite(out_path, gray)
    return ang


def collect_inputs(arg):
    """Accepts a single file or a whole folder, and skips temp files (~$) and hidden files."""
    if os.path.isdir(arg):
        files = sorted(
            os.path.join(arg, f) for f in os.listdir(arg)
            if not f.startswith(("~$", "."))
            and os.path.splitext(f)[1].lower() in SUPPORTED
        )
        if not files:
            raise SystemExit(f"Error: no supported files found in: {arg}")
        return files
    check_input(arg)
    return [arg]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 01: preprocessing of P&ID drawings")
    parser.add_argument("input", help="a single file or a folder")
    parser.add_argument("--out", default="output", help="output folder")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    total = 0
    for src in collect_inputs(args.input):
        ext = os.path.splitext(src)[1].lower()
        # Original pages are saved to a temp folder and deleted after processing; only clean results go to output
        with tempfile.TemporaryDirectory() as tmp:
            try:
                pages = pdf_to_images(src, tmp) if ext == ".pdf" else [src]
            except Exception as e:  # corrupt or unreadable file: skip it and continue
                print(f"Skipped (cannot open file): {os.path.basename(src)} -> {e}")
                continue
            for p in pages:
                name = os.path.splitext(os.path.basename(p))[0]
                if cv2.imread(p) is None:
                    print("Skipped (cannot read image):", p)
                    continue
                if ext == ".pdf":
                    name = f"{os.path.splitext(os.path.basename(src))[0]}_{name}"
                ang = preprocess(p, os.path.join(args.out, f"{name}_clean.png"))
                print(f"Done: {name} (skew corrected {ang:.2f} deg)")
                total += 1
    print(f"Total: {total} image(s) in folder {args.out}/")
