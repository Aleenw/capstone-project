import os, sys, argparse, tempfile
import pymupdf as fitz  # PyMuPDF (الاسم الجديد للمكتبة)
import cv2
import numpy as np

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def check_input(path):
    if not os.path.isfile(path):
        raise SystemExit(f"خطأ: الملف غير موجود: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED:
        raise SystemExit(
            f"خطأ: الصيغة {ext or '(بدون امتداد)'} غير مدعومة في هذه المرحلة.\n"
            f"الصيغ المدعومة: {', '.join(sorted(SUPPORTED))}\n"
            "ملفات DWG وXML تحتاج تحويل لصورة أو PDF قبل المعالجة."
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
    """يوحّد خلفية الورق: يشيل التظليل والحواف الرمادية."""
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), 15)
    return cv2.divide(gray, bg, scale=255)


def line_angle(gray):
    """زاوية الميلان من الخطوط الطويلة فقط، عشان النقاط والبقع ما تأثر على القياس."""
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


def stretch_contrast(gray, low=0.5, high=99.5):
    """يوسّع التباين: الخطوط تصير أغمق والخلفية أبيض، من غير ما يمسح الرموز الصغيرة"""
    lo, hi = np.percentile(gray, low), np.percentile(gray, high)
    out = (gray.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def preprocess(in_path, out_path):
    img = cv2.imread(in_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # ملاحظة: ما نستخدم medianBlur لأنه يمسح الخطوط الرفيعة والنص الصغير
    gray = cv2.fastNlMeansDenoising(gray, None, h=6,                   # ضوضاء خفيفة فقط
                                    templateWindowSize=7, searchWindowSize=21)
    gray = normalize_background(gray)                                   # توحيد الخلفية
    gray = stretch_contrast(gray)                                       # الرموز والخطوط تصير واضحة
    ang = line_angle(gray)                                              # قياس الميلان
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    gray = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)
    cv2.imwrite(out_path, gray)
    return ang


def collect_inputs(arg):
    """يقبل ملف واحد أو مجلد كامل، ويتجاهل الملفات المؤقتة (مثل ~$) والمخفية."""
    if os.path.isdir(arg):
        files = sorted(
            os.path.join(arg, f) for f in os.listdir(arg)
            if not f.startswith(("~$", "."))
            and os.path.splitext(f)[1].lower() in SUPPORTED
        )
        if not files:
            raise SystemExit(f"خطأ: ما فيه ملفات مدعومة داخل: {arg}")
        return files
    check_input(arg)
    return [arg]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="المرحلة 01: المعالجة المسبقة للمخططات")
    parser.add_argument("input", help="ملف واحد أو مجلد")
    parser.add_argument("--out", default="output", help="مجلد النتائج")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    total = 0
    for src in collect_inputs(args.input):
        ext = os.path.splitext(src)[1].lower()
        # الصفحات الأصلية تنحفظ في مجلد مؤقت وتنحذف بعد المعالجة، والنتيجة النظيفة بس تنحفظ في output
        with tempfile.TemporaryDirectory() as tmp:
            try:
                pages = pdf_to_images(src, tmp) if ext == ".pdf" else [src]
            except Exception as e:  # ملف تالف أو ما يُفتح: نتخطاه ونكمل الباقي
                print(f"تخطيت (تعذّر فتح الملف): {os.path.basename(src)} -> {e}")
                continue
            for p in pages:
                name = os.path.splitext(os.path.basename(p))[0]
                if cv2.imread(p) is None:
                    print("تخطيت (تعذّر قراءة الصورة):", p)
                    continue
                if ext == ".pdf":
                    name = f"{os.path.splitext(os.path.basename(src))[0]}_{name}"
                ang = preprocess(p, os.path.join(args.out, f"{name}_clean.png"))
                print(f"تم: {name} (تصحيح {ang:.2f}°)")
                total += 1
    print(f"المجموع: {total} صورة في مجلد {args.out}/")
