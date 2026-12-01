import os, sys
import fitz  # PyMuPDF
import cv2
import numpy as np


def pdf_to_images(pdf_path, out_dir, dpi=300):
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for i, page in enumerate(fitz.open(pdf_path)):
        p = os.path.join(out_dir, f"page_{i+1}.png")
        page.get_pixmap(dpi=dpi).save(p)
        paths.append(p)
    return paths


def deskew(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thr > 0))
    angle = cv2.minAreaRect(coords)[-1]
    angle = -(90 + angle) if angle < -45 else -angle
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def preprocess(in_path, out_path):
    img = cv2.imread(in_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)  # تحسين التباين
    gray = cv2.medianBlur(gray, 3)                                          # إزالة الضوضاء
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    img = deskew(img)                                                       # تصحيح الميلان
    cv2.imwrite(out_path, img)


if __name__ == "__main__":
    src = sys.argv[1]
    out = "output"
    os.makedirs(out, exist_ok=True)
    pages = pdf_to_images(src, out) if src.lower().endswith(".pdf") else [src]
    for p in pages:
        name = os.path.splitext(os.path.basename(p))[0]
        preprocess(p, os.path.join(out, f"{name}_clean.png"))
        print("تم:", name)
