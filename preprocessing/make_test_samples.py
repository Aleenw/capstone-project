"""Generates synthetic P&ID test drawings of different types for testing Stage 01."""
import os
import cv2
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "samples")
W, H = 2000, 1400


def base_diagram(seed, line_color=0, thick=3, font=1.0):
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 255, np.uint8)
    c = line_color
    # horizontal and vertical pipelines
    for y in range(200, H, 260):
        cv2.line(img, (100, y), (W - 100, y), (c, c, c), thick)
    for x in range(300, W, 420):
        cv2.line(img, (x, 120), (x, H - 120), (c, c, c), thick)
    # equipment: pumps (circles), tanks (rectangles), valves (bow-tie shapes)
    for i in range(12):
        x = int(rng.integers(200, W - 200)) // 20 * 20
        y = int(rng.integers(200, H - 200)) // 20 * 20
        kind = i % 3
        if kind == 0:
            cv2.circle(img, (x, y), 34, (c, c, c), thick)
            cv2.putText(img, "P", (x - 12, y + 12), cv2.FONT_HERSHEY_SIMPLEX, font, (c, c, c), 2)
        elif kind == 1:
            cv2.rectangle(img, (x - 50, y - 40), (x + 50, y + 40), (c, c, c), thick)
        else:
            pts1 = np.array([[x - 30, y - 25], [x, y], [x - 30, y + 25]], np.int32)
            pts2 = np.array([[x + 30, y - 25], [x, y], [x + 30, y + 25]], np.int32)
            cv2.polylines(img, [pts1], True, (c, c, c), thick)
            cv2.polylines(img, [pts2], True, (c, c, c), thick)
        tag = f"{'P' if kind == 0 else 'T' if kind == 1 else 'V'}-{100 + i}"
        cv2.putText(img, tag, (x - 60, y - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * font, (c, c, c), 2)
    # instrument bubbles (small circles with labels)
    for i in range(8):
        x = int(rng.integers(200, W - 200))
        y = int(rng.integers(200, H - 200))
        cv2.circle(img, (x, y), 22, (c, c, c), 2)
        cv2.putText(img, f"FIC-{200 + i}", (x - 40, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * font, (c, c, c), 2)
    return img


def rotate(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))


def main():
    os.makedirs(OUT, exist_ok=True)
    # 1) clean and sharp
    clean = base_diagram(1)
    cv2.imwrite(os.path.join(OUT, "t1_clean.png"), clean)
    # 2) skewed by 3 degrees
    cv2.imwrite(os.path.join(OUT, "t2_skewed_3deg.png"), rotate(base_diagram(2), 3))
    # 3) noisy (like a scanned copy)
    noisy = base_diagram(3)
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 18, noisy.shape).astype(np.int16)
    noisy = np.clip(noisy.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    sp = rng.random(noisy.shape[:2])
    noisy[sp < 0.01] = 0
    cv2.imwrite(os.path.join(OUT, "t3_noisy_scan.png"), noisy)
    # 4) faint gray lines (old print)
    cv2.imwrite(os.path.join(OUT, "t4_low_contrast.png"), base_diagram(4, line_color=150, thick=2))
    # 5) dense with small text
    cv2.imwrite(os.path.join(OUT, "t5_dense_small_text.png"), base_diagram(5, thick=2, font=0.6))
    print("Generated 5 images in:", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
