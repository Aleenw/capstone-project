"""Run the selected TAKWEEN binary line segmentation model on a drawing."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 256
STRIDE = SIZE - 64
MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'best_line_cnn.keras'


def read_grayscale(image_path):
    with Image.open(image_path) as raw:
        if 'A' in raw.getbands() or 'transparency' in raw.info:
            rgba = raw.convert('RGBA')
            white = Image.new('RGBA', rgba.size, 'white')
            return np.array(Image.alpha_composite(white, rgba).convert('L'))
        return np.array(raw.convert('L'))


def predict_full_drawing(model, gray):
    height, width = gray.shape
    padded = np.full((max(height, SIZE), max(width, SIZE)), 255, dtype='uint8')
    padded[:height, :width] = gray
    h, w = padded.shape
    xs = sorted(set(range(0, w - SIZE + 1, STRIDE)) | {w - SIZE})
    ys = sorted(set(range(0, h - SIZE + 1, STRIDE)) | {h - SIZE})
    total = np.zeros((h, w), dtype='float32')
    visits = np.zeros((h, w), dtype='uint8')
    positions = [(x, y) for y in ys for x in xs]
    for start in range(0, len(positions), 8):
        part = positions[start:start + 8]
        batch = np.stack([padded[y:y + SIZE, x:x + SIZE] for x, y in part])
        masks = np.asarray(model(batch[..., None].astype('float32') / 255,
                                 training=False))[..., 0]
        for (x, y), mask in zip(part, masks):
            total[y:y + SIZE, x:x + SIZE] += mask
            visits[y:y + SIZE, x:x + SIZE] += 1
    assert visits.min() > 0
    return total[:height, :width] / visits[:height, :width] >= 0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path, help='Raster P&ID drawing (e.g. PNG)')
    parser.add_argument('--model', type=Path, default=MODEL_PATH)
    parser.add_argument('--output', type=Path, default=Path('output/line_mask.png'))
    args = parser.parse_args()
    import tensorflow as tf

    model = tf.keras.models.load_model(args.model, compile=False)
    mask = predict_full_drawing(model, read_grayscale(args.image))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype('uint8') * 255).save(args.output)
    print(f'Saved: {args.output}')


if __name__ == '__main__':
    main()
