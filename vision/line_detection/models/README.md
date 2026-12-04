# Selected model

`best_line_cnn.keras` is the original exported fine-tuned ResNet50-U-Net checkpoint from `TAKWEEN_Line_Complete.tar.gz`.

- Input: grayscale, 256 × 256 × 1, float32 / 255.
- Output: binary line probability mask; threshold 0.5.
- Selection: validation weak IoU. No independent manual masks were available.
- SHA-256: `0a95e993d856952ed03c9d90445bfb9786c0c6dc92921f97f9a25afa09e7e9f1`

See [selection settings](../results/cnn/selection_locked.json).
