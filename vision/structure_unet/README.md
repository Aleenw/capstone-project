# Structure U-Net: lines, connection points, symbol regions

A multi-head U-Net with a resnet34 encoder that reads the structure of a P&ID tile.

It has three heads:
- **lines**: background, solid (process pipe) and non-solid (signal line);
- **points**: connection points (connector and crossing) as a heatmap;
- **symbols**: symbol regions (where a symbol is, not its type, which comes from YOLO).

Its output is the skeleton of the plant graph. The pipes become edges, and the points tell real junctions apart from lines that only cross.

## Data
- Dataset: [PID2Graph](https://zenodo.org/records/14803338) (CC BY-SA 4.0), the patched tiles.
- Training subsets: PID2Graph Synthetic (225 diagrams) and Dataset PID (450 diagrams). At most 25 tiles per diagram.
- Validation: 10% of the diagrams of each training subset.
- Test: PID2Graph OPEN100, 12 real P&IDs and 1,629 tiles. It is never used for training or for model selection.
- Splits are made by diagram, not by tile, so there is no leakage (see `results/splits.json`).

## Results on PID2Graph OPEN100 (real drawings, unseen)

| Method | Line tol-F1 (3 px) | Precision | Recall | Point F1 (5 px) | Symbol box recall |
|---|---|---|---|---|---|
| **U-Net** | **0.830** | **0.759** | 0.915 | 0.551 | 0.808 |
| Hough baseline (Otsu + morphology + HoughLinesP) | 0.676 | 0.523 | 0.956 | – | – |

The U-Net is **+15.4 points** of line F1 and **+23.6 points** of precision above the classical baseline.

Symbol box recall by class:

| Class | GT boxes | Box recall |
|---|---|---|
| valve | 4,036 | 0.983 |
| pump | 307 | 0.977 |
| instrumentation | 5,593 | 0.976 |
| general | 3,704 | 0.819 |
| arrow | 6,389 | 0.721 |
| inlet/outlet | 1,251 | 0.289 |
| tank | 882 | 0.198 |

`results/overlays/` shows the ground truth (left) next to the U-Net output (right). `results/curves.png` shows the training curves.

## Training
- Hyperparameter search on validation only: 6 short trials over the encoder (resnet34, efficientnet-b3) and the learning rate (1e-4, 3e-4, 1e-3). The best was **resnet34 with lr = 1e-3**.
- Full run on a Kaggle T4:
  - 512 px content-aware crops, 10k crops per epoch;
  - AdamW, warmup then a cosine schedule, AMP;
  - early stopping on validation line F1. It stopped after 44 epochs, about 4.5 h, and the best epoch was 37.
- Loss:
  - lines: Dice + class-weighted cross-entropy;
  - points: CenterNet focal loss;
  - symbols: Dice + BCE.

## Known limitations
- **Tanks (0.20) and inlet/outlet (0.29)** have low box recall. Their boxes are large and include the legs, and the model covers only the vessel body. Tank legs are sometimes predicted as pipes.
- **Point F1 (0.55)** is the weakest head on the real drawings. On the validation data it is 0.99, so this is mostly the gap between synthetic and real drawings.
- The OPEN100 ground truth marks some text leader lines as pipes. The model correctly does not draw them as pipes, which slightly lowers its measured score.
- The validation "symbol recall" printed during training (about 0.27) is wrong because of a metric bug. It counts symbols lying completely outside the crop as misses. The bug does not affect model selection, which uses line F1. The test number above is computed on full tiles and is correct.

## How to run
1. On Kaggle, import `notebooks/unet_kaggle.ipynb`.
2. Add the `pid2graph-patched` dataset as input.
3. Set GPU T4 and turn Internet on.
4. In the first cell, set `MODE`:
   - `"smoke"`: a quick end-to-end check, run with Run All;
   - `"search"`: the 6-trial hyperparameter search, run as Save & Run All (Commit);
   - `"train"`: the full training, run as Save & Run All (Commit). The search result is already set: `encoder="resnet34", lr=1e-3`.

The trained weights are in `vision/weights/structure_unet_best.pt` (93 MiB, PyTorch checkpoint with `model` state dict and `cfg`). Load them with `UNet3Heads(ckpt["cfg"]["encoder"], weights=None)` from the notebook, then `load_state_dict(ckpt["model"])`.
