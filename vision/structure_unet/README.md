# Structure U-Net: lines, connection points, symbol regions

A multi-head U-Net with a resnet34 encoder that reads the structure of a P&ID tile.

It has three heads:
- **lines**: background, solid (process pipe) and non-solid (signal line);
- **points**: connection points as heatmaps. In experiment 1 there is one channel for all points. In experiment 2 there are two: **connector** (lines that join) and **crossing** (lines that cross without joining);
- **symbols**: symbol regions (where a symbol is, not its type, which comes from YOLO).

Its output is the skeleton of the plant graph. The pipes become edges, and the points tell real junctions apart from lines that only cross.

## Folder layout

```
structure_unet/
├── experiments/
│   ├── exp1_v1/   experiment 1: notebook + results (single point channel)
│   │   ├── unet_v1.ipynb
│   │   └── results/
│   └── exp2_v2/   experiment 2: notebook + results (connector vs crossing, full-sheet export)
│       ├── unet_v2.ipynb
│       └── results/   (sheets/ = full-sheet JSON for the Graph Builder)
└── README.md
```

The local `weights/` folder is not uploaded to GitHub. Experiment 1 weights are in the repo at `vision/weights/structure_unet_best.pt`; experiment 2 weights (`unet_v2_best.pt`, 94 MB) are shared separately.

## Data (same for both experiments)
- Dataset: [PID2Graph](https://zenodo.org/records/14803338) (CC BY-SA 4.0), the patched tiles.
- Training subsets: PID2Graph Synthetic (225 diagrams) and Dataset PID (450 diagrams). At most 25 tiles per diagram.
- Validation: 10% of the diagrams of each training subset.
- Test: PID2Graph OPEN100, 12 real P&IDs and 1,629 tiles. It is never used for training or for model selection.
- Splits are made by diagram, not by tile, so there is no leakage. Both experiments use the same `splits.json` (seed 42).

## Results on PID2Graph OPEN100 (real drawings, unseen)

| Method | Line tol-F1 (3 px) | Precision | Recall | Point F1 (5 px, location) | Connector F1 | Crossing F1 | Symbol box recall |
|---|---|---|---|---|---|---|---|
| Hough baseline | 0.676 | 0.523 | 0.956 | – | – | – | – |
| Exp. 1: U-Net v1 | **0.830** | **0.759** | 0.915 | 0.551 | – | – | 0.808 |
| **Exp. 2: U-Net v2** | 0.827 | 0.744 | **0.931** | **0.652** | **0.669** | **0.502** | **0.889** |

Point type in experiment 2 (points matched within 5 px):

|  | predicted connector | predicted crossing |
|---|---|---|
| **GT connector** | 19,802 | 623 |
| **GT crossing** | 269 | 4,662 |

When a point is found, its type is right 96.5% of the time. A crossing predicted as a connector (which would add a false connection to the graph) happens for 5.5% of the crossings.

Symbol box recall by class:

| Class | GT boxes | Exp. 1 | Exp. 2 |
|---|---|---|---|
| valve | 4,036 | 0.983 | **0.996** |
| instrumentation | 5,593 | 0.976 | **0.991** |
| pump | 307 | 0.977 | **0.987** |
| arrow | 6,389 | 0.721 | **0.962** |
| general | 3,704 | 0.819 | **0.867** |
| inlet/outlet | 1,251 | **0.289** | 0.219 |
| tank | 882 | 0.198 | **0.226** |

In each experiment, `results/overlays/` shows the ground truth (left) next to the model output (right), and `results/curves.png` shows the training curves.

## Experiment 1: U-Net v1
- Hyperparameter search on validation only: 6 short trials over the encoder (resnet34, efficientnet-b3) and the learning rate (1e-4, 3e-4, 1e-3). The best was **resnet34 with lr = 1e-3**.
- Full run on a Kaggle T4: 512 px content-aware crops, 10k crops per epoch, AdamW, warmup then a cosine schedule, AMP.
- Early stopping on validation line F1. It stopped after 44 epochs, about 4.5 h, and the best epoch was 37.
- Loss: lines Dice + class-weighted cross-entropy; points CenterNet focal loss; symbols Dice + BCE.
- Weights: `vision/weights/structure_unet_best.pt` (98 MB).

## Experiment 2: U-Net v2 (what changed and why)
| Change | Why |
|---|---|
| Points head with 2 channels (connector, crossing), one focal loss per class | v1 could not tell a junction from a crossing, so every crossing became a false connection in the graph |
| Model selection on the mean of line F1, connector F1 and crossing F1 | v1 selected on lines only |
| Point thresholds tuned per class on validation (connector 0.5, crossing 0.6) | v1 used a fixed 0.5 |
| Scan-like augmentation: blur, noise, JPEG, downscale, stroke thickness, ±2° rotation | to narrow the gap between synthetic training data and real drawings |
| Points loss weight 1.5 (was 1.0), up to 60 epochs, patience 8 | points were the weakest head |
| Validation symbol recall bug fixed | v1 counted symbols outside the crop as misses |
| Weights loaded with `weights_only=True` | safe loading |
| Full-sheet export of the 12 Complete OPEN100 sheets (`results/sheets/*.json`) | input for the Graph Builder: lines, typed points and symbol boxes in original sheet pixels |

Training: 50 epochs, about 6.3 h on a Kaggle T4; early stopping, best epoch 41 (validation score 0.991).

## Known limitations
- **Crossing F1 (0.50)** is the weakest result. The type is rarely confused (see the table above); the errors are mostly crossings that are missed or extra points. Validation is 0.99, so this is mostly the gap between synthetic and real drawings.
- **Tanks (0.23) and inlet/outlet (0.22)** have low box recall. Their boxes are large and include the legs, and inlet/outlet is rare in training. Both are left to the symbol detector (YOLO).
- The OPEN100 ground truth marks some text leader lines as pipes. The model correctly does not draw them as pipes, which slightly lowers its measured score.

## How to run (Kaggle)
1. Import `experiments/exp2_v2/unet_v2.ipynb` (or `experiments/exp1_v1/unet_v1.ipynb` for experiment 1).
2. Add the `pid2graph-patched` dataset as input.
3. Set GPU T4 and turn Internet on.
4. In the first cell, set `MODE`:
   - `"smoke"`: a quick end-to-end check, run with Run All;
   - `"train"`: the full training, test and export, run as Save & Run All (Commit);
   - `"export"` (experiment 2): load an attached `best.pt` and only run test and export.
