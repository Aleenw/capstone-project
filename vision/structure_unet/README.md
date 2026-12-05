# Structure U-Net

A U-Net (resnet34 encoder) that reads the structure of a P&ID. It has three outputs:
- **lines**: solid (pipe) and non-solid (signal);
- **points**: connector (where a line attaches to a symbol) and crossing (a line junction: corner, T or +);
- **symbols**: where symbols are (their type comes from YOLO).

These outputs are the input for building the graph.

## Folder layout
```
experiments/
├── exp1_v1/   unet_v1.ipynb + results/
└── exp2_v2/   unet_v2.ipynb + results/   (results/sheets/ = JSON for the Graph Builder)
```
Weights: v1 is in `vision/weights/structure_unet_best.pt` and v2 in `vision/weights/structure_unet_v2_best.pt`.

## Data
- [PID2Graph](https://zenodo.org/records/14803338) (CC BY-SA 4.0).
- Train / val: Synthetic (225 / 25 diagrams) and Dataset PID (450 / 50 diagrams).
- Test: OPEN100, 12 real drawings that are never used for training.
- The split is by diagram, and both experiments use the same `splits.json`.

## Results on OPEN100
| Method | Line F1 | Point F1 | Connector F1 | Crossing F1 | Symbol recall |
|---|---|---|---|---|---|
| Hough baseline | 0.676 | – | – | – | – |
| v1 | **0.830** | 0.551 | – | – | 0.808 |
| **v2** | 0.827 | **0.652** | **0.669** | **0.502** | **0.889** |

Line F1 uses a 3 px tolerance and point F1 a 5 px tolerance.

## What changed in v2
- The points output is split into two classes, connector (line-to-symbol) and crossing (line junction).
- Scan-like augmentation narrows the gap between synthetic and real drawings.
- The model is selected on lines and points together, and the point thresholds are tuned on validation.
- v2 exports the 12 full sheets for the Graph Builder.

## Limitations
- **Crossing F1 is 0.50.** Validation is 0.99, so the gap is between synthetic and real drawings. Crossings differ across subsets: in Synthetic 93% are corners (2 lines), while in OPEN100 42% are T-junctions (3 lines).
- **Tank (0.23) and inlet/outlet (0.22)** have low recall. Inlet/outlet does not appear in the training data at all.

## How to run (Kaggle)
1. Import the notebook and add the `pid2graph-patched` dataset.
2. Turn on GPU T4 and Internet.
3. Set `MODE` to `"smoke"` for a quick check or `"train"` for the full run.
