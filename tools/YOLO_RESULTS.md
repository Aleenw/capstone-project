# M1 Symbol Detection — Results

Dataset: `fatimsss1111/symbols` (Kaggle), cleaned from 180 to 92 classes.
Both runs used identical settings: `imgsz=640`, `batch=16`, `epochs=50`,
`patience=10`, `seed=42`, Ultralytics 8.4.225, Tesla T4.
Only the model architecture differs.

Reproduce with `tools/train_yolo.py`.

## Headline

| Metric | YOLO11m | **YOLO26m** | Δ |
|---|---|---|---|
| **mAP@0.5** | 0.487 | **0.523** | +0.036 |
| mAP@0.5:0.95 | 0.263 | **0.291** | +0.028 |
| Precision | 0.609 | **0.718** | +0.109 |
| Recall | 0.419 | **0.439** | +0.020 |
| Best epoch | 7 | 28 | |
| Epochs run | 17 | 38 | |
| Duration | 1.42 h | 3.37 h | |

YOLO26m wins on every metric. Its largest gain is Precision (+0.109) — far
fewer false positives, which matters because a spurious symbol becomes a
phantom node when the graph is built.

YOLO11 saturated at epoch 7; YOLO26 kept improving to epoch 28 on the same
data, so YOLO11's ceiling came from the model, not the dataset.

## Dataset facts

| | |
|---|---|
| Images | 11,027 |
| **Unique source diagrams** | **483** (≈23× augmentation) |
| Split by source | train 291 / valid 95 / test 97 |
| Source leakage between splits | **none** |
| Classes | 180 → 92 (80 dropped) |
| Boxes | 31,585 kept / 1,628 dropped |
| Training images with no labels | 1,679 of 10,259 (16%) |

Visual inspection of random samples shows the dataset is a mix of symbol
legend sheets, small diagram fragments, equipment catalogues, and at least
one **photograph of a physical valve**. It is not a set of full P&ID drawings
(2.9 boxes per image on average).

## Per-class results, YOLO26m (classes with ≥5 validation instances)

| Class | Instances | YOLO11 | YOLO26 | Δ |
|---|---|---|---|---|
| Gate Valve | 82 | 0.733 | **0.825** | +0.092 |
| Pneumatic-Diaphragm Gate Valve | 76 | 0.787 | **0.824** | +0.037 |
| Needle Valve | 57 | 0.601 | **0.640** | +0.039 |
| Ball Valve | 51 | 0.572 | **0.614** | +0.042 |
| Check Valve | 51 | 0.646 | **0.739** | +0.093 |
| Centrifugal Pump | 47 | 0.706 | **0.765** | +0.059 |
| Butterfly Valve | 39 | **0.664** | 0.613 | −0.051 |
| Hand Operated Gate Valve | 33 | **0.537** | 0.482 | −0.055 |
| 3 Way Gate Valve | 32 | 0.598 | **0.706** | +0.108 |
| Globe Valve | 24 | **0.624** | 0.612 | −0.012 |
| Angle Valve | 21 | 0.716 | **0.826** | +0.110 |
| Plug Valve | 21 | **0.443** | 0.414 | −0.029 |
| Diaphragm Valve | 20 | **0.361** | 0.168 | −0.193 |
| PSV | 20 | 0.459 | **0.624** | +0.165 |
| Fail Safe Position | 19 | 0.452 | **0.648** | +0.196 |
| Pressure Regulator | 18 | **0.306** | 0.277 | −0.029 |
| 4 Way Gate Valve | 16 | 0.833 | **0.967** | +0.134 |
| Orifice | 16 | 0.726 | **0.944** | +0.218 |
| Cock Valve | 15 | 0.472 | **0.513** | +0.041 |
| Hydraulic Operated Gate Valve | 13 | 0.219 | **0.361** | +0.142 |
| Motor Operated Gate Valve | 13 | 0.422 | **0.743** | +0.321 |
| Rotary Piston-Pneumatic Gate Valve | 13 | 0.644 | **0.747** | +0.103 |
| Closed Gate Valve | 12 | **0.961** | 0.824 | −0.137 |
| Hand Operated Angle Valve | 12 | 0.215 | **0.238** | +0.023 |
| Solenoid Operated Gate Valve | 10 | 0.603 | **0.651** | +0.048 |
| BackPressure Regulator | 9 | 0.537 | **0.652** | +0.115 |
| Bleeder Valve | 9 | 0.554 | 0.554 | 0 |
| Pinch Valve | 8 | 0.471 | **0.538** | +0.067 |
| Balance Diaphragm Gate Valve | 7 | 0.423 | **0.713** | +0.290 |
| Hand Operated Globe Valve | 7 | 0.667 | **0.767** | +0.100 |
| Solenoid Closed Valve | 7 | 0.165 | **0.422** | +0.257 |
| Motor Operated Angle Valve | 6 | **0.751** | 0.639 | −0.112 |
| Pneumatic-Diaphragm Butterfly Valve | 6 | **0.424** | 0.366 | −0.058 |
| Gauge | 5 | **0.604** | 0.425 | −0.179 |
| Motor | 5 | 0.434 | **0.762** | +0.328 |
| Hydraulic Operated Globe Valve | 5 | **0.723** | 0.708 | −0.015 |

24 wins for YOLO26, 11 for YOLO11, 1 tie.

YOLO26's biggest gains are all on **valves with small actuator symbols**
(Motor +0.328, Motor Operated Gate Valve +0.321, Balance Diaphragm +0.290),
so it reads the small actuator glyph drawn on top of the valve body better.

## Known failures

**Instrument family — zero across the board (YOLO26):**

| Class | Instances | YOLO11 | YOLO26 |
|---|---|---|---|
| Pressure Controller | 1 | 0.091 | **0** |
| Pressure Indicating Controller | 1 | 0.091 | **0** |
| Pressure Indicator | 1 | 0.077 | **0** |
| Pressure Recorder | 1 | 0.100 | **0** |
| Pressure Recording Controller | 1 | 0.059 | **0** |
| Temp Transmitter | 1 | 1.000 | **0** |

ISA instrument symbols are circles containing a text tag (`PT`, `PI`, `PR`,
`PIC`, `PRC`). They differ textually, not geometrically, so a detector at
640 px cannot separate them. This needs OCR, not detection.

**Not measurable at all:** tanks, vessels and compressors have **zero**
validation instances. 24 of 92 classes never appear in the validation set.

## Validation set is too small to trust

882 instances across 92 classes. Many classes have a single instance, which
produces random scores: `Rotameter` and `Knife Valve` score 1.000 on one
instance; `Closed Ball Valve` and `Slide Valve` score 0 on one instance.

A 0.036 gap measured on a set this small carries real noise. The research
plan requires ≥3 seeds and a paired Wilcoxon test before claiming
superiority.

**Defensible:** *"In a single run under identical settings, YOLO26m
outperformed YOLO11m by 0.036 mAP@0.5."*
**Not yet supported:** *"YOLO26 is better than YOLO11 for P&ID symbols."*

## Priorities

1. **Expand the validation set** — nothing can be measured until this is fixed.
   For the HydroPID generator, tanks and vessels first: they are the boundary
   condition for any WNTR model and are currently absent.
2. **Redesign the class list** — collapse the instrument family into one
   `instrument_bubble` class and let OCR read the tag; merge actuator variants
   or move them to a second classification head.
3. **Raise effective resolution** — tile with overlap (SAHI) or increase
   `imgsz`. The actuator confusion is a pixel problem.
4. Architecture comparison is the lowest priority. Recall at 0.44, not the
   choice of model, is what limits graph construction.

## Artefacts

| What | Where |
|---|---|
| YOLO26 weights, logs, 500 output files | Kaggle notebook `YOLO26`, Version 1 |
| YOLO11 weights (`best.pt`, `last.pt`) | downloaded locally before the Colab session ended |

Weights are not committed here — they are 44 MB binaries. Pull them from
Kaggle when needed.
