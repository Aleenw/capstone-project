# M1 Symbol Detection — YOLO11m vs YOLO26m

Dataset: `fatimsss1111/symbols`, cleaned from 180 to 92 classes.

Both runs used **identical settings**: `imgsz=640`, `batch=16`, `epochs=50`,
`patience=10`, `seed=42`, Ultralytics 8.4.225, Tesla T4, and the same class
mapping pipeline. The only variable is the model architecture.

| Metric | YOLO11m | **YOLO26m** | Δ |
|---|---|---|---|
| **mAP@0.5** | 0.505 | **0.523** | +0.018 |
| mAP@0.5:0.95 | 0.276 | **0.291** | +0.015 |
| Precision | 0.704 | **0.718** | +0.014 |
| Recall | 0.420 | **0.439** | +0.019 |
| Best epoch | 19 | 28 | |

YOLO26m is ahead on all four metrics, but by a small margin.

- YOLO11m: `vision/results_yolo11/`, notebook `vision/notebooks/pid_yolo11m_kaggle.ipynb`
- YOLO26m: `vision/results_yolo26/`, script `vision/notebooks/pid_yolo26m_kaggle.py`

## Dataset

| | |
|---|---|
| Images | 11,027 |
| **Unique source diagrams** | **483** (≈23× augmentation) |
| Split by source | train 291 / valid 95 / test 97 |
| Source leakage between splits | **none** |
| Classes | 180 → 92 (80 dropped) |
| Boxes | 31,585 kept / 1,628 dropped |
| Validation set | 380 images / 882 instances |
| Training images with no labels | 1,679 of 10,259 (16%) |

Visual inspection of random samples shows a mix of symbol legend sheets,
small diagram fragments, equipment catalogues and at least one **photograph
of a physical valve**. Average 2.9 boxes per image — these are not full P&ID
drawings.

## YOLO26m per-class (classes with ≥5 validation instances)

| Class | Instances | mAP@0.5 |
|---|---|---|
| 4 Way Gate Valve | 16 | 0.967 |
| Orifice | 16 | 0.944 |
| Angle Valve | 21 | 0.826 |
| Gate Valve | 82 | 0.825 |
| Pneumatic-Diaphragm Gate Valve | 76 | 0.824 |
| Closed Gate Valve | 12 | 0.824 |
| Hand Operated Globe Valve | 7 | 0.767 |
| Centrifugal Pump | 47 | 0.765 |
| Motor | 5 | 0.762 |
| Rotary Piston-Pneumatic Gate Valve | 13 | 0.747 |
| Motor Operated Gate Valve | 13 | 0.743 |
| Check Valve | 51 | 0.739 |
| Balance Diaphragm Gate Valve | 7 | 0.713 |
| Hydraulic Operated Globe Valve | 5 | 0.708 |
| 3 Way Gate Valve | 32 | 0.706 |
| BackPressure Regulator | 9 | 0.652 |
| Solenoid Operated Gate Valve | 10 | 0.651 |
| Fail Safe Position | 19 | 0.648 |
| Needle Valve | 57 | 0.640 |
| Motor Operated Angle Valve | 6 | 0.639 |
| PSV | 20 | 0.624 |
| Ball Valve | 51 | 0.614 |
| Butterfly Valve | 39 | 0.613 |
| Globe Valve | 24 | 0.612 |
| Bleeder Valve | 9 | 0.554 |
| Pinch Valve | 8 | 0.538 |
| Cock Valve | 15 | 0.513 |
| Hand Operated Gate Valve | 33 | 0.482 |
| Gauge | 5 | 0.425 |
| Solenoid Closed Valve | 7 | 0.422 |
| Plug Valve | 21 | 0.414 |
| Pneumatic-Diaphragm Butterfly Valve | 6 | 0.366 |
| Hydraulic Operated Gate Valve | 13 | 0.361 |
| Pressure Regulator | 18 | 0.277 |
| Hand Operated Angle Valve | 12 | 0.238 |
| Diaphragm Valve | 20 | 0.168 |

## Known failures

**Instrument family — zero across the board:**

| Class | Instances | mAP@0.5 |
|---|---|---|
| Pressure Controller | 1 | 0 |
| Pressure Indicating Controller | 1 | 0 |
| Pressure Indicator | 1 | 0 |
| Pressure Recorder | 1 | 0 |
| Pressure Recording Controller | 1 | 0 |
| Temp Transmitter | 1 | 0 |

ISA instrument symbols are circles containing a text tag (`PT`, `PI`, `PR`,
`PIC`, `PRC`). They differ textually, not geometrically, so a detector at
640 px cannot separate them. This needs **OCR (M5) + tag parsing (M6)**, not
detection. M1 should emit one generic `instrument_bubble` class instead.

**Actuator variants are confused.** The base `Gate Valve` scores 0.825, but
`Hydraulic Operated Gate Valve` scores 0.361 — the difference is a small
actuator glyph drawn on top of the valve body, only a few pixels at 640 px.
This is a resolution problem; tiling with overlap (SAHI) or a higher `imgsz`
is the fix.

**Not measurable at all.** Tanks, vessels and compressors have **zero**
validation instances. Only 68 of 92 classes appear in the validation set.
Tanks are the boundary condition for any WNTR hydraulic model, so this is
the highest-priority gap for the HydroPID generator.

## Measurement caveat

882 instances across 92 classes is too thin. Single-instance classes produce
random scores (`Rotameter` 1.000 on one instance, `Slide Valve` 0 on one
instance). A 0.018 gap on a set this small carries real noise.

The research plan requires ≥3 seeds and a paired Wilcoxon test before
claiming superiority.

**Defensible:** *"In a single run under identical settings, YOLO26m scored
0.523 mAP@0.5 against YOLO11m's 0.505."*
**Not yet supported:** *"YOLO26 is better than YOLO11 for P&ID symbols."*

## Priorities

1. **Expand the validation set.** Nothing can be measured until this is
   fixed — tanks and vessels first.
2. **Redesign the class list.** Collapse the instrument family into one
   class and let OCR read the tag; merge actuator variants.
3. **Raise effective resolution** (SAHI tiling or larger `imgsz`).
4. Architecture comparison is the lowest priority. Recall at 0.44 — not the
   choice of model — is what limits graph construction.

## Weights

Not committed (44 MB binaries). Download from the Kaggle notebook `YOLO26`,
Version 1, under `runs/pid_m1_clean/weights/`.
