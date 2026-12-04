# TAKWEEN AI — M2: Line detection

Stage 02 · Computer vision · PID2Graph

This module extracts connection-line pixels from P&ID drawings so that detected symbols can later be connected into a graph. It treats solid and non-solid lines as a single foreground class. It does not classify the line style or reconstruct the full graph yet.

## Project structure and stages

| File | Stage | Status |
| --- | --- | --- |
| [01_line_eda.ipynb](01_line_eda.ipynb) | Drawing split and line geometry EDA | Completed |
| [02_line_preparation.ipynb](02_line_preparation.ipynb) | Weak masks and 256 × 256 tiles | Completed |
| [03_opencv_baseline.ipynb](03_opencv_baseline.ipynb) | Traditional CV baseline | Completed |
| [04_line_cnn.ipynb](04_line_cnn.ipynb) | CNN training, selection and test | Completed (weak labels) |
| [predict.py](predict.py) | Standalone full-image inference | Added; not validated on new drawings |
| [models/](models/) | Selected Keras checkpoint | Exported |
| [results/](results/) | Saved metrics, settings, plots and split | Archived snapshots |
| [docs/experiment_report.md](docs/experiment_report.md) | Detailed experiment notes | Available |

## Dataset

The same drawing-level split as the VGG16 symbol experiment is used. Unknown mask pixels are ignored in training and evaluation.

| Split | Drawings | Tiles |
| --- | ---: | ---: |
| Train | 606 | 21,005 |
| Validation | 79 | 2,528 |
| Test | 77 | 2,464 |

Training edges are imbalanced (219,151 solid vs. 11,947 non-solid usable edges). Only the training split uses extra edge-centered tiles.

## Model comparison

All scores below are validation IoU against the same approximate reference masks.

| Method | Validation IoU |
| --- | ---: |
| OpenCV morphology | 61.80% |
| VGG16 (shallow) | 0.0005% |
| ResNet50 (shallow) | 88.23% |
| U-Net | 91.76% |
| VGG16-U-Net | 93.95% |
| ResNet50-U-Net | 95.00% |
| ResNet50-U-Net + targeted sampling and augmentation | 96.11% |
| **Fine-tuned ResNet50-U-Net** | **97.18%** |

Historical completed random-search trials are preserved in the [validation results](results/cnn/validation_experiments.csv); neither outperformed the selected model. The partial third trial has a history but no final score.

![Validation comparison](results/cnn/validation_comparison.png)

## Held-out test results

| Metric | Result |
| --- | ---: |
| IoU | 97.26% |
| Dice | 98.61% |
| Precision | 98.34% |
| Recall | 98.89% |
| Solid pixel recall | 98.85% |
| Non-solid pixel recall | 99.34% |

![Test examples](results/cnn/test_examples.png)

These are **weak-mask agreement scores**, not independently verified segmentation accuracy. In the separate graph diagnostic using known node positions, edge precision was 93.72%, recall 33.49% and F1 49.34%. Only 5.10% of eligible reference edges were co-visible in the sampled tiles. Full graph reconstruction is still in progress.

## Run inference

From the shared repository root:

```bash
python -m pip install -r vision/line_detection/requirements.txt
python vision/line_detection/predict.py path/to/drawing.png --output line_mask.png
```

The included model is the original saved checkpoint. Inference uses overlapping 256 × 256 tiles, grayscale normalization, overlap averaging and a 0.5 threshold, following notebook 04. The output is a black-and-white line mask at the original image size (white = predicted line). This standalone wrapper has not been tested with the actual TensorFlow model in this packaging environment.

## Reproduce the experiments

Run notebooks from `vision/line_detection/` so their original relative paths resolve. The notebook files keep their original code and saved outputs. To use already prepared data and all original checkpoints, copy `TAKWEEN_Line_Complete.tar.gz` from the original submission into this directory and extract it locally:

```bash
cd vision/line_detection
tar -xzf TAKWEEN_Line_Complete.tar.gz
jupyter lab
```

For a fresh run of notebooks 01–04, also provide `VGG16_final_results.zip`, `PID2Graph_balanced_results.zip` and `PID2Graph_Preprocessed.zip` (or `PID2Graph.zip` / extracted `PID2Graph/`). Those inputs are not included in the original results archive. Use a fresh output directory for changed experiment settings; inspect mask overlays before approving them. Saved outputs include historical trials not rerun by the edited notebook, so a fresh run may produce a different historical ranking table. Results in `results/` are static snapshots, not notebook runtime inputs.

Large datasets, temporary files and full training archives are kept outside Git. The original submission should be retained for reproducibility. The selected model is only about 8 MB and is included for convenient inference.

## Next steps

Independent manual masks, full-drawing evaluation, line tracing across tiles, crossing/junction handling and symbol-to-line integration.
