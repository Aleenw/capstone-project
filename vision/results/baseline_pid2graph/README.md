# Baseline - YOLO26m on PID2Graph (frozen)

This folder is the frozen M1 baseline. Do not edit, delete or overwrite anything here.
Any improved model gets its own versioned folder.

| File | What it is |
|---|---|
| `../../weights/pid_yolo26m_pid2graph_baseline.pt` | Baseline weights (best epoch 21) |
| `baseline_config.json` | Environment, data split, training arguments, results, caveats |
| `data.yaml` | YOLO dataset config used for training |
| `baseline_training_notebook.ipynb` | Training notebook (Kaggle notebook817e81b456) |
| `baseline_analysis_notebook.ipynb` | Analysis notebook (Kaggle notebookacd11dc6c7) |
| `results_yolo26m_pid2graph_baseline.csv/.png` | Per-epoch training curves |
| `summary_baseline.csv` | VALID, OPEN100 tiles, OPEN100 pages (old slicing, invalid) |
| `per_class_test_tiles_baseline.csv` | Per-class AP on OPEN100 tiles |
| `per_class_test_pages_oldslice_baseline.csv` | Per-class AP, full pages, 2000-px window (invalid scale) |
| `summary_fullpage_fixed.csv`, `per_class_test_pages_fixed.csv` | Full pages, 809-px window (window derived from OPEN100 ground truth - reference only, not deployable) |
| `open100_tiles_confusion.csv` | Confusion on OPEN100 tiles (conf 0.25, IoU 0.5) |
| `raw_label_inventory.csv`, `median_symbol_size_px.csv` | Label counts and symbol sizes (sampled: 25 tiles per diagram) |
| `MANIFEST.sha256` | SHA-256 of every file above |

## Methodological caveats
- OPEN100 results were seen before improvement decisions and influenced which classes are targeted. OPEN100 is not fully independent of development.
- The 809-px window was computed from OPEN100 ground truth. It must not be used as the deployed tiling setting.
- `optimizer=auto` was used: Ultralytics chose the optimizer and learning rate itself, so `lr0` was not applied.
