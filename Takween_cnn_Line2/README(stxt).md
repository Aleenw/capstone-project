# TAKWEEN - Line Detection (splits.json)

## What are we trying to do?

Our goal in this part of TAKWEEN is to detect the lines in P&ID drawings while ignoring the text, symbols and background. We want to use the lines later to understand which symbols are connected to each other. Before that, we need to see if the model can detect both solid and non-solid lines on drawings it has not seen before.

In this experiment we used the given `splits.json` instead of our original (OG) split. We kept the results in separate folders so we can compare the experiments without overwriting our old work.

## 01 - Dataset and split

We loaded version 1 of `muhannadalshamrani/pid2graph` from Kaggle and matched the drawings with their GraphML files. We used `splits.json` as it was given to us, rather than splitting the dataset again.

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| PID2Graph Synthetic | 225 | 25 | 0 |
| Dataset PID | 450 | 50 | 0 |
| PID2Graph OPEN100 | 0 | 0 | 12 |
| Total | 675 | 75 | 12 |

We matched all 762 drawings and found no drawing ID overlap between the partitions. We checked exact image hashes too, but this does not rule out near-duplicate drawings.

From the GraphML we extracted 265,198 nodes and 290,358 edges. We checked the bounding boxes and endpoints and found 501 nodes with invalid geometry and 27 unusable solid edges. We excluded invalid geometry from mask generation rather than deleting the graph connections.

The usable training edges consist of 243,725 solid and 13,753 non-solid edges, which is a ratio of 17.72:1. Since we need both types, we decided to balance the tiles instead of removing solid edges or changing the drawings.

## 02 - Line preparation

The GraphML tells us where the symbols and connections are, but not exactly which pixels belong to each line. So we used the original image and the graph together to create approximate masks:

- Convert the drawings to grayscale, compositing transparency on white where needed.
- Find dark pixels relative to the background of each drawing.
- Exclude the interior of equipment boxes, while keeping connectors and crossings available.
- Check the visible ink along the straight path between nodes. We used a support threshold of 0.75 for solid and 0.35 for non-solid edges, with a 7-pixel corridor around accepted paths.
- Label likely lines as `1`, background as `0` and uncertain pixels as `255`. During training, `255` becomes `-1` and is ignored by the loss and metrics.

Why tiles? `splits.json` already assigns the full drawings to train, validation or test, but it does not contain cropped images or pixel masks. Resizing large drawings to 256 x 256 could remove thin or dashed lines. We crop at the original scale instead, keeping every tile in its parent drawing's partition.

| Tile pool | Count |
| --- | ---: |
| Train - uniform | 8,100 |
| Train - solid targeted | 8,100 |
| Train - non-solid targeted | 7,266 |
| Total training pool | 23,466 |
| Validation - uniform | 2,400 |
| Test - uniform | 384 |

We processed the drawings one at a time to avoid loading all of them into memory. Validation and test use 32 randomly selected tiles per drawing, not exhaustive coverage of the sheets.

### What did we notice from the masks?

All usable non-solid training edges were accepted, but only 53.78% of solid edges were accepted. When we checked further, 112,651 solid edges had missing support and only 9 of the evaluated solid edges were rejected. Lowering the support threshold will not fix missing support values. We need to check geometry and symbol masking as well.

Most tiles have few unknown pixels, with average unknown fractions of 1.75% in training and 2.14% in validation. The overlays show that the masks can follow both line styles, but also that some visible lines are not labeled as positive. These are weak labels, not manually verified segmentation masks.

We exported 60 validation images for independent manual labeling. No completed manual validation masks were used in this run.

## 03 - OpenCV baseline

Before using deep learning we wanted to see how far we can get with normal image processing. We tried thresholding, morphology, Hough lines and combined methods using different thresholds and lengths, and compared them on the same 2,400 validation tiles.

| Method | Validation weak IoU |
| --- | ---: |
| morphology_24 | 63.05% |
| morphology_12 | 57.25% |
| threshold_180 | 56.93% |
| hough_12 | 56.78% |
| hough_24 | 55.86% |
| combined_160 | 55.75% |
| combined_24 | 54.74% |
| combined_12 | 53.98% |
| combined_200 | 11.36% |

We kept `morphology_24` (threshold 180, length 24) because it gave the best IoU. Its precision was 65.64% and recall was 94.11% against the weak masks. Looking at the predictions, OpenCV can detect long straight lines, but it also detects table borders and parts of text and misses some dashed lines. This is why we wanted to see if a CNN could learn a better representation of the lines.

## 04 - CNN experiments

We first trained five baseline architectures with uniform tiles. We used shallow VGG16 and ResNet50 models to see how well the encoders work with a simpler decoder, then U-Net and U-Net variants to see whether the skip connections and detailed decoder help preserve thin lines.

### Settings

| Setting | Value |
| --- | --- |
| Input | 256 x 256 x 1 grayscale, float32 / 255 |
| Seed | 42 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Batch size | 8 |
| Max epochs | 25 |
| Early stopping patience | 4 |
| Loss | Masked BCE + Dice |
| Model selection | Validation weak foreground IoU |
| Prediction threshold | 0.5 |
| Training tile draws per epoch | 8,100 |

We used BCE to learn the pixel labels and Dice to focus on foreground overlap, since the background takes up most of the image. Unknown pixels are excluded from both parts. We used early stopping and checkpointing so we can retain the best validation model instead of just using the last epoch.

| Model | Validation weak IoU | Best epoch |
| --- | ---: | ---: |
| VGG16 (shallow) | 0.00% | 1 |
| ResNet50 (shallow) | 88.38% | 12 |
| U-Net | 96.43% | 24 |
| VGG16-U-Net | 95.56% | 5 |
| ResNet50-U-Net | 95.56% | 12 |
| U-Net + balancing + augmentation | **97.06%** | **14** |

VGG16 did not learn useful foreground predictions at our threshold. The validation IoU was zero for all five epochs. U-Net gave us the best baseline on this split, so we used it for the next experiment. We did not assume the OG architecture would win again.

### Balancing and augmentation

We kept the same number of training tile draws per epoch. Instead of 8,100 uniform tiles, we used 4,050 uniform tiles, 2,025 solid targeted tiles and 2,025 non-solid targeted tiles. All 8,100 were unique and came from training drawings only.

| Metric | Uniform | Balanced |
| --- | ---: | ---: |
| Solid pixels exposed per epoch | 3,752,202 | 6,114,464 |
| Non-solid pixels exposed per epoch | 405,176 | 2,008,545 |
| Non-solid share of style-labeled pixels | 9.75% | 24.73% |
| Validation weak IoU | 96.43% | 97.06% |
| Validation solid recall | 99.28% | 99.15% |
| Validation non-solid recall | 98.02% | 99.52% |

We also applied flips, 90-degree rotations and small brightness/contrast changes to training images. We used the same spatial transformations on the masks to keep them aligned. Validation and test were not augmented.

The main improvement we wanted was non-solid recall, which increased by about 1.50 percentage points. Solid recall dropped slightly, but overall IoU improved. We changed sampling and augmentation together, so we cannot say which one caused the improvement on its own. Fine-tuning was skipped (`FINE_TUNE=False`), so six CNN experiments were run in total.

### Overfitting

The balanced model's training and validation loss both generally decreased, and the IoU curves stayed close. At epoch 14 the training IoU was 96.20% and the validation weak IoU was 97.06%. The validation IoU stopped improving after that, and early stopping ended training at epoch 18. There is no strong sign of classical overfitting from these curves alone. However, this does not mean the model generalizes to OPEN100.

### Final validation and test results

We selected `balanced_final` before evaluating the test set. Its validation weak IoU was 34.01 percentage points higher than OpenCV. The selection is provisional because independent manual validation masks were not available.

| Metric | Validation | OPEN100 test |
| --- | ---: | ---: |
| Foreground IoU | 97.06% | 33.02% |
| Dice | 98.51% | 49.64% |
| Precision | 97.84% | 65.50% |
| Recall | 99.19% | 39.97% |
| Pixel accuracy | 99.97% | 99.29% |
| Solid recall | 99.15% | 39.97% |
| Non-solid recall | 99.52% | N/A |

These scores are agreement with the approximate masks, not independent segmentation accuracy. The test contains 216,425 positive solid pixels and no labeled non-solid pixels in the sampled tiles, so we cannot measure non-solid test recall. We exported 24 test images for manual labeling, but no completed manual test masks were available.

The most important finding is the drop of about 64.04 percentage points in IoU from validation to test. The model misses many reference lines and sometimes detects parts of symbols or text on OPEN100. Pixel accuracy still looks high because most pixels are background. Differences in drawing style, image contrast and mask quality could be part of the problem, but we need to investigate before deciding the cause.

### Graph connectivity

Since TAKWEEN needs to understand which symbols are connected, we also tested a simple straight-path diagnostic using the original node locations. We proposed co-visible node pairs, then checked support in the predicted lines. Reference edges were used for scoring, not for proposing pairs.

| Metric | Result |
| --- | ---: |
| Conditional edge precision | 77.83% |
| Conditional edge recall | 10.38% |
| Conditional edge F1 | 18.31% |
| Co-visible reference edges | 1,725 |
| Eligible reference edges | 4,540 |
| Reference edge coverage | 38.00% |
| True positives / false positives / false negatives | 179 / 51 / 1,546 |

Even with the node locations provided, we missed most of the connections in the evaluated sample. This is not a full graph reconstruction test and does not measure end-to-end symbol detection. The full-sheet prediction on `p&id_test2.webp` also shows fragmented lines. It is an unverified example with no independent mask.

## Comparing with OG

The two runs use different training, validation and testing drawings. The OG model was a fine-tuned ResNet50-U-Net, while the new split selected a balanced U-Net without fine-tuning. The new split also holds out the entire OPEN100 subset. The results should not be treated as a controlled comparison on identical unseen drawings.

For context, the saved OG CNN notebook reported 97.18% validation weak IoU and 97.26% test weak IoU, compared with 97.06% and 33.02% for this run. The new split reveals a much harder held-out evaluation; it does not establish that one architecture is universally better. A fair model comparison needs a shared independent test set excluded from both training runs and consistent preparation and training settings.

## How to run

1. Keep `splits.json` next to the notebooks. Use a SageMaker environment with KaggleHub, NetworkX, Pandas, NumPy, Pillow, Matplotlib, OpenCV and TensorFlow/Keras installed. The run used TensorFlow 2.21.0 on an NVIDIA L4 GPU.
2. Run `01_Load_Dataset_and_Split.ipynb`. It downloads Kaggle dataset version 1 (or uses its cache) and saves the drawing and graph tables. You need permission to access the dataset.
3. Run `02_PID2Graph_Line_Preparation.ipynb`. Inspect the masks and only approve the review gate if the weak labels are suitable for the experiment.
4. Run `03_PID2Graph_OpenCV_Baseline.ipynb` to select the OpenCV baseline.
5. Run `04_PID2Graph_Line_CNN.ipynb` to train and select the CNN, then evaluate the held-out test and connectivity diagnostic. Use a new run directory if changing the experiment; do not tune on the held-out test results.

The four notebooks in this documentation package already contain the saved outputs and insights, so there is no need to run them again to read the results. To rerun, the original Kaggle dataset and generated data must be available in the environment. Some saved manifests contain SageMaker paths; regenerate or adjust them if moving to another machine.

## Results and saved model

The original `TAKWEEN_Friend_Split_Complete.tar.gz` contains the generated folders and trained models. We kept it separate from this small notebook/README package.

```text
Line_EDA_New_Split/                 # drawings, nodes, edge geometry and split
Line_Data_New_Split/                # cropped images, masks, style maps, audit
Line_OpenCV_New_Split/              # baseline results and best settings
Line_CNN_New_Split/
  muhannad_run_01/
    best_line_cnn.keras             # selected balanced U-Net
    selection_locked.json          # selection and preprocessing settings
    validation_experiments.csv
    weak_test_metrics.json
    cnn_weak_test_metrics.json
    TAKWEEN_line_final_results.zip  # selected model and experiment outputs
splits.json
```

To load the selected model after extracting the original results archive:

```python
import tensorflow as tf

model=tf.keras.models.load_model('Line_CNN_New_Split/muhannad_run_01/best_line_cnn.keras',compile=False)
```

The model takes a batch of grayscale 256 x 256 x 1 tiles normalized by 255 and returns line probabilities. We use a threshold of 0.5 to create binary line masks. The notebook also has a full-drawing prediction function using overlapping tiles with stride 192, averaging the overlapping probabilities. The save/reload prediction check passed in the original run.

## Conclusion

We improved validation results by balancing the training tiles and adding augmentation to U-Net. But the OPEN100 test results showed that the model still has a serious problem with unseen drawings. We cannot rely on the high validation IoU or pixel accuracy alone, especially when the masks are approximate.

What we need to work on next is to check the weak masks and drawing differences, label an independent set of real line masks, improve generalization without tuning on the held-out test and evaluate graph connectivity more thoroughly. Only then can we use the extracted lines reliably to connect the symbols in TAKWEEN. The current model predicts line vs background; it does not classify line styles, verify engineering connections or assess physical risk by itself.
