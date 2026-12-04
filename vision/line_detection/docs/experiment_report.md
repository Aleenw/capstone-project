# TAKWEEN - P&ID line detection

## What are we trying to do?

In TAKWEEN we are trying to understand P&ID drawings. Detecting the symbols tells us what components are in the drawing, but it does not tell us how they are connected. This part of the project is for detecting the solid and non-solid lines so that we can later connect the symbols and build the graph.

We treated this as binary image segmentation, meaning the model predicts line or non-line for each pixel. It does not classify the type of the line yet.

## 1. Line EDA

Notebook: `01_line_eda.ipynb`

We used the cleaned PID2Graph data and the same drawing split used for our VGG16 symbol classification experiment. The reason for doing this is to keep the line and symbol experiments consistent.

| Split | Drawings |
|---|---:|
| Train | 606 |
| Validation | 79 |
| Test | 77 |
| Total | 762 |

We checked the bounding boxes and used the center of the nodes to find the endpoints of each edge. There were 265,198 nodes and 290,358 edges in the complete drawings. We also checked that each drawing belongs to only one split.

The usable training edges consisted of 219,151 solid and 11,947 non-solid edges. So we have an imbalance of around 18.34:1. Instead of removing lines and losing information from the original graphs, we decided to increase the exposure of non-solid lines when training the model.

We also found that most edges were axis aligned, which gave us a reason to try traditional image processing before training the CNN.

Output: `Line_EDA/`

## 2. Preparing the images and masks

Notebook: `02_line_preparation.ipynb`

The dataset gives us the endpoints and line styles, but it does not give us the exact pixels that make up the line. This is why we had to create our own approximate masks.

We did this by checking for visible ink along the straight connection between two nodes. We used a lower support threshold for non-solid lines since they have gaps. We also adjusted the ink threshold based on the background of each drawing because not all of the images have the same background color.

The masks contain:
- 0 = background / non-line
- 1 = likely line
- 255 = unknown (changed to -1 when loading the masks into TensorFlow)

The unknown pixels are ignored during training and evaluation. We did this because we did not want to teach the model that uncertain ink is definitely a line or definitely background. We excluded equipment box interiors from the line foreground as well.

We divided the original drawings into 256 x 256 tiles without resizing the full image. Resizing a large P&ID could make thin lines and small gaps disappear. We also saved the tiles to disk rather than loading everything into RAM.

| Split | Prepared tiles |
|---|---:|
| Train | 21,005 |
| Validation | 2,528 |
| Test | 2,464 |

Only training had additional tiles sampled near solid and non-solid edges. Validation and test tiles were sampled uniformly. We checked the exact full-image hashes and found no duplicates across splits, but near-duplicates were not checked.

One thing we noticed was that only around 53.63% of the solid training edges were accepted. After investigating this, we found that 101,608 solid edges did not have a calculated support value. Out of the 117,563 solid edges that could actually be evaluated, 117,537 were accepted. Lowering the support threshold would not solve the missing support issue.

We inspected the overlays and kept the approximate masks. This does not mean the masks are perfect. Manual validation and test images were exported for labeling later.

Output: `Line_Data/`

## 3. OpenCV baseline

Notebook: `03_opencv_baseline.ipynb`

Before using deep learning, we wanted to check how far we could get using traditional computer vision. We tried thresholding, morphological opening, Hough lines and a combination of morphology and Hough.

The best method was morphology with a threshold of 180 and a kernel length of 24. It achieved a validation IoU of 61.80%.

From the predictions we could see that OpenCV was able to detect long straight lines, but it sometimes picked up parts of symbols and text, and missed some of the short dashed lines. This is why we moved on to the CNN and compared both approaches on the same validation masks.

Output: `Line_OpenCV/`

## 4. CNN models

Notebook: `04_line_cnn.ipynb`

We started with five baseline architectures to see which model was most suitable for line segmentation. We used IoU as the main metric instead of accuracy because most pixels in a P&ID are background. A model predicting mostly background could have a high accuracy without actually detecting the lines.

| Model | Validation IoU |
|---|---:|
| VGG16 (shallow decoder) | 0.0005% |
| ResNet50 (shallow decoder) | 88.23% |
| U-Net | 91.76% |
| VGG16-U-Net | 93.95% |
| ResNet50-U-Net | 95.00% |

ResNet50-U-Net gave us the highest baseline score. We used masked binary cross-entropy with Dice loss to learn the foreground while ignoring the unknown pixels. We also used Adam, early stopping and model checkpointing.

We initially tried random search. The two completed trials shown in the saved results did not beat the best baseline. We removed the extra search and regularization experiments from the main notebook since we did not see a need for them. The old completed trial results are still visible in the saved outputs and archive. There is also a partial random_03 run in the archive, which was not included in the final comparison.

### Balancing and augmentation

We compared the amount of solid and non-solid pixels that would be seen using uniform, 5:1, 2:1 and 1:1 sampling.

| Sampling | Non-solid pixel share |
|---|---:|
| Uniform | 9.10% |
| 5:1 | 10.35% |
| 2:1 | 16.68% |
| 1:1 | 24.03% |

Each strategy uses the same budget of 7,272 unique training tiles per epoch. In the 1:1 strategy we kept 3,636 uniform tiles and used 1,818 solid and 1,818 non-solid targeted tiles. The ratio is for the targeted tiles, not for the pixel counts.

We trained the 1:1 model with augmentation rather than training a model for every ratio. The validation IoU increased from 95.00% to 96.11%. Non-solid recall went from 98.04% to 98.45%. The baseline was already doing well on non-solid pixels, so the imbalance was not a major problem against these weak masks. We cannot separate the effect of balancing from augmentation because they were applied together.

### Fine-tuning

We fine-tuned the best model at a lower learning rate of 0.00001. For this model we unfroze the conv3 block of the ResNet50 encoder while keeping its batch normalization layers frozen.

The model improved to 97.18% validation IoU. There were slight signs of overfitting after epoch 11, where training loss kept decreasing but validation loss started to fluctuate. Early stopping stopped the run at epoch 15 and we kept the weights from epoch 11. We did not see a reason to add extra Dropout or L2 experiments.

## 5. Final results

The final model is the fine-tuned ResNet50-U-Net.

| Metric | Result |
|---|---:|
| Training IoU at best epoch | 97.73% |
| Validation IoU | 97.18% |
| Test IoU | 97.26% |
| Test Dice | 98.61% |
| Test precision | 98.34% |
| Test recall | 98.89% |
| Test solid pixel recall | 98.85% |
| Test non-solid pixel recall | 99.34% |
| Test pixel accuracy | 99.98% |

The training and validation IoU are close to each other, and the held-out test IoU is also close. So there is no major sign of overfitting against the prepared masks. The CNN improved validation IoU by around 35.39 percentage points compared to OpenCV.

High precision means that fewer extra pixels were predicted as lines, and high recall means that fewer of the labeled line pixels were missed. This is useful for our next step, but it does not mean we have the same accuracy for the actual connections.

All these segmentation results are based on approximate masks. We still need independent manual masks to know how accurate the model is against real line annotations.

## 6. Checking the connections

We also tried recovering graph edges using the predicted lines and the actual annotated node locations. We only tested pairs of nodes visible within the same sampled tile.

| Metric | Result |
|---|---:|
| Edge precision | 93.72% |
| Edge recall | 33.49% |
| Edge F1 | 49.34% |
| Correct connections | 507 |
| Extra connections | 34 |
| Missed connections | 1,007 |
| Reference edge coverage | 5.10% |

Out of 29,708 eligible reference edges, only 1,514 had both nodes visible together in the sampled tiles. We recovered 507 of those. So even though the pixel results were high, the graph results still need improvement. We cannot claim that 97.26% of the connections are correct. The non-solid edge recall was 100% but only 17 non-solid edges were included in this diagnostic.

For the next step we need to work on tracing the lines across tiles, handling junctions and connecting the extracted lines to the detected symbols. We would then need line-type classification and engineering information to understand what the connections actually mean.

## 7. Where the results are saved

```text
Line_EDA/                        # Drawing split, nodes and edge geometry
Line_Data/                       # Images, masks, style masks and tile manifests
Line_OpenCV/                     # OpenCV results and best configuration
Line_CNN_results/balance_run_01/ # CNN checkpoints, training history and final results
```

The final model:

```text
Line_CNN_results/balance_run_01/best_line_cnn.keras
```

The model was saved and reloaded successfully in the notebook. We also saved `selection_locked.json` with the model settings, and `TAKWEEN_line_final_results.zip` with the selected model and results.

To use the final model for inference:

```python
import tensorflow as tf

model=tf.keras.models.load_model("Line_CNN_results/balance_run_01/best_line_cnn.keras",compile=False)
```

The model takes grayscale 256 x 256 x 1 images normalized by dividing by 255. It returns a probability mask, using a threshold of 0.5 for the binary prediction. Notebook 04 also includes a function to predict a complete P&ID using overlapping tiles. We have not tested that function on a new drawing yet.

## 8. How to run the notebooks

Run the notebooks in order (01 to 04) if preparing everything again. We used Pandas, NumPy, Matplotlib, Pillow, OpenCV and TensorFlow/Keras on SageMaker.

For a fresh preparation run, notebook 01 needs `PID2Graph_balanced_results.zip` and `VGG16_final_results.zip`. Notebook 02 needs `PID2Graph_Preprocessed.zip`, `PID2Graph.zip` or the extracted original images in the matching folder structure. These original input archives are separate from `TAKWEEN_Line_Complete.tar.gz`.

If you already have the prepared folders and trained model from the results archive, you do not need to train everything again. Keep the same relative paths when loading the model.

## Conclusion

This part of TAKWEEN gives us a way to extract solid and non-solid lines from P&ID drawings. The CNN gave us much better segmentation results than OpenCV against our prepared masks. However, the graph evaluation shows that we still need to improve how the lines are converted into connections. Once we can reliably connect the symbols, we can start using engineering knowledge to understand the effect of changing a component in the system. We are not at the stage of verifying physical behavior or engineering risks yet.


> Packaging note: the Git-ready copy also includes the selected checkpoint at `models/best_line_cnn.keras` and snapshots of the original experiment metrics under `results/`. The original runtime folders below/above are restored from the separate full archive.
