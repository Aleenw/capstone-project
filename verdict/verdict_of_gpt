# TAKWEEN - Line Detection Model Comparison

## 1. Experimental Methodology

Both models were tested on one identical OPEN100 drawing, with the exact same 32 tiles and segmentation masks. This gives us a more meaningful direct comparison.

Following our agreed simplified workflow:

| Experiment | OG | Friend's Split |
|---|:---:|:---:|
| OpenCV | ✅ | ✅ |
| VGG16 | ✅ | ✅ |
| ResNet50 | ✅ | ✅ |
| U-Net | ✅ | ✅ |
| VGG16-U-Net | ✅ | ✅ |
| ResNet50-U-Net | ✅ | ✅ |
| Best architecture + balancing + augmentation | ✅ | ✅ |
| Fine-tuning | ✅ | ❌ |

Random search, additional balancing ratios, Dropout and L2 are excluded from this comparison.

Although OG contains two completed random search trials, neither improved on the winning architecture. Therefore, we do not need to repeat those experiments.

---

## 2. Dataset Comparison

| Dataset | OG | Friend's Split |
|---|---:|---:|
| Training drawings | 606 | 675 |
| Validation drawings | 79 | 75 |
| Testing drawings | 77 | 12 |
| Total drawings | 762 | 762 |
| Prepared training tiles | 21,005 | 23,466 |
| Validation tiles | 2,528 | 2,400 |
| Testing tiles | 2,464 | 384 |
| Training tiles per epoch | 7,272 | 8,100 |

### OPEN100 Distribution

| Partition | OG | Friend's Split |
|---|---:|---:|
| Training | 8 | 0 |
| Validation | 3 | 0 |
| Testing | 1 | 12 |
| Total | 12 | 12 |

### Insights

- Both experiments use the same 762 drawings but with different dataset partitions.
- The friend's split has more training drawings but fewer testing drawings.
- OG had exposure to OPEN100 during training and validation.
- The friend's model had no exposure to OPEN100 during training or validation.
- The friend's split provides a more challenging cross-domain generalization test.

This is an important difference that we need to consider when comparing the final results.

---

## 3. Baseline Architecture Comparison

### Validation IoU

| Model | OG | Friend's Split |
|---|---:|---:|
| OpenCV | 61.80% | **63.05%** |
| VGG16 | 0.0005% | 0.00% |
| ResNet50 | 88.23% | **88.38%** |
| U-Net | 91.76% | **96.43%** |
| VGG16-U-Net | 93.95% | **95.56%** |
| ResNet50-U-Net | 95.00% | **95.56%** |

### Insights

- U-Net architectures consistently outperform the corresponding models without U-Net skip connections.
- VGG16 without skip connections failed in both experiments.
- The friend's split achieved better validation results across nearly all baseline architectures.
- U-Net showed the largest improvement, approximately 4.66 percentage points.
- Skip connections help preserve the spatial details needed for detecting thin lines.

The winning baseline architecture for OG was ResNet50-U-Net, while the winning architecture for the friend's split was U-Net.

---

## 4. Balancing and Augmentation

To make the comparison fairer, we first compare the models before fine-tuning.

| Metric | OG - ResNet50-U-Net | Friend - U-Net |
|---|---:|---:|
| Baseline IoU | 95.00% | **96.43%** |
| Balanced IoU | 96.11% | **97.06%** |
| Improvement | **+1.11 pp** | +0.63 pp |
| Balanced Dice | 98.02% | **98.51%** |
| Balanced precision | **97.85%** | 97.84% |
| Balanced recall | 98.19% | **99.19%** |
| Balanced non-solid recall | 98.45% | **99.52%** |

### Insights

- Both models improved after applying balancing and augmentation.
- OG achieved a larger improvement compared to its baseline.
- The friend's U-Net achieved better overall validation IoU before fine-tuning.
- Both models achieved high non-solid recall, which is important since non-solid lines are less represented in the dataset.
- The friend's model achieved higher recall, while their precision was almost identical.

Since balancing and augmentation were applied together, we cannot determine how much each technique contributed individually.

---

## 5. Final Model Comparison

| Metric | OG - Fine-tuned ResNet50-U-Net | Friend - Balanced U-Net |
|---|---:|---:|
| Training IoU | **97.73%** | 96.20% |
| Validation IoU | **97.18%** | 97.06% |
| Test IoU | **97.26%** | 33.02% |
| Test Dice | **98.61%** | 49.64% |
| Test precision | **98.34%** | 65.50% |
| Test recall | **98.89%** | 39.97% |
| Test pixel accuracy | **99.98%** | 99.29% |
| Test solid recall | **98.85%** | 39.97% |
| Test non-solid recall | 99.34% | N/A |

### Insights

- Both models achieved similar validation IoU, with a difference of only 0.12 percentage points.
- OG maintained consistent performance across its training, validation and testing sets.
- The friend's model achieved high validation IoU but experienced a significant decrease when tested on OPEN100.
- Despite achieving 99.29% pixel accuracy, the friend's model achieved only 33.02% IoU.
- Pixel accuracy is not a reliable primary metric for our problem because most pixels belong to the background.
- Non-solid recall was unavailable for the friend's testing set because it contained no annotated non-solid foreground pixels.

However, comparing 97.26% against 33.02% without considering the different testing datasets would be misleading.

### Overfitting and Generalization

| Metric | OG | Friend's Split |
|---|---:|---:|
| Training IoU | 97.73% | 96.20% |
| Validation IoU | 97.18% | 97.06% |
| Testing IoU | 97.26% | 33.02% |
| Training-validation gap | 0.55 pp | -0.86 pp |
| Validation-testing drop | -0.08 pp | 64.04 pp |

Neither selected model shows strong evidence of classical overfitting based on the training and validation results.

However, the friend's model has a significant generalization problem when tested on OPEN100.

This is consistent with domain shift, where the testing dataset differs from the datasets used during training.

Possible reasons include:

- Differences in drawing complexity.
- Differences in line thickness.
- Differences in image resolution.
- Differences in drawing conventions.
- Differences in symbol appearance.
- Differences in approximate mask quality.

These possible causes require further investigation.

Adding Dropout or L2 regularization would not necessarily solve this problem.

---

## 6. Reevaluating OG by Dataset Source

OG's testing IoU was recalculated using the saved true positive (TP), false positive (FP) and false negative (FN) counts for each dataset source.

The IoU was calculated using:

$$
IoU = \frac{TP}{TP + FP + FN}
$$

| Test Dataset | Drawings | Tiles | OG Test IoU |
|---|---:|---:|---:|
| PID2Graph Synthetic | 24 | 768 | 98.56% |
| Dataset PID | 52 | 1,664 | 97.39% |
| OPEN100 | 1 | 32 | 72.41% |
| Overall | 77 | 2,464 | 97.26% |

### Insights

- OG performs very well on PID2Graph Synthetic and Dataset PID.
- OG also experiences a decrease in performance when tested on OPEN100.
- The overall testing IoU of 97.26% is dominated by the other two dataset sources.
- The generalization problem is not exclusive to the friend's model.

This shows why it is important to evaluate the model on each dataset source separately rather than relying only on the overall testing score.

---

## 7. Direct Comparison on the Same Drawing

Both models were tested on the following drawing:

```text
PID2Graph/Complete/PID2Graph OPEN100/4.graphml
```

To ensure that the comparison was performed on the same samples, we verified that:

- The drawing was excluded from training and validation in both experiments.
- All 32 tile coordinates match exactly.
- All 32 reference segmentation mask files have identical SHA-256 hashes.
- Both evaluations use the same number of annotated foreground pixels.

### Results on Identical Test Samples

| Metric | OG | Friend's Split |
|---|---:|---:|
| Test tiles | 32 | 32 |
| Reference line pixels | 23,827 | 23,827 |
| True positives | **17,617** | 6,125 |
| False positives | **503** | 3,157 |
| False negatives | **6,210** | 17,702 |
| IoU | **72.41%** | 22.70% |
| Precision | **97.22%** | 65.99% |
| Recall | **73.94%** | 25.71% |

### Insights

- OG correctly detected more line pixels.
- OG produced fewer false-positive line pixels.
- OG missed fewer annotated line pixels.
- OG achieved higher IoU, precision and recall.
- OG outperformed the friend's model by 49.71 percentage points in IoU.

This comparison is more meaningful because both models were evaluated on identical test samples and reference masks.

However, OG had exposure to other OPEN100 drawings during development and underwent fine-tuning.

Therefore, we cannot conclude that the difference in performance is caused only by the model architecture.

We can only conclude that OG performed better on this particular shared test drawing.

---

## 8. Graph Connectivity

The objective of TAKWEEN is not only to detect lines but also to understand which engineering components are connected.

| Metric | OG | Friend's Split |
|---|---:|---:|
| Conditional edge precision | **93.72%** | 77.83% |
| Conditional edge recall | **33.49%** | 10.38% |
| Conditional edge F1 | **49.34%** | 18.31% |
| Reference edge coverage | 5.10% | **38.00%** |

### Insights

- OG achieved better conditional edge precision, recall and F1.
- The friend's experiment covered a larger proportion of the reference edges.
- Both models have relatively low conditional edge recall.
- High pixel segmentation IoU does not necessarily result in accurate graph connectivity.
- The difference in reference edge coverage should be considered when comparing the connectivity metrics.

Although OG achieved 97.26% overall testing IoU, its conditional edge F1 was only 49.34%.

This shows that detecting line pixels and reconstructing engineering connections are two different problems.

We still need to improve graph reconstruction before we can reliably use the extracted connections for engineering knowledge and risk assessment.

---

## 9. What Is Missing From the Friend's Notebook?

After reviewing the notebook, we found that the existing fine-tuning process excludes U-Net.

```python
pretrained_results=[r for r in results
                    if r['config']['architecture']!='UNet'
                    and r['name']!='fine_tuning']
```

This is because our U-Net was trained from scratch and does not contain a frozen pretrained encoder to unfreeze.

Simply changing:

```python
FINE_TUNE=False
```

To:

```python
FINE_TUNE=True
```

Would fine-tune the best eligible pretrained architecture, which in this run is VGG16-U-Net, rather than the winning U-Net.

We can continue training U-Net using a lower learning rate, but this is different from unfreezing a pretrained encoder.

### Revised Experimental Plan

| Experiment | Action |
|---|---|
| Existing five baseline architectures | Keep |
| Existing balanced U-Net | Keep |
| Balanced ResNet50-U-Net | Train |
| Fine-tuned ResNet50-U-Net | Train |
| U-Net continuation at a lower learning rate | Optional |
| Random Search | Skip |
| Additional balancing ratios | Skip |
| Dropout experiments | Skip |
| L2 experiments | Skip |
| EDA and preparation | Reuse |
| OpenCV | Reuse |

Only two additional model training stages are necessary to match OG's final architecture and optimization stages.

The U-Net continuation experiment is optional.

We can then compare both architectures using the friend's dataset split and validation-based model selection.

Since the OPEN100 testing results have already been examined, these additional experiments should be treated as follow-up experiments rather than a completely blind test.

---

## 10. Final Verdict

| Category | Winner |
|---|---|
| Best baseline validation performance | Friend's Split |
| Best balanced validation performance | Friend's Split |
| Best final validation performance | OG |
| Best reported overall testing performance | OG |
| Best performance on identical test tiles | OG |
| Stronger cross-domain evaluation protocol | Friend's Split |
| Best reported conditional graph connectivity metrics | OG |

### Selected Model

**Fine-tuned ResNet50-U-Net (OG)**

### Reasons for Selection

- Achieved 97.18% validation IoU.
- Achieved 97.26% overall testing IoU.
- Achieved 98.61% testing Dice.
- Achieved 98.34% testing precision.
- Achieved 98.89% testing recall.
- Achieved 99.34% non-solid line recall.
- Showed a small training-validation performance gap.
- Outperformed the friend's U-Net on identical OPEN100 test tiles.
- Achieved better reported conditional graph connectivity metrics.

---

## 11. Limitations

Although OG achieved better reported results, there are several limitations that we need to consider:

1. Both experiments use different dataset partitions.

2. OG had exposure to other OPEN100 drawings during training and validation.

3. Fine-tuning was performed on OG but not on the friend's model.

4. Both experiments use approximate segmentation masks rather than independently annotated pixel-level masks.

5. The direct comparison was performed on only one shared drawing, which is not enough to establish overall model superiority.

6. The graph connectivity evaluations have different reference edge coverage.

7. The model performs binary line segmentation. It does not directly classify the engineering type of each detected line.

8. Accurate line segmentation alone does not guarantee accurate graph reconstruction or engineering risk assessment.

---

## 12. Next Steps

- Apply balancing and augmentation to ResNet50-U-Net using the friend's split.
- Fine-tune the balanced ResNet50-U-Net.
- Compare the models using the same dataset partition.
- Investigate the reasons behind the decrease in performance on OPEN100.
- Validate predictions using manually annotated segmentation masks.
- Improve the graph connectivity reconstruction.
- Classify the detected engineering line types.
- Integrate line detection with symbol detection.
- Investigate engineering knowledge integration and risk assessment after establishing reliable connectivity.

---

## 13. Conclusion

The purpose of these experiments was to find the most suitable model for detecting solid and non-solid lines in P&ID drawings and to understand how different dataset partitions affect model performance.

Both experiments showed that U-Net-based architectures perform better than the other tested CNN architectures for our line segmentation problem.

Balancing and augmentation improved the validation performance of both experiments, while fine-tuning further improved the performance of OG's ResNet50-U-Net.

Although the friend's U-Net achieved a slightly better validation IoU before fine-tuning, it experienced a significant decrease in performance when tested on OPEN100.

After evaluating OG separately on each dataset source, we found that OG also experiences a decrease in performance on OPEN100.

However, when comparing both models on the same 32 tiles and identical segmentation masks, OG achieved an IoU of 72.41%, while the friend's model achieved 22.70%.

Based on the available results, we selected the fine-tuned ResNet50-U-Net as our current leading model for TAKWEEN.

The friend's split will remain important because it allows us to investigate how well our models generalize to drawings from an unseen dataset source.

Finally, although we achieved promising pixel segmentation results, there is still room for improvement in cross-domain generalization and graph connectivity.

Our objective is not only to detect lines but also to understand the connections between engineering components, which could eventually support engineering knowledge integration, modification impact analysis and risk assessment.

```text
Visual Recognition
        |
        v
Connectivity Understanding
        |
        v
Engineering Knowledge
        |
        v
Risk Assessment
```

The current results support the visual recognition stage, while the remaining stages require further development and validation.
