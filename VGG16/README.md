# TAKWEEN — VGG16 P&ID Symbol Classification

## Model Overview

This model is part of the computer vision component of TAKWEEN. It uses transfer learning with VGG16 pretrained on ImageNet to classify individual symbols in Piping and Instrumentation Diagrams (P&IDs) from the PID2Graph dataset.

The model takes a cropped region of a P&ID as input and predicts the probability of each of 10 classes: arrow, background, connector, crossing, general, inlet/outlet, instrumentation, pump, tank and valve.

Its purpose is to support automated identification of engineering components for later stages of TAKWEEN, including diagram interpretation and graph-based analysis. The model performs symbol classification only; it does not locate symbols in full drawings, read text, determine connectivity or assess engineering risks independently.

## Notebook Workflow — How the Model Was Developed

The notebook follows a complete computer vision workflow, from the cleaned EDA outputs to the selection and evaluation of the final model.

### 1. Dataset preparation and EDA

- Loaded the deduplicated PID2Graph graph and node annotation tables produced during the previous EDA stage.
- Used complete P&ID drawings only, excluding patched drawings from this CNN experiment.
- Filtered invalid bounding-box and label annotations, retaining 264,697 valid crop candidates from 265,198 complete-drawing nodes (501 excluded).
- Reviewed class distributions and kept the original graph topology unchanged.

### 2. Drawing-level splitting and class balancing

- Reused the existing drawing-level train/validation/test split with seed 42.
- Identified that the original validation set contained no inlet/outlet samples. Moved three complete training drawings into validation to ensure all ten classes were represented. The original test drawing set remained unchanged.
- Undersampled majority classes and oversampled minority classes only in training, targeting 5,872 samples per class. Validation and test retained their natural class distributions.

| Partition | Complete drawings | Symbol samples | Unique crop references |
|---|---:|---:|---:|
| Training (balanced) | 606 | 58,720 | 33,321 |
| Validation | 79 | 26,983 | 26,983 |
| Testing | 77 | 27,048 | 27,048 |

Oversampling repeats existing training crops; it does not create new independent images.

### 3. Image extraction and preprocessing

- Used the GraphML bounding boxes to extract individual component crops from the original P&ID images.
- Included a context margin of 10% of the larger box dimension (at least 4 pixels), clipped to the image boundaries.
- Preserved the crop aspect ratio with white padding and bilinear resizing to 224 × 224 RGB pixels.
- Visually inspected examples of the ten classes.
- Applied VGG16 ImageNet preprocessing (RGB to BGR and subtraction of the fixed ImageNet channel means, without dividing by 255).
- Encoded class labels as one-hot vectors and built batched TensorFlow data pipelines, shuffling only the training dataset.

### 4. Baseline and transfer learning

- Loaded VGG16 with ImageNet weights, removed its original classification head and froze the convolutional backbone.
- Added Global Average Pooling and a custom dense classification head with a ten-class softmax output.
- Trained the baseline with Adam and categorical cross-entropy, monitoring accuracy, loss and macro-F1.
- Used EarlyStopping and ModelCheckpoint in the experiments to retain the best validation macro-F1 checkpoint (patience: 4 epochs).

### 5. Hyperparameter optimization and generalization experiments

Ran ten reproducible Random Search trials using `ParameterSampler`. The search covered:

| Parameter | Search values |
|---|---|
| Learning rate | 0.00001, 0.0001, 0.0003, 0.001 |
| Dense layers | 1, 2, 3 |
| Neurons per layer | 64, 128, 256, 512 |
| Batch size | 16, 32, 64 |
| Maximum epochs | 20, 30, 50 |
| Dropout | 0, 0.2, 0.3, 0.4, 0.5 |

After Random Search, five additional experiments tested dropout, L2 regularization, batch normalization, learning-rate scheduling (`ReduceLROnPlateau`) and fine-tuning VGG16's fifth convolutional block. All experiments used the same drawing partitions. The baseline and ten random trials plus these five experiments made 16 runs in total.

### 6. Compare experiments and select the winner

The notebook compared learning curves and ranked all experiments by validation macro-F1, using validation accuracy as a tie-breaker. Macro-F1 gives each class equal weight, which is useful because the validation and test datasets are imbalanced.

| Experiment | Validation macro-F1 |
|---|---:|
| Random Search Trial 7 (winner) | **99.021%** |
| Fine-tuning | 99.007% |
| Random Search Trial 10 | 98.998% |
| Batch normalization | 98.990% |
| Dropout comparison | 98.893% |
| Learning-rate scheduling | 98.677% |
| L2 regularization | 98.267% |
| Baseline | 98.014% |

The winning configuration improved validation macro-F1 by approximately 1.007 percentage points over the baseline. This comparison does not establish the independent effect of any single hyperparameter, and the small differences between the leading models are not evidence of statistical significance.

### 7. Final evaluation and export

- Evaluated only the validation-selected model on the held-out test set of 27,048 symbol crops.
- Generated a classification report, confusion matrices, saved predictions and training/validation learning curves.
- Compared training, validation and testing metrics and discussed signs of overfitting and generalization limitations.
- Exported the winning Keras model, class mapping, preprocessing configuration, experiment histories and evaluation results. The recovered notebook also includes results-only review cells so the saved results can be inspected without retraining.

## Selected Model

**Random Search Trial 7 (`random_07`)** was selected because it achieved the highest validation macro-F1 score (**99.021%**) among 16 experiments. Model selection was based on validation performance, not test performance.

### Winning Hyperparameters

| Hyperparameter | Selected configuration |
|---|---|
| Architecture | VGG16 + Global Average Pooling |
| Pretrained weights | ImageNet |
| Input size | 224 × 224 × 3 (RGB) |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Hidden dense layers | 3 |
| Neurons per hidden layer | 256 |
| Hidden activation | ReLU |
| Output activation | Softmax (10 classes) |
| Batch size | 32 |
| Dropout | 0 |
| L2 regularization | 0 |
| Batch normalization | No |
| Fine-tuning | No (frozen VGG16 backbone) |
| Maximum epochs | 50 |
| Best epoch | 19 |
| Early stopping epoch | 23 |

## Model Performance

| Metric | Training | Validation | Testing |
|---|---:|---:|---:|
| Accuracy | 99.920% | 98.792% | **98.869%** |
| Macro-F1 | 99.920% | 99.021% | **99.109%** |
| Loss | 0.002354 | 0.062011 | 0.056848 |

### Additional Test Results

| Metric | Result |
|---|---:|
| Macro precision | 98.632% |
| Macro recall | 99.620% |
| Weighted F1 | 98.869% |
| Total test samples | 27,048 |
| Correct predictions | 26,742 |
| Incorrect predictions | 306 |

## Results and Discussion

The final model achieved strong classification performance on the held-out PID2Graph test drawings. A difference between training and validation performance indicates mild overfitting. Early stopping helped limit this issue by retaining the best checkpoint from epoch 19 and stopping training at epoch 23.

Additional experiments evaluated dropout, L2 regularization, batch normalization, learning-rate scheduling and fine-tuning. None surpassed Random Search Trial 7 in validation macro-F1, so these techniques were not retained in the final model.

## Limitations and Future Work

### Data leakage prevention and verification

The original notebook already implemented the following safeguards:

- Split by complete drawing, rather than randomly splitting individual symbol crops.
- Used previously deduplicated GraphML annotations and asserted that GraphML hashes and image paths did not appear in multiple partitions.
- Restricted oversampling to the training set and asserted that training drawing IDs did not overlap validation or test drawing IDs.
- Selected the final model using validation performance and evaluated it on the unchanged test drawing set.

Reviewing the saved crop manifests also confirmed zero cross-partition overlap in drawing IDs, GraphML hashes, image paths and crop paths. These checks provide evidence against direct sample overlap at the annotation/path level, but they do not compare the actual image pixels.

The strong test score demonstrates performance on the held-out PID2Graph partition; it does **not** prove the absence of data leakage. Exact image-content hashing, perceptual similarity checks and drawing-template/family independence audits were not performed. Different files can contain identical or near-identical drawings, even when their paths or annotation hashes differ. Conversely, visually similar standardized symbols are not automatically evidence of leakage.

### Remaining limitations

- Mild signs of overfitting remain; early stopping helps control them but cannot prevent data leakage.
- Inlet/outlet test performance is based on only eight samples from one drawing, so its generalizability is uncertain.
- This is crop-level classification using ground-truth bounding boxes, not full-drawing object detection.
- Further evaluation on independent industrial P&IDs is needed to assess real-world generalization.

The model can be integrated with symbol detection, OCR and graph-based analysis in later stages of TAKWEEN.

## Repository Files

| File | Description |
|---|---|
| `best_vgg16.keras` | Trained winning model, ready for inference without retraining |
| `TAKWEEN_VGG16_Recovered_Results.ipynb` | Experiment notebook with training and evaluation results |
| `VGG16_final_results.zip` | Evaluation metrics, plots, training histories, class mapping, model configuration and saved model |

For inference, use the same preprocessing as training: crop the symbol with its context margin (10% of the larger bounding-box dimension, at least 4 pixels), pad and resize to 224 × 224 in RGB with white padding, and apply `tf.keras.applications.vgg16.preprocess_input` to float32 pixel values in the 0–255 range. The output indices follow `class_mapping.json` inside the results ZIP.
