# Action Sense: Human Action Recognition using CNN-LSTM

A computer vision project comparing a custom CNN-LSTM with a frozen MobileNetV2-LSTM for human action classification in short video clips. Includes OpenCV preprocessing, TensorFlow/Keras training and evaluation, and a Streamlit inference interface.

## Overview

The system classifies videos into 15 selected UCF101 action classes. A CNN extracts spatial features from each frame, and an LSTM models their temporal sequence. The application displays the predicted action and class probability scores.

```mermaid
flowchart LR
    A[Video clip] --> B[20 sampled RGB frames]
    B --> C[TimeDistributed CNN]
    C --> D[LSTM 64]
    D --> E[Dense and dropout]
    E --> F[15-class softmax]
```

## Dataset

Source: [UCF101](https://www.crcv.ucf.edu/data/UCF101.php). The original experiment used 1,985 clips across 15 classes, with a stratified 80/20 training/validation split (1,588 / 397), using `random_state=42`.

**Classes:** ApplyEyeMakeup, BandMarching, Basketball, Biking, BreastStroke, CricketBowling, Drumming, HorseRiding, JumpRope, PlayingGuitar, PlayingViolin, PushUps, SkyDiving, TaiChi, Typing.

The raw dataset is not included in the repository. Download the dataset from its source and place only the selected class folders under `data/raw/<ClassName>/*.avi`.

### Preprocessing

- Sample 20 evenly spaced frames per clip using OpenCV.
- Resize frames and convert BGR to RGB.
- Normalize pixels to [0, 1] for the scratch model; apply MobileNetV2 preprocessing for the pretrained model.
- Encode class names as integer labels using sorted class folders.
- Cache scratch-model inputs as NumPy arrays; extract pretrained-model inputs on demand using a Keras `Sequence` generator.
- Unreadable videos with no reported frames raise a `ValueError`; individual failed frame reads are replaced with zero-valued frames.

## Model architectures

| Component | Scratch CNN-LSTM | MobileNetV2-LSTM |
|---|---|---|
| Input | 20 × 64 × 64 × 3 | 20 × 224 × 224 × 3 |
| Spatial extractor | Three Conv2D blocks (32, 64, 128 filters), max pooling, flatten | Frozen ImageNet MobileNetV2, global average pooling |
| Temporal model | LSTM (64 units) | LSTM (64 units) |
| Classification head | Dense(64, ReLU), Dropout(0.5), softmax | Dense(64, ReLU), Dropout(0.5), softmax |
| Optimizer | Adam, learning rate 0.0001 | Adam, learning rate 0.0001 |
| Loss | Sparse categorical cross-entropy | Sparse categorical cross-entropy |
| Batch size | 8 | 8 |
| Maximum epochs | 50 | 20 |

Both models use `TimeDistributed` to share spatial extractor weights across frames and early stopping on validation loss (patience 5, restore best weights). The pretrained model also saves the best checkpoint during training. Only its LSTM and classification head are trainable.

The generator avoids materializing the entire high-resolution dataset in memory: 1,985 × 20 × 224 × 224 × 3 float32 values would require approximately 23.9 GB (22.3 GiB) for the input array alone, excluding intermediate arrays and training overhead.

## Historical experimental results

The following figures are retained from the original project training runs. They are **clip-level validation results**, not independent test-set performance. They have not been recomputed for this documentation revision.

| Metric | Scratch CNN-LSTM | MobileNetV2-LSTM |
|---|---:|---:|
| Validation accuracy | 94.71% | 99.24% |
| Best validation loss | 0.1891 | 0.0289 |
| Total parameters | 2,212,175 | 2,607,439 |
| Trainable parameters | 2,212,175 (100%) | 349,455 (13.4%) |
| Approximate CPU training time | 99 minutes | 4.3 hours |

The pretrained configuration achieved a reported 4.53 percentage-point improvement in validation accuracy while updating fewer parameters. It nevertheless took longer to train: the frozen backbone still requires forward computation, and the input resolution and data-loading strategy differ. The experiment therefore compares two complete configurations rather than isolating the causal effect of transfer learning.

### Confusion analysis

The original scratch-model evaluation reported greater confusion involving Basketball, Biking and HorseRiding, with Basketball precision of 0.82. The pretrained evaluation reported fewer errors, including confusion between TaiChi and JumpRope. PlayingGuitar and PlayingViolin were comparatively well distinguished in the original runs.

These observations are descriptive and subject to the validation limitations below. The evaluation scripts generate per-class precision, recall and F1 reports and save confusion matrices locally to `models/confusion_matrix.png` and `models/confusion_matrix_pretrained.png`.

### Evaluation validity and leakage risk

Both training scripts use random, class-stratified clip-level splits. UCF101 contains groups of related clips that can share recording conditions, backgrounds or subjects. The current implementation does not enforce group separation, so related clips may occur in both training and validation partitions. The extent of overlap has not been measured.

Consequently, the reported accuracies may be optimistic estimates of performance on genuinely unseen video groups. The validation partition is also used for early stopping and checkpoint selection; no independent held-out test set is evaluated. The results should not be interpreted as benchmark performance on the official UCF101 splits or as evidence of real-world generalization.

A more rigorous future evaluation would use the official UCF101 splits or group-aware partitioning by action class and video-group identifier, verify disjoint groups, and reserve an independent test partition. This has not been implemented.

## Streamlit application

- Upload AVI or MP4 clips and preview the video.
- Select either the scratch CNN-LSTM or the pretrained MobileNetV2-LSTM.
- Apply the corresponding frame size and preprocessing.
- Display the predicted action, top-class confidence and ranked class scores.
- Flag predictions below 75% confidence as **Uncertain**.

The confidence score is the maximum softmax output, not a calibrated probability of correctness. The 75% threshold is a heuristic and does not provide reliable out-of-distribution detection. High-confidence predictions can still be wrong.

The application is a local demonstration, not a hosted or production inference service.

## Repository structure

```text
Action-Sense/
├── .gitignore
├── README.md
├── app.py                    # Streamlit interface
├── dataset.py                # Scratch-model dataset preparation
├── train.py                  # Scratch-model training
├── train_pretrained.py       # MobileNetV2-LSTM training
├── evaluate.py               # Scratch-model validation
├── evaluate_pretrained.py    # Pretrained-model validation
├── predict.py                # Scratch-model CLI inference
├── test_video_processing.py  # Manual frame extraction smoke test
├── requirements.txt
├── data/
│   └── processed/
│       ├── class_names.npy
│       └── class_names_pretrained.npy
├── models/
│   ├── action_sense_model.keras
│   ├── action_sense_model_pretrained.keras
│   ├── confusion_matrix.png
│   └── confusion_matrix_pretrained.png
└── src/
    ├── __init__.py
    ├── model.py
    ├── model_pretrained.py
    ├── video_generator.py
    └── video_processing.py
```

Both saved models, class mappings and confusion matrices are included. Raw videos and cached training arrays (`X.npy`, `y.npy`) are excluded from Git.

## Getting started

### 1. Install dependencies

From the repository root, using Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Inference was verified on Windows with Python 3.13.12 and TensorFlow 2.21.0. Use a Python version compatible with the TensorFlow version installed. The dependency file is not a fully pinned environment lockfile. The original experiments were CPU-based; training times vary by hardware and software environment. MobileNetV2 ImageNet weights may need to be downloaded on the first training run.

### 2. Run inference (no retraining required)

The repository includes both trained models and their matching class-name arrays. After installing dependencies, inference requires only these artifacts and an input video; downloading the training dataset or retraining is not necessary.

| Model | Required model file | Required class mapping |
|---|---|---|
| Scratch | `models/action_sense_model.keras` | `data/processed/class_names.npy` |
| Pretrained | `models/action_sense_model_pretrained.keras` | `data/processed/class_names_pretrained.npy` |

To run the Streamlit app:

```powershell
python -m streamlit run app.py
```

For command-line inference with the scratch model:

```powershell
python predict.py path/to/video.avi
```

The CLI uses scratch-model preprocessing and does not implement the application's uncertainty threshold. Only load trusted model artifacts.

**Portability verification:** Both models successfully predicted uploaded video in a temporary copy exported from the staged Git index, containing neither raw videos nor cached training arrays. The existing Python environment was reused; a fresh dependency installation has not been independently verified. This was a functional smoke test, not an accuracy evaluation.

### 3. Optional: prepare the dataset and train

After placing the 15 selected class folders under `data/raw/`:

```powershell
python dataset.py
python train.py
python train_pretrained.py
```

The scratch dataset builder caches frames, labels and class names. The pretrained training script reads video paths directly and generates batches on demand. Training can require substantial time and memory.

### 4. Optional: evaluate the models

```powershell
python evaluate.py
python evaluate_pretrained.py
```

These scripts reconstruct the training-time validation splits, rather than evaluating an independent test set. Reconstructing the same split requires the same ordered input data; filesystem enumeration order is not explicitly sorted for individual video files.

### 5. Manual smoke test

```powershell
python test_video_processing.py
```

This script reads a local ApplyEyeMakeup clip and prints frame shape, dtype and value range. It requires the dataset and is not an assertion-based automated test suite.

## Limitations and future work

- **Validation:** Potential related-clip leakage, no independent test set and no group-aware evaluation; historical validation metrics may overestimate generalization.
- **Reproducibility:** The split seed is fixed, but video enumeration, model initialization and generator shuffling are not fully controlled. Dependencies are not fully pinned, and exact historical metrics are not guaranteed on a fresh run.
- **Scope:** Only 15 of UCF101's 101 classes are modeled. The classifier assumes a single known action per clip and does not localize actions in time.
- **Confidence:** No probability calibration or validated open-set rejection method is implemented.
- **Robustness:** Corrupt or unsupported uploads can raise unhandled exceptions. Temporary upload cleanup occurs after successful inference rather than in a `finally` block, so failures may leave temporary files. Zero-filled failed frames can also affect predictions.
- **Availability:** Saved inference artifacts are included, but the raw dataset and cached training arrays are excluded. Reproducing training requires obtaining the dataset separately.
- **Experiment design:** No systematic hyperparameter optimization, backbone fine-tuning or controlled same-resolution ablation was performed.
- **Testing and deployment:** No comprehensive automated regression suite, CI pipeline or hosted deployment is included in the supplied snapshot.

These are documented limitations of the existing implementation, not features claimed to have been fixed. The project is retained as a learning and portfolio demonstration of video preprocessing, temporal deep learning, transfer learning and local inference.

## Technology stack

Python · TensorFlow/Keras · OpenCV · NumPy · pandas · scikit-learn · Streamlit · Matplotlib · tqdm
