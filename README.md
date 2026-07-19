# Action Sense: Human Action Recognition using CNN-LSTM

A deep learning system that classifies human actions in video clips using a hybrid CNN-LSTM architecture, trained on the UCF101 dataset. The project includes a from-scratch CNN baseline, a transfer-learning comparison using a pretrained MobileNetV2 backbone, and a Streamlit web app with a model-selector for live predictions.

## Project Overview

Given a short video clip, the model predicts which of 15 human actions is being performed, along with a confidence score.
Video -> Frame extraction -> CNN (per-frame features) -> LSTM (temporal patterns) -> Predicted action + confidence
## Why CNN-LSTM?

Action recognition requires understanding both **what** is in a frame (spatial) and **how it changes over time** (temporal). A single CNN on one frame can't distinguish "about to sit down" from "about to stand up" - motion matters. CNN-LSTM decouples these two problems: the CNN handles spatial understanding, applied independently per frame via a `TimeDistributed` wrapper with shared weights; the LSTM then learns temporal patterns across the resulting sequence of per-frame feature vectors.

An alternative (3D CNNs / I3D) learns spatiotemporal features jointly and can outperform this approach at scale, but is heavier and more data-hungry. CNN-LSTM offers a good balance of interpretability, resource efficiency, and educational clarity - every component's role is separable and explainable.

## Architecture

**Input:** 20 evenly-sampled frames per video, resized and normalized.

**Model A - From-scratch CNN-LSTM:**
TimeDistributed(Conv2D 32 -> MaxPool)
TimeDistributed(Conv2D 64 -> MaxPool)
TimeDistributed(Conv2D 128 -> MaxPool)
TimeDistributed(Flatten)
LSTM(64)
Dense(64, relu) -> Dropout(0.5) -> Dense(15, softmax)
**Model B - Transfer learning (frozen MobileNetV2 backbone):**
TimeDistributed(MobileNetV2, frozen, ImageNet weights, GlobalAveragePooling)
LSTM(64)
Dense(64, relu) -> Dropout(0.5) -> Dense(15, softmax)
The pretrained backbone is frozen - only the LSTM and classification head receive gradient updates, following standard transfer-learning feature-extraction practice.

## Dataset

[UCF101](https://www.crcv.ucf.edu/data/UCF101.php) - a benchmark action recognition dataset. This project uses **15 of the 101 classes**, chosen deliberately: a mix of visually distinct actions and intentionally similar pairs, to stress-test the models' discriminative ability rather than only testing on trivially separable classes.

**Classes used:** ApplyEyeMakeup, BandMarching, Basketball, Biking, BreastStroke, CricketBowling, Drumming, HorseRiding, JumpRope, PlayingGuitar, PlayingViolin, PushUps, SkyDiving, TaiChi, Typing

**Dataset size:** 1,985 videos total, 80/20 stratified train/validation split (1,588 / 397).

**Note:** the dataset is not included in this repository (see `.gitignore`). To reproduce, download UCF101 and place selected class folders under `data/raw/<ClassName>/*.avi`.

## Results

| Metric | Scratch CNN-LSTM | Pretrained (MobileNetV2) CNN-LSTM |
|---|---|---|
| Validation Accuracy | 94.71% | 99.24% |
| Best validation loss | 0.1891 | 0.0289 |
| Total parameters | 2,212,175 | 2,607,439 |
| Trainable parameters | 2,212,175 (100%) | 349,455 (13.4%) |
| Approx. training time (CPU) | ~99 min | ~4.3 hours |

**Key finding:** transfer learning improved both accuracy (+4.5 points) and loss (~6.5x lower) while training only 13.4% of the total parameters - but took roughly 2.6x longer wall-clock time per run. This is because the frozen backbone still requires a full forward pass every batch; freezing saves gradient computation, not forward computation. On CPU specifically, this forward-pass cost dominates training time regardless of how few parameters are actually being updated.

### Confusion analysis

The **scratch model** struggled most with **Basketball, Biking, and HorseRiding** - three outdoor, full-body, dynamic-motion sports with likely similar camera framing and scene composition. Basketball had the lowest precision (0.82).

The **pretrained model** resolved this cluster entirely (all three classes at 1.00 precision/recall), confirming that MobileNetV2's ImageNet-derived features generalize well to distinguishing scene/motion types even outside its original training distribution. Its only residual confusion was a small, isolated case: 2 TaiChi videos misclassified as JumpRope (TaiChi recall: 0.90) - not an obviously explainable pattern given the two actions have quite different pacing, and possibly reflects dataset-specific outliers rather than a systematic weakness.

Interestingly, the pair we originally hypothesized would be hardest to distinguish - **PlayingGuitar vs. PlayingViolin** (both fine-motor, seated, similar instruments) - was handled well by both models, with only 1 misclassification in the scratch model and 0 in the pretrained model. This was a useful reminder that visual/conceptual similarity to a human observer doesn't always predict what a CNN finds difficult; scene composition and motion dynamics turned out to matter more than object-level similarity.

Confusion matrix images: `models/confusion_matrix.png` (scratch), `models/confusion_matrix_pretrained.png` (pretrained).

## Project Structure
Action-Sense/
data/
  raw/              (video files, organized by class, not committed)
  processed/        (cached preprocessed arrays, not committed)
models/               (saved trained models + confusion matrix images)
src/
  video_processing.py   (frame extraction from video files)
  dataset.py             (builds cached dataset from data/raw)
  video_generator.py     (memory-efficient batch data generator)
  model.py                (from-scratch CNN-LSTM architecture)
  model_pretrained.py     (MobileNetV2-backbone CNN-LSTM architecture)
train.py                    (trains the scratch model)
train_pretrained.py          (trains the pretrained-backbone model)
evaluate.py                  (evaluation + confusion matrix, scratch model)
evaluate_pretrained.py       (evaluation + confusion matrix, pretrained model)
predict.py                   (single-video inference, CLI)
app.py                       (Streamlit web app with model selector)
requirements.txt
## Setup

```bash
python -m venv venv
venv\Scripts\Activate     # Windows
pip install -r requirements.txt
```

## How to Run

```bash
python dataset.py                  # build cached dataset from data/raw
python train.py                     # train scratch model
python train_pretrained.py          # train pretrained-backbone model
python evaluate.py                  # evaluate scratch model
python evaluate_pretrained.py       # evaluate pretrained model
python predict.py path/to/video.avi # single-video CLI prediction
streamlit run app.py                # launch web app (model selector included)
```

## Design Decisions & Tradeoffs

- **20 evenly-spaced frames per video** (not fixed-fps) so every video, regardless of length, produces a fixed-size input the LSTM can consume.
- **Deterministic frame sampling** for reproducibility while validating the pipeline; randomized sampling is a natural future augmentation.
- **`sparse_categorical_crossentropy`** used with integer labels rather than one-hot + `categorical_crossentropy` - functionally identical, simpler data handling.
- **Stratified train/validation splitting**, critical for proportional class representation, especially once smaller classes (e.g. TaiChi, PlayingViolin at ~100 videos) are included alongside larger ones (HorseRiding at 164).
- **EarlyStopping with `restore_best_weights=True`** to avoid saving an overfit model - validated concretely on an initial 15-video/5-class smoke test, where training accuracy hit 100% while clearly memorizing rather than generalizing.
- **Custom Keras `Sequence` data generator** for the pretrained model, avoiding loading the full 224x224 dataset into RAM (~30GB+ uncompressed at 1,985 videos) - batches are extracted from disk on demand instead.
- **`ModelCheckpoint(save_best_only=True)`** used during the ~4.3-hour pretrained training run, so the best model is persisted to disk after every improving epoch rather than only at the end - protects against losing progress to an interrupted session.

## Limitations & Future Work

- **Closed-set classifier**: the model can only predict one of its 15 trained classes and has no mechanism to recognize actions outside this set - any input video is forced into the closest-matching known class, even if none genuinely apply. A confidence threshold (75%) was added to app.py to flag low-confidence predictions as Uncertain rather than silently asserting a likely-wrong label, but this is a heuristic mitigation, not true open-set recognition. In testing, an out-of-distribution video initially slipped past a 60% threshold with 62.6% confidence, which is why the threshold was raised to 75%. A more rigorous solution (e.g. a dedicated unknown rejection classifier, or proper out-of-distribution detection) is a natural next step.
- Trained on 15 of UCF101's 101 classes, due to CPU-only training constraints (no GPU support for recent TensorFlow versions on native Windows).
- Only feature-extraction transfer learning was tested (frozen backbone); fine-tuning (unfreezing some MobileNetV2 layers) was not attempted and is a natural next experiment.
- Single train/validation split with no k-fold cross-validation or separate held-out test set - results are strong but should be read as indicative rather than a rigorous generalization guarantee.
- No systematic hyperparameter search (LSTM units, learning rate, dropout rate were chosen from standard defaults, not tuned).

## Tech Stack

Python, TensorFlow/Keras, OpenCV, NumPy, Pandas, Scikit-learn, Streamlit, Matplotlib



