"""
train_pretrained.py

Trains the pretrained-backbone CNN-LSTM model using the memory-efficient
VideoDataGenerator, for comparison against the from-scratch model.
"""

import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from src.model_pretrained import build_pretrained_cnn_lstm
from src.video_generator import collect_video_paths, VideoDataGenerator

# ---- Ensure output folder exists BEFORE training starts ----
# (ModelCheckpoint needs this to exist so it can save mid-training)
os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# ---- Collect video paths + labels ----
video_paths, labels, class_names = collect_video_paths("data/raw")
num_classes = len(class_names)

print(f"Found {len(video_paths)} videos across {num_classes} classes: {class_names}")

# ---- Stratified train/validation split ----
train_paths, val_paths, train_labels, val_labels = train_test_split(
    video_paths, labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print(f"Train: {len(train_paths)} videos | Validation: {len(val_paths)} videos")

# ---- Build generators ----
train_gen = VideoDataGenerator(
    train_paths, train_labels,
    batch_size=8,
    frame_size=(224, 224),
    preprocess_fn=preprocess_input,
    shuffle=True
)

val_gen = VideoDataGenerator(
    val_paths, val_labels,
    batch_size=8,
    frame_size=(224, 224),
    preprocess_fn=preprocess_input,
    shuffle=False
)

# ---- Build model ----
model = build_pretrained_cnn_lstm(input_shape=(20, 224, 224, 3), num_classes=num_classes)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ---- Callbacks ----
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "models/action_sense_model_pretrained.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# ---- Train ----
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=20,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

# ---- Save class names (model itself already saved via ModelCheckpoint) ----
np.save("data/processed/class_names_pretrained.npy", np.array(class_names))
print("\nBest model was saved during training to models/action_sense_model_pretrained.keras")
