"""
train.py

Loads the cached preprocessed dataset (data/processed/X.npy, y.npy),
splits it into stratified train/validation sets, builds the CNN-LSTM
model, compiles it, and trains it while tracking validation performance.

Saves the trained model to models/action_sense_model.keras
"""

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from src.model import build_cnn_lstm

# ---- Load cached data ----
X = np.load("data/processed/X.npy")
y = np.load("data/processed/y.npy")
class_names = np.load("data/processed/class_names.npy")

print("Loaded dataset:")
print("  X shape:", X.shape)
print("  y shape:", y.shape)
print("  Classes:", list(class_names))

num_classes = len(class_names)

# ---- Stratified train/validation split ----
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\nTrain set: {X_train.shape[0]} videos")
print(f"Validation set: {X_val.shape[0]} videos")

# ---- Build model ----
input_shape = X.shape[1:]
model = build_cnn_lstm(input_shape=input_shape, num_classes=num_classes)

# ---- Compile ----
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

# ---- Train ----
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=8,
    epochs=50,
    callbacks=[early_stop],
    verbose=1
)

# ---- Save trained model ----
import os
os.makedirs("models", exist_ok=True)
model.save("models/action_sense_model.keras")
print("\nModel saved to models/action_sense_model.keras")