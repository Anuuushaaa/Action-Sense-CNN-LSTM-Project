"""
evaluate_pretrained.py

Loads the trained pretrained-backbone model and evaluates it on the same
validation split used in train_pretrained.py, producing a classification
report and confusion matrix.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from src.video_generator import collect_video_paths, VideoDataGenerator

# ---- Recreate the exact same split used in train_pretrained.py ----
video_paths, labels, class_names = collect_video_paths("data/raw")

_, val_paths, _, val_labels = train_test_split(
    video_paths, labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print(f"Evaluating on {len(val_paths)} validation videos...")

val_gen = VideoDataGenerator(
    val_paths, val_labels,
    batch_size=8,
    frame_size=(224, 224),
    preprocess_fn=preprocess_input,
    shuffle=False
)

# ---- Load model ----
model = load_model("models/action_sense_model_pretrained.keras")

# ---- Predict batch by batch via the generator ----
y_true = []
y_pred = []

for i in range(len(val_gen)):
    X_batch, y_batch = val_gen[i]
    probs = model.predict(X_batch, verbose=0)
    preds = np.argmax(probs, axis=1)

    y_true.extend(y_batch)
    y_pred.extend(preds)

# ---- Classification report ----
print("\n--- Classification Report (Pretrained Model) ---")
print(classification_report(y_true, y_pred, target_names=class_names))

# ---- Confusion matrix ----
cm = confusion_matrix(y_true, y_pred)
print("\n--- Confusion Matrix (Pretrained Model) ---")
print(cm)

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Greens")

ax.set_xticks(range(len(class_names)))
ax.set_yticks(range(len(class_names)))
ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_yticklabels(class_names)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Confusion Matrix - Pretrained Model (Validation Set)")

for i in range(len(class_names)):
    for j in range(len(class_names)):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")

plt.colorbar(im)
plt.tight_layout()
plt.savefig("models/confusion_matrix_pretrained.png")
print("\nConfusion matrix saved to models/confusion_matrix_pretrained.png")