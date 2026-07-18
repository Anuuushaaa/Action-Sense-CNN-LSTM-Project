"""
evaluate.py

Loads the trained model and the same stratified validation split used
during training, then produces a detailed evaluation: confusion matrix
and per-class precision/recall/F1.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# ---- Load cached data ----
X = np.load("data/processed/X.npy")
y = np.load("data/processed/y.npy")
class_names = np.load("data/processed/class_names.npy")

# ---- Recreate the EXACT same split used in train.py ----
# Same test_size, random_state, and stratify -> identical validation set
_, X_val, _, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Evaluating on {X_val.shape[0]} validation videos...")

# ---- Load trained model ----
model = load_model("models/action_sense_model.keras")

# ---- Predict ----
y_pred_probs = model.predict(X_val)
y_pred = np.argmax(y_pred_probs, axis=1)  # convert softmax probs -> class index

# ---- Classification report: precision/recall/F1 per class ----
print("\n--- Classification Report ---")
print(classification_report(y_val, y_pred, target_names=class_names))

# ---- Confusion matrix ----
cm = confusion_matrix(y_val, y_pred)
print("\n--- Confusion Matrix ---")
print(cm)

# ---- Visualize confusion matrix and save it ----
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Blues")

ax.set_xticks(range(len(class_names)))
ax.set_yticks(range(len(class_names)))
ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_yticklabels(class_names)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Confusion Matrix - Validation Set")

# annotate each cell with its count
for i in range(len(class_names)):
    for j in range(len(class_names)):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")

plt.colorbar(im)
plt.tight_layout()
plt.savefig("models/confusion_matrix.png")
print("\nConfusion matrix saved to models/confusion_matrix.png")