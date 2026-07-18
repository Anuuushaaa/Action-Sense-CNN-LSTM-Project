"""
predict.py

Given a path to a video file, runs it through the exact same preprocessing
used during training, loads the trained model, and outputs the predicted
action class along with a confidence score.
"""

import sys
import numpy as np
from tensorflow.keras.models import load_model

from src.video_processing import extract_frames


def predict_action(video_path, model_path="models/action_sense_model.keras",
                    class_names_path="data/processed/class_names.npy"):
    """
    Args:
        video_path (str): path to the video file to classify
        model_path (str): path to the saved trained model
        class_names_path (str): path to the saved class name list

    Returns:
        predicted_class (str), confidence (float)
    """
    # ---- Load model + class names ----
    model = load_model(model_path)
    class_names = np.load(class_names_path)

    # ---- Preprocess the video (SAME function used during training) ----
    frames = extract_frames(video_path)          # shape: (20, 64, 64, 3)
    frames = np.expand_dims(frames, axis=0)       # shape: (1, 20, 64, 64, 3)

    # ---- Predict ----
    probs = model.predict(frames)[0]              # shape: (num_classes,)
    predicted_idx = np.argmax(probs)
    predicted_class = class_names[predicted_idx]
    confidence = float(probs[predicted_idx])

    # ---- Print full probability breakdown (useful for debugging/trust) ----
    print("\nPrediction probabilities:")
    for name, p in sorted(zip(class_names, probs), key=lambda x: -x[1]):
        print(f"  {name:20s}: {p:.4f}")

    return predicted_class, confidence


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py <path_to_video.avi>")
        sys.exit(1)

    video_path = sys.argv[1]
    predicted_class, confidence = predict_action(video_path)

    print(f"\nPredicted action: {predicted_class}")
    print(f"Confidence: {confidence:.2%}")