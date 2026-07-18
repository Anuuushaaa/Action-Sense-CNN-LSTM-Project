"""
dataset.py

Walks through data/raw/<ClassName>/*.avi, extracts frames from every video
using video_processing.extract_frames(), and builds:

    X : np.ndarray of shape (num_videos, NUM_FRAMES, H, W, 3)
    y : np.ndarray of shape (num_videos,)  -- integer class labels

Also saves a class_names list so we can map integer labels back to
human-readable action names later (needed for predict.py / app.py).
"""

import os
import numpy as np
from tqdm import tqdm

from src.video_processing import extract_frames


def build_dataset(raw_data_dir="data/raw"):
    class_names = sorted([
        d for d in os.listdir(raw_data_dir)
        if os.path.isdir(os.path.join(raw_data_dir, d))
    ])
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    X = []
    y = []

    for class_name in class_names:
        class_folder = os.path.join(raw_data_dir, class_name)
        video_files = [f for f in os.listdir(class_folder) if f.endswith(".avi")]

        print(f"Processing class '{class_name}' ({len(video_files)} videos)...")

        for video_file in tqdm(video_files, desc=class_name):
            video_path = os.path.join(class_folder, video_file)
            try:
                frames = extract_frames(video_path)
            except ValueError as e:
                print(f"  Skipping {video_file}: {e}")
                continue

            X.append(frames)
            y.append(class_to_idx[class_name])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    return X, y, class_names


if __name__ == "__main__":
    X, y, class_names = build_dataset()

    print("\n--- Dataset summary ---")
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Classes:", class_names)

    os.makedirs("data/processed", exist_ok=True)
    np.save("data/processed/X.npy", X)
    np.save("data/processed/y.npy", y)
    np.save("data/processed/class_names.npy", np.array(class_names))

    print("\nSaved X.npy, y.npy, class_names.npy to data/processed/")