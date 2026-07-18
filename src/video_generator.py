"""
video_generator.py

A memory-efficient Keras data generator for video data. Instead of loading
every video's frames into RAM upfront, this generator extracts frames for
only one batch at a time, on demand, during training.
"""

import os
import numpy as np
from tensorflow.keras.utils import Sequence

from src.video_processing import extract_frames


def collect_video_paths(raw_data_dir="data/raw"):
    class_names = sorted([
        d for d in os.listdir(raw_data_dir)
        if os.path.isdir(os.path.join(raw_data_dir, d))
    ])
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    video_paths = []
    labels = []

    for class_name in class_names:
        class_folder = os.path.join(raw_data_dir, class_name)
        for video_file in os.listdir(class_folder):
            if video_file.endswith(".avi"):
                video_paths.append(os.path.join(class_folder, video_file))
                labels.append(class_to_idx[class_name])

    return video_paths, labels, class_names


class VideoDataGenerator(Sequence):
    def __init__(self, video_paths, labels, batch_size=8,
                 frame_size=(224, 224), num_frames=20,
                 preprocess_fn=None, shuffle=True):
        self.video_paths = video_paths
        self.labels = np.array(labels)
        self.batch_size = batch_size
        self.frame_size = frame_size
        self.num_frames = num_frames
        self.preprocess_fn = preprocess_fn
        self.shuffle = shuffle
        self.indices = np.arange(len(self.video_paths))

        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        # ceil division -- includes the final partial batch instead of dropping it
        import math
        return math.ceil(len(self.video_paths) / self.batch_size)

    def __getitem__(self, index):
        batch_indices = self.indices[index * self.batch_size:
                                      (index + 1) * self.batch_size]

        X_batch = []
        y_batch = []

        for i in batch_indices:
            frames = extract_frames(
                self.video_paths[i],
                num_frames=self.num_frames,
                frame_size=self.frame_size
            )

            if self.preprocess_fn is not None:
                frames = self.preprocess_fn(frames * 255.0)

            X_batch.append(frames)
            y_batch.append(self.labels[i])

        return np.array(X_batch, dtype=np.float32), np.array(y_batch, dtype=np.int64)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)