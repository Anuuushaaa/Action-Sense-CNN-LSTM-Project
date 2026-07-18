"""
video_processing.py

Responsible for converting a raw video file into a fixed-length sequence
of resized, normalized frames that can be fed into the CNN-LSTM model.
"""

import cv2
import numpy as np

NUM_FRAMES = 20
FRAME_SIZE = (64, 64)


def extract_frames(video_path, num_frames=NUM_FRAMES, frame_size=FRAME_SIZE):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError(f"Could not read frames from: {video_path}")

    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    frames = []
    for target_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        success, frame = cap.read()

        if not success:
            frame = np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)
        else:
            frame = cv2.resize(frame, frame_size)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        frames.append(frame)

    cap.release()
    frames = np.array(frames, dtype=np.float32) / 255.0
    return frames