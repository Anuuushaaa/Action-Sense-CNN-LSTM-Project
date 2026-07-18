from src.video_processing import extract_frames
import os

folder = r"data/raw/ApplyEyeMakeup"
video_file = os.listdir(folder)[0]
video_path = os.path.join(folder, video_file)

print(f"Testing on: {video_path}")

frames = extract_frames(video_path)

print("Output shape:", frames.shape)
print("Data type:", frames.dtype)
print("Value range:", frames.min(), "-", frames.max())