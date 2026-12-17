"""Extract body-pose keypoint sequences from videos with a YOLO pose model.

Each video becomes one NumPy array of shape (max_seq_len, 34): the (x, y)
position of 17 body keypoints per sampled frame. Only keypoints are saved,
never images, so no faces are stored.

The output folder mirrors the input folder, e.g.

    data/videos/Violence/V_1.mp4  ->  data/keypoints/Violence/V_1.mp4.npy

Usage:
    python src/extract_keypoints.py --input data/videos --output data/keypoints
"""
import argparse
import os

import cv2
import numpy as np
from ultralytics import YOLO

NUM_KEYPOINTS = 17
FEATURES_PER_KEYPOINT = 2  # x, y
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mpg", ".mpeg", ".wmv")


def video_to_keypoints(video_path, pose_model, frame_interval, max_seq_len, resize_dim):
    """Return a (max_seq_len, 34) array for one video, or None if no person was found."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  Could not open {video_path}")
        return None

    frames = []
    frame_count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_count % frame_interval != 0:
            frame_count += 1
            continue
        frame_count += 1

        frame = cv2.resize(frame, resize_dim)
        results = pose_model(frame, verbose=False)

        # KNOWN LIMITATION: this keeps only the first person YOLO returns.
        # With several people in view, "first" can change from frame to frame.
        # Next step: track each person across frames (e.g. Kalman filter +
        # matching) and build one sequence per tracked person.
        if results and results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
            xy = results[0].keypoints.xy[0].cpu().numpy()  # (17, 2)
            frames.append(xy.flatten())                     # (34,)
        # Frames with no detected person are skipped, so gaps in time are
        # not represented in the sequence.

    cap.release()

    if not frames:
        return None

    keypoints = np.asarray(frames, dtype=np.float32)
    keypoints -= keypoints.mean(axis=0)  # zero-centre each sequence

    width = NUM_KEYPOINTS * FEATURES_PER_KEYPOINT
    if keypoints.shape[0] < max_seq_len:
        pad = np.zeros((max_seq_len - keypoints.shape[0], width), dtype=np.float32)
        keypoints = np.vstack([keypoints, pad])
    else:
        keypoints = keypoints[:max_seq_len]
    return keypoints


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", required=True, help="folder of videos, one subfolder per action")
    parser.add_argument("--output", required=True, help="folder to write .npy keypoint files to")
    parser.add_argument("--model", default="yolo11l-pose.pt",
                        help="Ultralytics pose model (downloaded automatically if missing)")
    parser.add_argument("--frame-interval", type=int, default=15,
                        help="process every Nth frame (lower = more detail, slower)")
    parser.add_argument("--max-seq-len", type=int, default=150,
                        help="frames per sequence after padding/truncation")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--device", default=None, help="e.g. cuda, cpu or mps (default: auto)")
    args = parser.parse_args()

    pose_model = YOLO(args.model)
    if args.device:
        pose_model.to(args.device)

    processed = skipped = failed = 0
    for root, _, files in os.walk(args.input):
        for name in sorted(files):
            if not name.lower().endswith(VIDEO_EXTENSIONS):
                continue
            video_path = os.path.join(root, name)
            out_dir = os.path.join(args.output, os.path.relpath(root, args.input))
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, name.replace(" ", "_") + ".npy")

            if os.path.exists(out_path):
                skipped += 1
                continue

            keypoints = video_to_keypoints(video_path, pose_model, args.frame_interval,
                                           args.max_seq_len, (args.width, args.height))
            if keypoints is None:
                print(f"  No person found in {video_path}")
                failed += 1
                continue
            np.save(out_path, keypoints)
            processed += 1
            if processed % 50 == 0:
                print(f"  {processed} videos processed")

    print(f"Done: {processed} processed, {skipped} already done, {failed} with no person found.")


if __name__ == "__main__":
    main()
