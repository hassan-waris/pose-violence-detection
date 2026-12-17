# Pose-Based Violence Detection

Detects aggressive and suspicious behaviour in CCTV-style video from **body movement alone**. A YOLO pose model turns each video into a sequence of body keypoints, and a Conv1D–GRU network classifies how that movement changes over time.

It's built for venue and event safety, where the goal is to alert staff early. Only keypoints are stored, never images, so no faces are kept.

## Pipeline

```
video ──► YOLO11 pose (17 keypoints per frame) ──► keypoint sequence (150 × 34)
      ──► Conv1D + 2×GRU classifier ──► behaviour group
```

| Step | Script | What it does |
|---|---|---|
| 1 | `src/extract_keypoints.py` | Samples frames, runs pose estimation, zero-centres and pads each sequence to a fixed length, and saves one `.npy` file per video |
| 2 | `src/train.py` | Groups actions into behaviour classes, makes a stratified train/validation/test split, trains with class weighting and early stopping on the **validation** set, then evaluates once on the **held-out test** set |

Actions (fighting, robbery, falls…) are grouped into four behaviour classes in `configs/action_to_behaviour.json`: `aggressive`, `suspicious`, `unusual` and `normal`.

## Results

> Re-training with separate validation and test sets is in progress. Test-set results (per-class precision/recall and the confusion matrix) will be added here.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| aggressive | – | – | – |
| suspicious | – | – | – |
| unusual | – | – | – |
| normal | – | – | – |

## Quick start

```bash
pip install -r requirements.txt

# Videos in data/videos/<action>/<clip>.mp4, e.g. data/videos/action/Violence/V_1.mp4
python src/extract_keypoints.py --input data/videos --output data/keypoints --device cuda
python src/train.py --data data/keypoints/action --mapping configs/action_to_behaviour.json --out outputs
```

On Google Colab, use `notebooks/run_on_colab.ipynb`. The YOLO pose weights download automatically on first run.

## Data

Videos aren't included in this repo. Put one folder per action under your input folder. The folder names must match the keys in `configs/action_to_behaviour.json`, but case, spaces and underscores are ignored, so `RoadAccidents` matches `road_accidents`. Any folder that isn't in the mapping is skipped with a warning.

## Known limitations

- **One person per frame.** The extractor keeps only the first person YOLO detects. In a crowd, that person can change from frame to frame.
- **The `normal` class needs data.** Without non-violent clips (walking, standing, sitting, crowds), the model can never say "nothing is wrong". `train.py` warns if a class has no data.
- **Sparse sampling.** By default only every 15th frame is processed (about 2 per second), so very fast movements can be missed. Try `--frame-interval 5`.
- **Frames without a person are dropped,** so gaps in time aren't represented.
- **Offline only so far.** It hasn't been benchmarked in real time or on edge hardware yet.

## Roadmap

1. Add non-violent footage for the `normal` class.
2. Multi-person tracking: give each person a track ID across frames (Kalman filter + detection matching) and classify each track separately.
3. Re-train and publish test-set results.
4. Real-time demo: live video in, alerts out, with frames-per-second measured on edge hardware (e.g. NVIDIA Jetson).
5. Export to ONNX and quantise for edge deployment.

## Project layout

```text
pose-violence-detection/
├── src/
│   ├── extract_keypoints.py
│   └── train.py
├── configs/action_to_behaviour.json
├── notebooks/run_on_colab.ipynb
└── requirements.txt
```
