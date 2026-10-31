# Intent Pointer: Multimodal Pointer-Intent Recognition & Next-Action Prediction

A webcam watches the user's **hand gestures**, **facial expressions / head
movement** and **eye gaze**, and the system:

1. classifies what the user wants the pointer to do (8 intents: idle, move,
   left_click, right_click, scroll, drag, cancel, confused),
2. estimates which of 9 screen zones (3×3 grid) the user is looking at,
3. predicts the user's likely **next** action,
4. compares classifiers (KNN, SVM, Random Forest, ...) and modalities
   (hand-only, face-only, gaze-only, combinations).

The full design is in `PROJECT_SPEC.md`. The project is built in phases;
this README grows with each phase.

---

## Setup

### 1. Install Python 3.11

Download it from python.org. On Windows, tick **"Add Python to PATH"**
during installation. Check it in a new terminal:

```
python --version
```

(MediaPipe 1.x supports Python 3.9 to 3.13, so a nearby version also works.)

### 2. Create a virtual environment

A virtual environment keeps this project's packages separate from the rest
of your computer. From inside the `intent-pointer` folder:

**Windows (PowerShell or Command Prompt)**
```
python -m venv .venv
.venv\Scripts\activate
```

**Mac / Linux**
```
python3 -m venv .venv
source .venv/bin/activate
```

Your prompt now starts with `(.venv)`. Activate it again every time you open
a new terminal for this project.

> Windows PowerShell error "running scripts is disabled"? Run once:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### 3. Install the packages

```
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download the MediaPipe models

```
python -m scripts.download_models
```

This saves `hand_landmarker.task` and `face_landmarker.task` (about 11 MB in
total) into `models/mediapipe/`.

### 5. Run the tests

```
pytest
```

### 6. Run the webcam test

```
python -m src.capture.webcam_test
```

You should see yourself (mirrored) with:

* a **green/yellow skeleton** on your hand,
* **grey dots** on your face and **cyan dots** on your irises,
* top-left: FPS, hand/face detected, and your 3 strongest facial expressions.

Press `q` to quit. Options: `--camera 1` (another webcam), `--no-face`,
`--no-hand`. Every script supports `--help`.

**Mac users:** the first run asks for camera permission for your terminal
app. Allow it, then run the command again.

### Troubleshooting

| Problem | Fix |
|---|---|
| `Could not open camera 0` | Close Zoom/Teams/browser tabs using the camera, or try `--camera 1` |
| `Model file not found` | Run `python -m scripts.download_models` |
| `ModuleNotFoundError: src` | Run commands from the `intent-pointer` folder, using `python -m ...` |
| Two OpenCV versions conflict | `pip uninstall opencv-python` (MediaPipe uses `opencv-contrib-python`) |
| Low FPS (< 15) | Better lighting helps; try `--no-face` to see which detector is slow |
| Hand label shows the wrong hand | Set `swap_handedness_label: true` under `landmarker: hand:` in `config.yaml` |

---

## Per-frame features (Phase 2)

Each video frame becomes one row of **159 numbers**. Every column name
starts with its modality, so experiments can pick a modality by prefix.

| Prefix | Count | What it contains |
|---|---|---|
| `hand_` | 88 | 63 normalized landmark coordinates, fingertip-to-wrist distances, thumb pinch distances, finger bend angles, finger-extended flags, palm normal, raw index-tip position, `hand_present` |
| `face_` | 58 | 51 MediaPipe expression scores (`face_bs_*`), head yaw/pitch/roll, eye and mouth aspect ratios, `face_present` |
| `gaze_` | 13 | per-eye and average gaze ratios, head yaw/pitch, calibrated screen point and zone (after Phase 4), `gaze_calibrated`, `gaze_valid` |

Hand coordinates are normalized (wrist at the origin, scaled by the
wrist-to-middle-knuckle length, left hands mirrored to look like right
hands), so the same gesture gives the same numbers anywhere in the image.

See the features live:

```
python -m src.capture.webcam_test --features
```

Things to try: pinch thumb and index (pinch value drops towards 0), bend
your index finger (angle drops below 160), turn and nod your head (yaw and
pitch change), look left/right and up/down without moving your head
(gaze h and v change).

---

## Windows and the dataset (Phase 3)

A single frame cannot show a *click* (pinch closes, then opens) or a *head
shake* (left-right-left). So frames are grouped into **sliding windows** of
30 frames (~1 s), starting every 5 frames. Each window becomes one sample
with **790 features**:

* mean, std, min, max and last-first of every per-frame feature, computed
  only over frames where that modality was detected,
* temporal features: fingertip speed and path, pinch events and duration,
  head nod and shake scores, gaze dispersion and zone changes, presence ratios.

A window is labeled only if at least 70% of it lies in the **active** part of
one trial (or one step of a sequence task); other windows are discarded.

### Synthetic data (for testing the code only)

```
python -m src.dataset.synthetic
python -m src.dataset.build_dataset --synthetic
```

The first command creates fake participants in `data/synthetic/` (kept
separate from real data): raw recordings with the same format as real
ones, plus a gaze calibration per fake person. The second turns them into:

* `data/synthetic/processed/frame_features.parquet`: one row per frame
* `data/synthetic/processed/window_features.parquet`: one row per labeled window

and prints how many windows each participant has per intent.

> **Results on synthetic data mean nothing scientifically.** The fake
> people follow rules written in `synthetic.py`, so any model that learns
> them is only rediscovering those rules. Synthetic data only proves that
> the code runs end to end.

For real recordings (from Phase 4), run `python -m src.dataset.build_dataset`
without `--synthetic`.

---

## Project structure

```
config.yaml           all tunable settings
scripts/              helper scripts (model download)
src/config.py         loads config.yaml
src/capture/          webcam + MediaPipe landmark detection
src/features/         per-frame and per-window features
src/calibration/      gaze -> screen mapping model
src/dataset/          raw recording format, synthetic data, dataset builder
models/               downloaded and trained models (not in git)
data/                 calibration, raw recordings, feature tables (not in git)
reports/              result tables and figures
tests/                unit tests (run with: pytest)
```
