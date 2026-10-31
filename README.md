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

---

## Project structure

```
config.yaml           all tunable settings
scripts/              helper scripts (model download)
src/config.py         loads config.yaml
src/capture/          webcam + MediaPipe landmark detection
models/               downloaded and trained models (not in git)
data/                 calibration, raw recordings, feature tables (not in git)
reports/              result tables and figures
tests/                unit tests (run with: pytest)
```
