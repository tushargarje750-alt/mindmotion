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
**1 second**, starting every ~1/6 s. Windows, pinch durations and motion
are measured in **seconds**, not frames, because the camera rate varies
(MediaPipe drops from 30 to ~15 FPS while it searches for a lost hand).
Each window becomes one sample with **790 features**:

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

## Recording real data (Phase 4)

### Setup checklist (same for every participant)

* Same laptop position, camera height and distance (about an arm's length).
* Even, front-facing light. No bright window behind the participant.
* Set `screen.width` / `screen.height` in `config.yaml` to the display resolution.
* Close other apps that use the camera.
* Participant ids: `P01`, `P02`, ... (letters and digits only).

### Recommended amount of data

* **At least 5 participants** (more is better: evaluation leaves one
  participant out at a time, so each extra person adds a test fold).
* **At least 10 repetitions per intent per participant** (the default).
* Consistent lighting across sessions. Glasses yes/no is recorded
  automatically in the session metadata.

### Per participant

```
python -m src.calibration.gaze_calibration --participant P01
python -m src.collection.prompted_recorder --participant P01 --glasses no
python -m src.collection.sequence_tasks --participant P01 --glasses no
```

1. **Calibration (~1 min):** follow 9 dots with your eyes, then 9 more for
   a check. The result shows zone accuracy per screen zone; above ~70% is
   good for webcam gaze, below ~50% recalibrate (better light, less head
   movement). Saved to `data/calibration/P01.joblib` + `P01_report.json`.
2. **Prompted trials (~7 min for 80 trials):** read the instruction, wait
   for the circle to turn **green**, then perform the intent until the bar
   fills. If no calibration exists, it runs first automatically.
3. **Sequence tasks (~4 min):** multi-step tasks; each step's instruction
   turns green in turn, with the next step shown below it.

**Extra examples for confusable gestures:** record a short additional session
with only some intents, always at least two that get mixed up, e.g.
`python -m src.collection.prompted_recorder --participant P01 --glasses no --intents left_click right_click drag --reps 5`.
Never record a single intent alone: the model could learn that session's
lighting or posture as a shortcut for the intent.

Keys while recording: **SPACE** pause (the current trial restarts),
**R** redo the previous trial, **Q** quit and save completed trials.
Use `--windowed` if fullscreen misbehaves, `--reps 1` for a short test.

Recordings go to `data/raw/<participant>_<session>_<date-time>.parquet`.
Then build the feature tables from all real recordings:

```
python -m src.dataset.build_dataset
```

---

## Training and evaluating classifiers (Phase 5)

```
python -m src.modeling.train --synthetic --quick      # fast check, no tuning (~1-2 min)
python -m src.modeling.train --synthetic              # full comparison with tuning
python -m src.modeling.train --synthetic --task gaze_zone
python -m src.modeling.train                          # real data (data/processed)
python -m src.modeling.evaluate --experiment intent_synthetic   # re-draw figures
```

**Models compared:** dummy (most-frequent baseline), KNN, RBF SVM,
logistic regression, random forest, Gaussian naive Bayes, histogram
gradient boosting, small MLP. Scaled models use `StandardScaler` inside the
pipeline; tree models do not need scaling.

**Protocol: leave-one-participant-out.** Each participant is tested once
while the models train on everyone else. Windows overlap and are
near-duplicates, so random splits would inflate scores. Hyperparameters
are tuned with `GridSearchCV` + `GroupKFold` *inside* the training
participants only. Results are mean +/- standard deviation over left-out
participants.

**Metrics:** macro F1 (primary), accuracy, per-class precision/recall,
row-normalized confusion matrix, **false-click rate** (non-click windows
predicted as a click), and inference time per window.

**Tasks:** `intent` (8 intents, all features) and `gaze_zone` (9 screen
zones, gaze + head features only, compared with the calibration alone).

**Outputs** (experiment name = `<task>_<synthetic|real>`):

| File | Content |
|---|---|
| `reports/results/<exp>_summary.csv` | mean / std of every metric per model |
| `reports/results/<exp>_folds.csv` | every metric for every left-out participant |
| `reports/results/<exp>_per_class.csv` | precision / recall / F1 per class and fold |
| `reports/results/<exp>_confusion.csv`, `_params.csv` | confusion counts, chosen hyperparameters |
| `reports/figures/<exp>_model_comparison.png` | macro F1 and false-click rate per model |
| `reports/figures/<exp>_confusion_<best>.png` | confusion matrix of the best model |
| `models/trained/<exp>.joblib` | best model retrained on all participants (for the demo) |

---

## Modality comparison (Phase 6)

```
python -m src.modeling.modality_comparison --synthetic --quick   # no tuning
python -m src.modeling.modality_comparison --synthetic           # with tuning (slow)
python -m src.modeling.modality_comparison                       # real data
```

Research question: does combining hand, face and gaze recognize intent
better, and reduce false clicks, compared with a single modality?

* **Early fusion:** 7 feature subsets selected by column prefix: `hand`,
  `face`, `gaze`, `hand+face`, `hand+gaze`, `face+gaze`, `all`. Every
  subset is evaluated with every classifier (leave-one-participant-out).
* **Late fusion:** one classifier per modality, then
  `late_avg` (average their probabilities) and `late_stack` (a logistic
  regression meta-classifier trained on *out-of-fold* probabilities).
* **Statistics:** paired Wilcoxon signed-rank test over participants,
  `all` vs each model's best single modality, for macro F1 and
  false-click rate. With *n* participants the smallest possible p-value is
  2 / 2^n (0.0625 for 5 people), so report the differences, not only p.
* **Feature importance:** random forest importance (top 20 columns) and
  grouped permutation importance on the best model, measured on the
  left-out participants. All statistics of one per-frame feature are
  shuffled together, because they are strongly correlated.

| Output | Content |
|---|---|
| `reports/results/<exp>_summary.csv` / `_folds.csv` | metrics per model x subset |
| `reports/results/<exp>_wilcoxon.csv` | all vs best single modality, differences and p-values |
| `reports/results/<exp>_rf_importance.csv`, `_permutation_importance.csv` | importance tables |
| `reports/figures/<exp>_heatmap.png` | macro F1 and false-click rate, models x feature sets |
| `reports/figures/<exp>_rf_importance.png`, `_permutation_importance.png` | top 20 features, colored by modality |

`<exp>` is `modality_synthetic` or `modality_real`.

---

## Next-action prediction (Phase 7)

```
python -m src.sequence.next_action --synthetic --quick   # seconds
python -m src.sequence.next_action --synthetic           # with tuning (~1-2 min)
python -m src.sequence.next_action                       # real sequence recordings
```

Uses the scripted **sequence tasks**. Every step boundary is a transition:
from the history (and the last second of behaviour), predict the next action.

| Method | Uses |
|---|---|
| `baseline` | how often each action comes next overall |
| `markov1` | P(next \| current), Laplace smoothing |
| `markov2` | P(next \| previous, current), smoothed toward `markov1` |
| `early_<model>_<features>` | window features of the last 1 s **before** the next action + the current action (one-hot); feature sets gaze / hand / face / all |
| `hybrid` | weighted product of `markov2` and the random-forest classifier; the weight is chosen on the training participants only |

Metrics (leave-one-participant-out): top-1, top-3, macro F1, and
**top-1 on ambiguous transitions**: those whose history is followed by
different actions in the data (e.g. after move -> right_click comes either
*move* or *cancel*). History alone must guess there; early features,
especially gaze moving to the next target, can tell them apart.

The feature window ends strictly before the next step's first frame, and
the task name is never a feature.

| Output | Content |
|---|---|
| `reports/results/<exp>_summary.csv`, `_folds.csv` | metrics per method (and per left-out participant) |
| `reports/results/<exp>_transitions.csv` | first-order transition matrix |
| `reports/figures/<exp>_transitions.png` | transition heatmap |
| `reports/figures/<exp>_comparison.png` | top-1 / top-3 / ambiguous accuracy per method |

`<exp>` is `next_action_synthetic` or `next_action_real`. An optional HMM
(`hmmlearn`) was not added: with one observed action per step, a
second-order Markov chain already captures the scripted structure.

---

## Live demo (Phase 8)

### 1. Train the demo model

```
python -m src.demo.train_demo              # from real recordings in data/processed
```

Trains on ALL available real data (one participant is enough; no
evaluation), and saves `models/trained/demo.joblib` with one intent model
per feature set (all / hand / face / gaze), the second-order Markov chain
and, with enough sequence data, a next-action classifier. Trained on one
person, it is a *personal* model. How well models generalize to new people
is measured by Phases 5-6, not by the demo.

### 2. Run it

```
python -m src.demo.live_demo --participant P01                 # webcam
python -m src.demo.live_demo --participant P01 --modality hand
python -m src.demo.live_demo --replay data/raw/P01_S1_<date>.parquet   # replay a recording
python -m src.demo.live_demo --participant P01 --record demo.mp4       # also save a video
```

`--participant` loads that person's gaze calibration for the gaze-zone grid.

The window shows the camera with landmarks, the smoothed intent with a
confidence bar, the three most likely intents, the 3x3 gaze-zone grid,
the top-3 next actions, and FPS. Keys: **1** all, **2** hand, **3** face,
**4** gaze, **q** quit. A replay also shows the true intent and prints how
often the display matched it.

**Smoothing:** a new intent is shown only after it wins a majority vote over
the last 5 predictions (~0.8 s) with average confidence >= 0.5.

### Is the demo model any good? (works with one participant)

```
python -m src.modeling.personal_check --participant P01
python -m src.modeling.personal_check --participant P01 --modality hand
```

Trains on some of the person's trials and tests on trials it never saw
(split by trial, never by window), then prints accuracy, per-intent recall
and the most common confusions, and saves a confusion matrix. High here
but poor live means live behaviour differs from the recordings; low here
means the recorded gestures themselves are hard to tell apart. This is a
within-person check, not the result for new users.

### 3. Optional: control the real mouse

```
pip install pyautogui
python -m src.demo.live_demo --participant P01 --control
```

Off by default. Safety rules: confidence >= 0.8, the intent must be shown
for 0.3 s before acting, one click per intent, 0.8 s between clicks, and a
drag is always released when the intent changes. `pyautogui.FAILSAFE` is
on: move the mouse quickly into a screen corner to stop it. On macOS,
allow Terminal under System Settings -> Privacy & Security -> Accessibility.
The fingertip moves the cursor inside the `active_box` part of the camera
view (configurable).

---

## Project structure

```
config.yaml           all tunable settings
scripts/              helper scripts (model download)
src/config.py         loads config.yaml
src/capture/          webcam + MediaPipe landmark detection
src/features/         per-frame and per-window features
src/calibration/      gaze -> screen mapping model + 9-point calibration app
src/collection/       recording apps (prompted trials, sequence tasks)
src/dataset/          raw recording format, synthetic data, dataset builder
src/modeling/         classifiers, leave-one-participant-out training, evaluation, modality comparison
src/sequence/         Markov chains and next-action prediction
src/demo/             live demo: demo-model training, real-time logic, overlay, app
models/               downloaded and trained models (not in git)
data/                 calibration, raw recordings, feature tables (not in git)
reports/              result tables and figures
tests/                unit tests (run with: pytest)
```
