# PROJECT SPEC — Multimodal Pointer-Intent Recognition & Next-Action Prediction

You are helping me build a **pattern recognition course project**. I am a beginner in pattern recognition and will study this codebase step by step afterwards, so **readability and explanation matter as much as working code**. Read this entire spec before writing anything.

---

## 0. How you (Claude Code) must work

1. **Work in phases** (Section 10). At the end of each phase: run the tests, summarize what was built, list the commands I should run myself, and **STOP and wait for my confirmation** before starting the next phase.
2. **You cannot use my webcam.** For anything needing a camera, write the code, test the logic with unit tests and the synthetic data generator (Section 9), and tell me exactly which command to run to verify it on my machine.
3. **Keep code beginner-readable:** small functions, type hints, docstrings that explain the *pattern recognition concept* behind the code (e.g., why we normalize landmarks), not just what the code does. No clever one-liners.
4. **No hard-coded magic numbers:** all tunable parameters live in `config.yaml`.
5. **Do not over-engineer.** Classical ML with scikit-learn is the core. Deep learning is optional stretch work only (Phase 9).
6. If any MediaPipe API detail, landmark index, or model URL in this spec is wrong or outdated, **check the official MediaPipe documentation, use the correct version, and tell me what you changed.**

---

## 1. Project goal

The user sits in front of a computer screen. A webcam observes their **eye gaze, facial expression/head movement, and hand/finger gestures**. The system must:

1. **Classify pointer intent:** what the user wants the computer pointer to do (8 classes, Section 2).
2. **Estimate gaze target:** which of 9 screen zones (3×3 grid) the user is looking at.
3. **Predict the next action:** from the sequence of recent actions and features, predict the user's likely next pointer action.
4. **Compare classifiers:** KNN, SVM, Random Forest, and others.
5. **Compare modalities:** hand-only, face-only, gaze-only, all pairs, and all combined, to test whether combining modalities improves recognition and reduces false clicks (the "Midas touch" problem: looking at something ≠ wanting to click it).

The core contribution is **recognition and comparison**. Controlling the real OS cursor is an optional demo feature only.

---

## 2. Intent classes (fixed)

| ID | Label | Hand | Eyes | Face/Head |
|---|---|---|---|---|
| 0 | `idle` | Relaxed / resting / out of frame | Wandering | Neutral |
| 1 | `move` | Index finger pointing, moving | Fixed on target | Neutral |
| 2 | `left_click` | Quick thumb–index pinch | Fixed on target | Neutral / slight nod |
| 3 | `right_click` | Quick thumb–middle pinch | Fixed on target | Neutral |
| 4 | `scroll` | Index + middle extended, moving up/down | Moving along page | Neutral |
| 5 | `drag` | Thumb–index pinch held while moving | Following object | Focused |
| 6 | `cancel` | Open palm facing camera ("stop") | Any | Head shake and/or frown |
| 7 | `confused` | Hovering / hesitant / hand near face | Gaze jumping between zones | Raised or furrowed brows |

Scroll direction (up/down) is NOT a separate class: derive it from the sign of vertical fingertip velocity.

**Gaze zones:** 3×3 grid, zones numbered 0–8 left-to-right, top-to-bottom.

---

## 3. Tech stack

- Python **3.11** (verify MediaPipe compatibility; adjust if needed and tell me)
- `opencv-python`, `mediapipe` (**Tasks API**: `HandLandmarker`, `FaceLandmarker`), `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `matplotlib`, `seaborn`, `pyyaml`, `joblib`, `pytest`
- Optional: `pyautogui` (demo cursor control), `hmmlearn` (HMM), `torch` (LSTM stretch)
- Model files: `hand_landmarker.task` and `face_landmarker.task`, downloaded by a script into `models/mediapipe/` (official URLs under `https://storage.googleapis.com/mediapipe-models/...`, verify against docs)
- FaceLandmarker options: `output_face_blendshapes=True`, `output_facial_transformation_matrixes=True`, running mode `VIDEO`, `num_faces=1`. HandLandmarker: `num_hands=1` (dominant hand), running mode `VIDEO`.

---

## 4. Repository structure

```
intent-pointer/
├── README.md
├── requirements.txt
├── config.yaml
├── scripts/
│   └── download_models.py
├── models/
│   ├── mediapipe/              # .task files (gitignored)
│   └── trained/                # saved sklearn pipelines (gitignored)
├── data/
│   ├── calibration/            # per-participant gaze calibration
│   ├── raw/                    # per-session raw landmark recordings (parquet)
│   └── processed/              # windowed feature tables (parquet/CSV)
├── reports/
│   ├── figures/
│   └── results/
├── src/
│   ├── __init__.py
│   ├── config.py               # loads config.yaml
│   ├── capture/
│   │   ├── landmarker.py       # wraps Hand+Face landmarkers → one FrameLandmarks object per frame
│   │   └── webcam_test.py      # live view with landmarks drawn + FPS
│   ├── calibration/
│   │   └── gaze_calibration.py # 9-point calibration → gaze-to-screen mapping
│   ├── features/
│   │   ├── hand_features.py
│   │   ├── face_features.py
│   │   ├── gaze_features.py
│   │   ├── frame_features.py   # combines per-frame features
│   │   └── window_features.py  # sliding windows → temporal statistics
│   ├── collection/
│   │   ├── prompted_recorder.py   # screen-prompted labeled recording app
│   │   └── sequence_tasks.py      # scripted multi-step tasks for next-action data
│   ├── dataset/
│   │   ├── build_dataset.py       # raw sessions → feature table
│   │   └── synthetic.py           # synthetic data generator for testing
│   ├── modeling/
│   │   ├── classifiers.py         # model zoo + hyperparameter grids
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── modality_comparison.py
│   ├── sequence/
│   │   ├── markov.py              # transition matrices
│   │   └── next_action.py         # next-action predictors + evaluation
│   └── demo/
│       └── live_demo.py
└── tests/
    ├── test_hand_features.py
    ├── test_face_features.py
    ├── test_gaze_features.py
    ├── test_window_features.py
    ├── test_markov.py
    └── test_pipeline_synthetic.py
```

All scripts runnable as `python -m src.<package>.<module>` with `argparse` and `--help`.

---

## 5. Feature engineering

Every feature column name MUST start with a modality prefix: `hand_`, `face_`, or `gaze_`. Modality subsets for experiments are selected purely by prefix. Metadata columns use `meta_`.

### 5.1 Per-frame hand features (`hand_features.py`)
- **Normalization:** translate all 21 landmarks so the wrist (0) is the origin; scale by the wrist→middle-finger-MCP (9) distance. Explain in a docstring why: removes dependence on hand position and distance from camera.
- Normalized x, y, z of all 21 landmarks (63 values)
- Fingertip-to-wrist distances (tips 4, 8, 12, 16, 20)
- Thumb-tip-to-other-fingertip distances (pinch distances: 4↔8, 4↔12, 4↔16, 4↔20)
- Finger bend angle at each PIP/IP joint (5 angles, degrees)
- Finger-extended flags (5 binary)
- Palm normal vector (from wrist, index MCP, pinky MCP) → which way the palm faces
- Raw (un-normalized, image-space) index fingertip position (needed for velocity)
- `hand_present` flag. If no hand is detected, fill hand features with 0 and set `hand_present=0`.

### 5.2 Per-frame face features (`face_features.py`)
- All 52 MediaPipe blendshape scores (e.g., `browInnerUp`, `browDownLeft`, `mouthSmileLeft`, `eyeBlinkLeft`) → `face_bs_<name>`
- Head pose yaw, pitch, roll (degrees) from the facial transformation matrix
- Eye aspect ratio (each eye), mouth aspect ratio
- `face_present` flag, same fill rule as hands

### 5.3 Per-frame gaze features (`gaze_features.py`)
- Iris center (FaceLandmarker iris landmarks, 468–477; verify indices) relative to eye corners and lids → horizontal and vertical gaze ratio per eye, plus their average
- Combine with head yaw/pitch (gaze direction depends on both eyes and head)
- **Calibrated screen point:** apply the participant's calibration mapping (Section 6) → estimated screen x, y (normalized 0–1) and zone (0–8)
- `gaze_valid` flag (false when blinking or no face)

### 5.4 Window (temporal) features (`window_features.py`)
Sliding windows over the per-frame sequence. Defaults in config: window = 30 frames (~1 s at 30 fps), stride = 5 frames.

For each per-frame feature: mean, std, min, max, last − first.

Plus motion/temporal features:
- `hand_index_speed_mean/max`, `hand_index_accel_mean`, `hand_path_length`
- `hand_move_dir_x/y` (unit vector of net movement), `hand_vertical_velocity_mean` (sign → scroll direction)
- `hand_pinch_index_min`, `hand_pinch_index_duration` (frames below pinch threshold), `hand_pinch_events` (count of closing transitions)
- Same pinch features for thumb–middle
- `face_head_nod_score` (pitch std + zero-crossings of pitch velocity), `face_head_shake_score` (same on yaw)
- `gaze_dispersion` (spread of gaze points), `gaze_fixation_ratio` (fraction of frames in the most common zone), `gaze_zone_changes`, `gaze_zone_mode`
- `hand_present_ratio`, `face_present_ratio`

**Window labeling:** a window gets the trial's intent label only if ≥ 70% of its frames lie inside the trial's "active" recording period (configurable); otherwise it is discarded.

---

## 6. Gaze calibration (`gaze_calibration.py`)

- Fullscreen window shows dots at 9 positions (the 3×3 zone centers), one at a time. Participant looks at each for ~2 s; discard the first 0.5 s per dot.
- Fit a mapping from (gaze ratios + head yaw/pitch) → screen (x, y) with a 2nd-order polynomial regression (`PolynomialFeatures` + `Ridge`).
- Report calibration error (mean distance in normalized screen units) and per-zone accuracy on a quick validation pass.
- Save per participant to `data/calibration/<participant_id>.joblib`.
- Docstring must explain that webcam gaze is **coarse**, which is why we use 9 zones and not exact pixels.

---

## 7. Data collection (`prompted_recorder.py`, `sequence_tasks.py`)

### 7.1 Prompted single-intent trials
- Ask for participant ID → run calibration if none exists for this participant.
- Fullscreen OpenCV window. For each trial: show target circle in a random zone + instruction text (e.g., "LEFT CLICK the circle", "Look confused / search the screen", "Rest / look away" for idle).
- Timeline per trial: 1.5 s "get ready" countdown → 3 s active recording → 1 s rest. All durations in config.
- Trials randomized and balanced: default 10 reps × 8 intents per session; keys: SPACE = pause, R = redo last trial, Q = quit and save.
- Save **raw per-frame landmarks** (not just features, so feature engineering can be re-run later) to `data/raw/<participant>_<session>_<timestamp>.parquet` with columns: `meta_participant`, `meta_session`, `meta_trial`, `meta_frame`, `meta_timestamp_ms`, `meta_phase` (ready/active/rest), `meta_intent`, `meta_target_zone`, plus landmark arrays and blendshapes.

### 7.2 Scripted sequence tasks (for next-action prediction)
Multi-step tasks shown as a sequence of prompts that the participant performs continuously, e.g.:
- move → left_click → idle
- move → left_click → drag → idle
- scroll → move → right_click → cancel
- move → confused → move → left_click
- move → left_click → confused → cancel

Define ~6–8 tasks in config, each repeated several times in shuffled order. Record per-step boundaries so the action sequence and timing are known.

### 7.3 Recommended data amount (put in README)
≥ 5 participants (more is better), ≥ 10 reps per intent per participant, consistent lighting; record glasses yes/no in session metadata.

---

## 8. Modeling, evaluation, experiments

### 8.1 Classifiers (`classifiers.py`)
Every model is an sklearn `Pipeline(StandardScaler → classifier)`, except tree models (no scaler needed; explain why in a comment). Model zoo with small, sensible grids:
- `DummyClassifier` (most_frequent): baseline every result is compared against
- KNN (k ∈ {3, 5, 7, 11}, weights ∈ {uniform, distance})
- SVM RBF (C ∈ {0.1, 1, 10, 100}, gamma ∈ {scale, 0.01, 0.001}), `probability=True`
- Linear SVM / Logistic Regression
- Random Forest (n_estimators ∈ {100, 300}, max_depth ∈ {None, 10, 20})
- Gaussian Naive Bayes
- HistGradientBoosting
- MLPClassifier (small, one hidden layer)

### 8.2 Evaluation protocol (`train.py`, `evaluate.py`): critical
- **Split by participant, never by frame or window.** Use Leave-One-Participant-Out (`LeaveOneGroupOut`, groups = `meta_participant`). Explain in a docstring why random splits inflate accuracy (adjacent windows are near-duplicates).
- Hyperparameter tuning **nested inside** the training participants only (`GridSearchCV` with `GroupKFold`).
- Metrics: accuracy, **macro F1** (primary), per-class precision/recall, confusion matrix (normalized), **false-click rate** = fraction of non-click windows (`idle`, `move`, `confused`, `scroll`) predicted as `left_click` or `right_click`, and inference time per window (ms).
- Report mean ± std across folds.
- Save `reports/results/<experiment>.csv` and figures in `reports/figures/`.
- Separate task: **gaze zone classification** (9 classes) with the same protocol, using gaze (+ head pose) features only.

### 8.3 Modality comparison (`modality_comparison.py`)
- Feature subsets by prefix: `hand`, `face`, `gaze`, `hand+face`, `hand+gaze`, `face+gaze`, `all`.
- **Early fusion:** concatenate features → one classifier.
- **Late fusion:** one classifier per modality → average predicted probabilities (and optionally a stacking meta-classifier trained on out-of-fold probabilities).
- Run every subset × every classifier. Output a results table (macro F1 and false-click rate) and a heatmap figure (classifiers × modality subsets).
- Paired comparison across folds (Wilcoxon signed-rank) for `all` vs best single modality; report p-values with an honest note about small sample size.
- Feature importance: Random Forest importances + permutation importance on the best model; plot top 20 features, colored by modality.

---

## 9. Next-action prediction (`markov.py`, `next_action.py`)

Using the scripted sequence data:
1. **Baseline:** always predict the most frequent next action.
2. **First-order Markov chain:** transition matrix P(next | current) with Laplace smoothing; plot it as a heatmap.
3. **Second-order Markov chain:** P(next | previous two).
4. **Feature-based early prediction:** classifier whose input = window features from the last ~1 s *before* the next action starts + one-hot of current action. Rationale (docstring): eyes typically reach the target before the hand moves, so gaze features may predict the next action early.
5. **Hybrid:** combine Markov prior and classifier probabilities (weighted product or logistic stacking).
6. Optional: HMM (`hmmlearn`).

Metrics: top-1 and top-3 accuracy, macro F1, using Leave-One-Participant-Out. Results table + figure comparing all methods.

### Synthetic data generator (`synthetic.py`)
Generates fake raw sessions with plausible, class-dependent landmark patterns and noise (e.g., small pinch distance for clicks, open palm for cancel, yaw oscillation for cancel, high gaze dispersion for confused) for multiple fake participants, including sequence tasks. Purpose: test the entire pipeline end to end without a webcam. Document clearly that results on synthetic data mean nothing scientifically.

---

## 10. Live demo (`live_demo.py`)

- Webcam → landmarks → per-frame features → rolling window → best saved model.
- Smoothing: majority vote over last N predictions + confidence threshold (config) before displaying a new intent.
- On-screen overlay: landmarks, predicted intent + confidence bar, 3×3 grid with gaze zone highlighted, predicted next action (top-3 with probabilities), FPS.
- `--control` flag (OFF by default): uses `pyautogui` to actually move/click/scroll, with `pyautogui.FAILSAFE=True`, a high confidence threshold, and a minimum hold time before clicking. Print a safety warning on startup.
- `--modality {hand,face,gaze,all}` flag to demo how each modality alone performs.

---

## 11. Build phases (STOP after each and wait for me)

| Phase | Build | Verify |
|---|---|---|
| 1 | Repo skeleton, `requirements.txt`, `config.yaml`, `config.py`, `download_models.py`, `landmarker.py`, `webcam_test.py`, README setup section | Tell me commands to install, download models, and run the webcam test |
| 2 | Hand, face, gaze per-frame features + unit tests with hand-crafted landmark arrays | `pytest` passes |
| 3 | `window_features.py` + `synthetic.py` + `build_dataset.py` | Synthetic sessions → feature table; tests pass |
| 4 | Gaze calibration + prompted recorder + sequence tasks | I run calibration and record one short test session |
| 5 | Classifiers, training, evaluation (LOPO, metrics, plots) | Runs end to end on synthetic data |
| 6 | Modality comparison + feature importance | Results table and heatmap generated (synthetic) |
| 7 | Markov chains + next-action prediction | Results generated (synthetic) |
| 8 | Live demo | I run it on my machine |
| 9 | README completion, `reports/REPORT_TEMPLATE.md` (intro, method, features, protocol, results tables, discussion of Midas touch and webcam-gaze limitations), optional LSTM stretch | Final review |

At the end of each phase, also give me a short **"Concepts in this phase"** list (3–6 bullet points) so I know what to study.

---

## 12. Quality bar

- `pytest` passes at every phase.
- Every script has `--help`.
- Seeds fixed for reproducibility (`random_state` from config).
- No data leakage: scaler and tuning fit only on training participants within each fold.
- README documents: setup, data collection protocol, how to run each stage, and how to reproduce every figure.

**Begin with Phase 1 only.**
