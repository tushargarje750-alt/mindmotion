# MindMotion App — gesture control

A small application built on top of the course project: **left click, right
click and scroll** with hand gestures from the webcam. You point with your
trackpad as usual (or, with `--move`, with your hand); gestures do the
clicking and scrolling. Back to the [main README](README.md).

The course project itself is unchanged (git tag `v1-course-project`). The app
only adds new files: `app.yaml`, `src/app/`, `tests/test_app.py` and this
file (tags `v2-with-app` and `v3-with-move`).

## Gestures

| Action | Gesture |
|---|---|
| Left click | Quick pinch thumb + **index**, then release |
| Right click | Quick pinch thumb + **middle**, then release |
| Scroll | Index + middle finger up. Hold still briefly (that height = neutral), then move the fingers **up** to scroll up, **down** to scroll down. Further = faster; back to neutral = stop. Curl the fingers to finish. |
| Arm / pause | Open palm toward the camera for 1 second (once per palm), or press **Enter in Terminal** (`q` + Enter quits) |

| Move cursor (optional, `--move`) | Move your hand: the cursor follows the palm like a trackpad in the air. Slow = precise, fast = far. It stays still while you pinch or scroll. |

Holding a pinch longer than 0.6 s is **not** a click.

## How it decides

* **Geometry decides WHEN.** The thumb-to-fingertip distance is checked on every
  frame. A pinch counts when it closes below the person's *close* threshold and
  opens again above the higher *open* threshold (hysteresis: no double clicks from
  noise). Which finger touched the thumb picks the button.
* **The classifier decides WHETHER.** The click is performed only if the trained
  model recently said "clicking" (P(left_click) + P(right_click) >= `click.gate`).
  A pinch while moving, resting or scrolling is ignored (the Midas-touch guard).
* **Scroll** starts when the model says "scroll" for 0.3 s AND two fingers are up,
  then works like a joystick around the neutral height.

## Setup (once per person)

```
python -m src.app.calibrate_pinch --participant P01
```
Starts by itself once your open hand is visible for 1 s (3-2-1 countdown; no key needed). About 15 s: open hand, point, pinch index (hold), pinch middle (hold). Saves
`data/app/pinch/P01.json`. Without it, default thresholds are used.

The app uses the demo model (`python -m src.demo.train_demo`) and the person's gaze
calibration.

## Run

```
python -m src.app.run_app --participant P01            # DRY RUN: shows and logs, never clicks
pip install pyautogui                                   # once, for live mode
python -m src.app.run_app --participant P01 --live     # really clicks and scrolls
python -m src.app.run_app --replay data/raw/P01_S1_<date>.parquet   # test on a recording
```

The app starts **paused**. Arm with an open palm (1 s) or Enter in Terminal. (On macOS the OpenCV window often ignores key presses, so Terminal is the reliable way.) Clicks land where the cursor
is, so keep the cursor over the app you want to control, not over the app window.

**Safety:** dry run by default; starts paused; one palm toggles once; mouse into a
screen corner = emergency stop (pyautogui failsafe, the app pauses); Ctrl+C in
Terminal quits. macOS: allow Terminal under System Settings → Privacy & Security →
Accessibility, or live clicks silently do nothing.

## Moving the cursor with your hand (experimental)

```
python -m src.app.run_app --participant P01 --move            # dry run
python -m src.app.run_app --participant P01 --move --live     # really moves the cursor
```
Off by default: without `--move` the app behaves exactly as before and you point with
the trackpad. It is relative (hand movement moves the cursor from where it is), so
there are no jumps; drop your hand out of view to "lift off" and reposition. Expect it
to be fine for large targets and hard for small ones: a 30 fps webcam cannot match a
trackpad. Tuning: `move.*` in `app.yaml` (`gain_slow`/`gain_fast` = speed,
`min_cutoff` = steadiness, `invert_x`/`invert_y` if a direction is wrong).

## Status bar

`PAUSED` / `ARMED - DRY RUN` / `ARMED - LIVE`; the click gate value with its
threshold; pinch meters for index (left) and middle (right) with the close/open
marks (green = closed); the scroll joystick with dead zone; the last action.

## Logs and evaluation

Every session writes `data/app/logs/<participant>_<mode>_<date>.csv` (clicks,
scrolls, rejected clicks with their gate value, arm/pause). A summary is printed
when the app closes. Suggested functional test per person: 20 left clicks,
20 right clicks, 10 scrolls, then 2 minutes of normal activity without clicking;
count successes, wrong buttons, false actions per minute.

## Settings (`app.yaml`)

`click.gate` (stricter = fewer accidental clicks, more missed ones), `pinch.*`
(timing and default thresholds), `scroll.*` (dead zone, speed, `invert` if the
direction feels wrong), `toggle.*`, `window.*` (size and position).
