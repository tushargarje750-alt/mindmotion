"""Generate FAKE recordings so the whole pipeline can be tested without a webcam.

!!! Results on synthetic data mean NOTHING scientifically. !!!
The fake people below behave exactly the way this file says they behave,
so a classifier that "recognizes" them only rediscovers the rules written
here. Synthetic data exists for one reason: to check that every stage of
the code (features, windows, training, evaluation, plots) runs end to end
and produces sensible-looking output before real data exists.

What gets generated
-------------------
For each fake participant (with their own hand size, handedness, face
position, noise level and habits):

1. ``<P>_S1_trials.parquet``   - single-intent trials: get ready -> act -> rest
2. ``<P>_S2_sequence.parquet`` - scripted multi-step tasks (for Phase 7)
3. ``calibration/<P>.joblib``  - a gaze calibration fitted on a fake
   9-dot calibration, using the same code as the real calibration.

Files have exactly the same format as real recordings (see raw_format.py).

How each intent looks (the patterns the classifiers should find):

=============  ================================  ==================  ====================
intent         hand                              eyes                face / head
=============  ================================  ==================  ====================
idle           resting or out of frame           wandering           neutral
move           pointing, travelling to target    on target (early)   neutral
left_click     thumb-index pinch closes briefly  on target           sometimes a small nod
right_click    thumb-middle pinch closes briefly on target           neutral
scroll         two fingers, moving up/down       drifting vertically neutral
drag           pinch held while travelling       following the hand  eyes squinted (focus)
cancel         open palm facing the camera       on target           head shake and/or frown
confused       relaxed hand near the face        jumping zones       raised/furrowed brows
=============  ================================  ==================  ====================

The shape constants below (finger lengths, shake speed, ...) only describe
the fake people; they are not tunable experiment parameters, so they live
here as named constants rather than in config.yaml.

Run::

    python -m src.dataset.synthetic                 # uses config.yaml defaults
    python -m src.dataset.synthetic --participants 3 --reps 2
"""

from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.calibration.gaze_mapping import fit_gaze_mapping, save_calibration
from src.capture.landmarker import NUM_FACE_LANDMARKS, FrameLandmarks
from src.config import load_config, project_path
from src.dataset.raw_format import frame_to_raw_columns, save_session
from src.features.face_features import BLENDSHAPE_NAMES, LEFT_EYE_EAR, RIGHT_EYE_EAR
from src.features.gaze_features import (
    CALIBRATION_INPUT_NAMES,
    LEFT_EYE_CORNERS,
    LEFT_EYE_LIDS,
    LEFT_IRIS_CENTER,
    RIGHT_EYE_CORNERS,
    RIGHT_EYE_LIDS,
    RIGHT_IRIS_CENTER,
    extract_gaze_features,
)

# ======================================================================
# Constants describing the fake people
# ======================================================================

# --- Hand geometry: a RIGHT hand, palm facing the camera, in pixels
# relative to the wrist (x right, y down, z towards the camera = negative).
# Seen by a camera that faces the user, a right hand's thumb points to the
# image's right.
FINGER_MCP = {"index": (25, -90), "middle": (0, -100), "ring": (-25, -92), "pinky": (-45, -80)}
FINGER_LENGTHS = {
    "index": (40, 30, 25), "middle": (45, 33, 27),
    "ring": (40, 30, 25), "pinky": (30, 22, 18),
}
FINGER_START_INDEX = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
# Bend at (PIP, DIP) in degrees: 0 = straight.
BEND = {"straight": (5.0, 5.0), "half": (60.0, 40.0), "curled": (100.0, 70.0), "pinching": (30.0, 30.0)}
THUMB_CMC = (30.0, -20.0, 0.0)
THUMB_MCP = (50.0, -45.0, 0.0)
THUMB_IP_OPEN, THUMB_TIP_OPEN = (65.0, -70.0, 0.0), (80.0, -95.0, 0.0)
THUMB_IP_FOLDED, THUMB_TIP_FOLDED = (40.0, -60.0, -15.0), (30.0, -50.0, -30.0)
THUMB_IP_RELAXED, THUMB_TIP_RELAXED = (55.0, -58.0, -8.0), (55.0, -80.0, -15.0)

# --- Face geometry, pixels relative to the face center (person's right
# eye appears on the image's LEFT because the camera faces the person).
EYE_HALF_WIDTH, EYE_HALF_HEIGHT = 20.0, 7.0
RIGHT_EYE_CENTER, LEFT_EYE_CENTER = (-55.0, -20.0), (55.0, -20.0)
MOUTH_HALF_WIDTH, MOUTH_Y = 30.0, 60.0
MOUTH_OPEN_PX = 30.0               # extra lip gap at jawOpen = 1

# --- Behaviour
FPS_DEFAULT = 30
BLINK_EVERY_SECONDS = 3.5
BLINK_FRAMES = 4
FACE_DETECTION_RATE = 0.985        # fraction of frames where the face is found
EYE_LEAD_FRAMES = 12               # eyes move to the next target this early (sequences)
SHAKE_AMPLITUDE_DEG, SHAKE_HZ = 14.0, 2.5
NOD_DEPTH_DEG = 7.0
CLICK_CLOSE_FRAMES, CLICK_HOLD_FRAMES = 3, 5
HEAD_SHARE_OF_GAZE = (0.3, 0.6)    # how much of looking around is done with the head
CALIBRATION_FRAMES_PER_DOT, CALIBRATION_SKIP_FRAMES = 45, 15


# ======================================================================
# Participants
# ======================================================================


@dataclass
class Participant:
    """One fake person with their own body and habits."""

    pid: str
    rng: np.random.Generator
    handedness: str
    hand_scale: float
    rest_wrist: np.ndarray            # normalized image position of the resting wrist
    face_center: np.ndarray           # pixels
    face_center_norm: np.ndarray      # same point, normalized 0..1
    face_scale: float
    eye_gain: float
    head_share: float
    head_offset: np.ndarray           # habitual yaw, pitch, roll (degrees)
    noise: float
    glasses: bool
    shakes_head: float                # probability of shaking the head on cancel
    nods_on_click: bool
    raises_brows_when_confused: bool
    baseline_blendshapes: dict[str, float] = field(default_factory=dict)


def make_participant(index: int, settings: dict[str, Any], seed: int) -> Participant:
    """Create fake participant number ``index`` with random but fixed traits."""
    rng = np.random.default_rng(seed + 1000 * index)
    left = rng.random() < settings["left_handed_fraction"]
    rest_x = 0.62 if left else 0.38   # user's right hand appears on the image's left
    width, height = settings["image_width"], settings["image_height"]
    face_center = np.array([width / 2 + rng.normal(0, 40), 0.42 * height + rng.normal(0, 25)])
    return Participant(
        pid=f"SYN{index + 1:02d}",
        rng=rng,
        handedness="Left" if left else "Right",
        hand_scale=float(rng.uniform(0.85, 1.2)),
        rest_wrist=np.array([rest_x + rng.normal(0, 0.03), 0.85]),
        face_center=face_center,
        face_center_norm=face_center / np.array([width, height]),
        face_scale=float(rng.uniform(0.85, 1.15)),
        eye_gain=float(rng.uniform(0.8, 1.2)),
        head_share=float(rng.uniform(*HEAD_SHARE_OF_GAZE)),
        head_offset=rng.normal(0, [4.0, 4.0, 2.0]),
        noise=float(settings["noise_level"] * rng.uniform(0.7, 1.3)),
        glasses=bool(rng.random() < 0.3),
        shakes_head=float(rng.uniform(0.5, 1.0)),
        nods_on_click=bool(rng.random() < 0.6),
        raises_brows_when_confused=bool(rng.random() < 0.6),
        baseline_blendshapes={name: float(rng.uniform(0, 0.08)) for name in BLENDSHAPE_NAMES},
    )


# ======================================================================
# Building one hand pose
# ======================================================================


def finger_points(name: str, bend: str) -> list[np.ndarray]:
    """MCP, PIP, DIP and tip of one finger.

    The finger starts pointing up (-y). Bending rotates the next bone
    towards the camera (-z), so the angle at the PIP joint becomes
    180 - bend degrees.
    """
    mcp = np.array([*FINGER_MCP[name], 0.0])
    first, second, third = FINGER_LENGTHS[name]
    bend_pip, bend_dip = np.radians(BEND[bend])
    up = np.array([0.0, -1.0, 0.0])
    after_pip = np.array([0.0, -np.cos(bend_pip), -np.sin(bend_pip)])
    after_dip = np.array([0.0, -np.cos(bend_pip + bend_dip), -np.sin(bend_pip + bend_dip)])
    pip = mcp + first * up
    dip = pip + second * after_pip
    tip = dip + third * after_dip
    return [mcp, pip, dip, tip]


def hand_pose(kind: str, pinch: float = 0.0) -> np.ndarray:
    """(21, 3) pixel coordinates of a right hand, palm facing the camera.

    kinds: open, point, two, relaxed, pinch_index, pinch_middle.
    ``pinch`` (0..1) moves the thumb tip towards the pinching fingertip.
    """
    bends = {
        "open": dict(index="straight", middle="straight", ring="straight", pinky="straight"),
        "point": dict(index="straight", middle="curled", ring="curled", pinky="curled"),
        "two": dict(index="straight", middle="straight", ring="curled", pinky="curled"),
        "relaxed": dict(index="half", middle="half", ring="half", pinky="half"),
        # left-click pinch looks like an "OK" sign: the other fingers stay up
        "pinch_index": dict(index="pinching", middle="straight", ring="straight", pinky="straight"),
        "pinch_middle": dict(index="curled", middle="pinching", ring="half", pinky="half"),
    }[kind]

    points = np.zeros((21, 3))
    for finger, bend in bends.items():
        start = FINGER_START_INDEX[finger]
        points[start:start + 4] = finger_points(finger, bend)

    points[1], points[2] = THUMB_CMC, THUMB_MCP
    if kind == "open":
        points[3], points[4] = THUMB_IP_OPEN, THUMB_TIP_OPEN
    elif kind == "relaxed":
        points[3], points[4] = THUMB_IP_RELAXED, THUMB_TIP_RELAXED
    elif kind in ("point", "two"):
        points[3], points[4] = THUMB_IP_FOLDED, THUMB_TIP_FOLDED
    else:  # pinching: thumb tip slides from open towards the fingertip
        target_tip = points[8] if kind == "pinch_index" else points[12]
        tip = (1 - pinch) * np.array(THUMB_TIP_OPEN) + pinch * target_tip
        points[4] = tip
        points[3] = (np.array(THUMB_MCP) + tip) / 2 + np.array([8.0, 0.0, -5.0])
    return points


def rotate(points: np.ndarray, yaw_deg: float, tilt_deg: float) -> np.ndarray:
    """Turn the hand around its vertical axis (yaw) and tip it forward (tilt).

    yaw 0 = palm faces the camera, 180 = back of the hand faces the camera.
    """
    yaw, tilt = np.radians(yaw_deg), np.radians(tilt_deg)
    around_y = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    around_x = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    return points @ (around_x @ around_y).T


# ======================================================================
# Behaviour of one segment (= one intent for some frames)
# ======================================================================


@dataclass
class Segment:
    """Frame-by-frame plan for one stretch of behaviour (all arrays length n)."""

    hand_present: np.ndarray
    pose: list[str]
    pinch: np.ndarray
    palm_yaw: np.ndarray
    wrist: np.ndarray                 # (n, 2) normalized image coordinates
    gaze: np.ndarray                  # (n, 2) screen point the person looks at
    head_extra: np.ndarray            # (n, 3) added yaw, pitch, roll
    expression: dict[str, np.ndarray]


@dataclass
class MotionState:
    """Where the hand is and which target is active, carried between segments."""

    wrist: np.ndarray
    target_zone: int


def zone_center(zone: int) -> np.ndarray:
    row, column = divmod(zone, 3)
    return np.array([(column + 0.5) / 3, (row + 0.5) / 3])


def hand_position_for(person: Participant, screen_point: np.ndarray) -> np.ndarray:
    """Where the wrist goes when pointing at a screen point.

    Moving the hand to the user's right moves it LEFT in the camera image.
    """
    x = person.rest_wrist[0] - 0.25 * (screen_point[0] - 0.5)
    y = 0.58 + 0.22 * (screen_point[1] - 0.5)
    return np.array([x, y])


def smoothstep(u: np.ndarray) -> np.ndarray:
    """0 -> 1 with zero speed at both ends, like a natural reach."""
    u = np.clip(u, 0, 1)
    return 3 * u**2 - 2 * u**3


def empty_segment(n: int, person: Participant, state: MotionState) -> Segment:
    rng = person.rng
    return Segment(
        hand_present=np.ones(n, dtype=bool),
        pose=["relaxed"] * n,
        pinch=np.zeros(n),
        palm_yaw=np.full(n, 120.0 + rng.normal(0, 15)),
        wrist=np.tile(state.wrist, (n, 1)),
        gaze=np.tile(zone_center(max(state.target_zone, 4)), (n, 1)),
        head_extra=np.zeros((n, 3)),
        expression={},
    )


def wander(n: int, rng: np.random.Generator, start: np.ndarray, step: float) -> np.ndarray:
    """A slow random walk (used for idle eyes and a drifting hand)."""
    steps = rng.normal(0, step, size=(n, 2))
    return start + np.cumsum(steps, axis=0)


def pinch_pulse(n: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Pinch amount over time for ONE quick click: open -> closed -> open."""
    pinch = np.zeros(n)
    centre = int(rng.integers(int(0.3 * n), int(0.6 * n)))
    close, hold = CLICK_CLOSE_FRAMES, CLICK_HOLD_FRAMES + int(rng.integers(0, 3))
    for offset in range(close):
        level = (offset + 1) / close
        pinch[min(n - 1, centre - close + offset)] = level
        pinch[min(n - 1, centre + hold + close - 1 - offset)] = level
    pinch[centre:min(n, centre + hold)] = 1.0
    return pinch, centre


def segment_for(
    intent: str, n: int, person: Participant, state: MotionState, fps: int
) -> Segment:
    """Plan ``n`` frames of the given intent, starting from ``state``."""
    rng = person.rng
    seg = empty_segment(n, person, state)
    t = np.arange(n) / fps
    target = zone_center(state.target_zone) if state.target_zone >= 0 else zone_center(4)
    jitter = rng.normal(0, 0.004, size=(n, 2))

    if intent in ("idle", "ready", "rest"):
        seg.hand_present[:] = rng.random() < (0.35 if intent == "idle" else 0.6)
        seg.wrist = wander(n, rng, person.rest_wrist, 0.002)
        seg.palm_yaw[:] = rng.uniform(60, 150)
        if intent == "idle":
            seg.gaze = wander(n, rng, rng.uniform(-0.2, 1.2, size=2), 0.03)
        else:  # reading the instructions in the screen centre, then the target
            seg.gaze = np.tile(zone_center(4), (n, 1))
            seg.gaze[n // 2:] = target

    elif intent == "move":
        end = hand_position_for(person, target)
        progress = smoothstep(t / (0.7 * t[-1] if n > 1 else 1))[:, None]
        seg.wrist = state.wrist + (end - state.wrist) * progress + jitter
        seg.pose = ["point"] * n
        seg.gaze = np.tile(target, (n, 1))

    elif intent in ("left_click", "right_click"):
        seg.wrist = hand_position_for(person, target) + jitter
        seg.pose = ["pinch_index" if intent == "left_click" else "pinch_middle"] * n
        seg.pinch, centre = pinch_pulse(n, rng)
        seg.gaze = np.tile(target, (n, 1))
        if intent == "left_click" and person.nods_on_click:
            seg.head_extra[:, 1] = -NOD_DEPTH_DEG * np.exp(-0.5 * ((np.arange(n) - centre) / 4) ** 2)

    elif intent == "scroll":
        direction = rng.choice([-1.0, 1.0])
        start = hand_position_for(person, target)
        stroke = (t * 1.2) % 1.0  # repeated strokes, about 1.2 per second
        seg.wrist = start + jitter
        seg.wrist[:, 1] += direction * 0.10 * stroke
        seg.pose = ["two"] * n
        seg.gaze = np.tile(target, (n, 1))
        seg.gaze[:, 1] = np.clip(target[1] + direction * 0.25 * t / t[-1], -0.1, 1.1)

    elif intent == "drag":
        destination = zone_center(int(rng.integers(0, 9)))
        end = hand_position_for(person, destination)
        progress = smoothstep((t - 0.3) / (0.6 * t[-1]))[:, None]
        seg.wrist = state.wrist + (end - state.wrist) * progress + jitter
        seg.pose = ["pinch_index"] * n
        seg.pinch = np.clip(np.arange(n) / 6, 0, 1)
        seg.gaze = target + (destination - target) * progress   # eyes follow the object
        seg.expression = {"eyeSquintLeft": np.full(n, 0.35), "eyeSquintRight": np.full(n, 0.35)}

    elif intent == "cancel":
        seg.wrist = np.array([person.rest_wrist[0] - 0.04, 0.55]) + jitter
        seg.pose = ["open"] * n
        seg.palm_yaw[:] = rng.normal(0, 8)
        seg.gaze = np.tile(target, (n, 1))
        shakes = rng.random() < person.shakes_head
        frowns = (not shakes) or rng.random() < 0.6
        if shakes:
            envelope = np.sin(np.pi * np.clip((t - 0.2 * t[-1]) / (0.6 * t[-1]), 0, 1))
            seg.head_extra[:, 0] = SHAKE_AMPLITUDE_DEG * envelope * np.sin(2 * np.pi * SHAKE_HZ * t)
        if frowns:
            seg.expression = {
                "browDownLeft": np.full(n, 0.45), "browDownRight": np.full(n, 0.45),
                "mouthFrownLeft": np.full(n, 0.35), "mouthFrownRight": np.full(n, 0.35),
            }

    elif intent == "confused":
        face_xy = person.face_center_norm   # the hand hovers near the chin
        seg.wrist = np.array([face_xy[0] + 0.07, face_xy[1] + 0.25]) + 2 * jitter
        seg.palm_yaw[:] = rng.normal(60, 20)
        gaze = np.zeros((n, 2))
        frame = 0
        while frame < n:  # eyes jump to a new random zone every 6-12 frames
            length = int(rng.integers(6, 13))
            gaze[frame:frame + length] = zone_center(int(rng.integers(0, 9)))
            frame += length
        seg.gaze = gaze
        seg.head_extra[:, 2] = 8.0 * np.sin(2 * np.pi * 0.4 * t + rng.uniform(0, 6))
        brow = "browInnerUp" if person.raises_brows_when_confused else "browDownLeft"
        seg.expression = {brow: np.full(n, 0.55), "browOuterUpLeft": np.full(n, 0.2)}
        if brow == "browDownLeft":
            seg.expression["browDownRight"] = np.full(n, 0.5)
    else:
        raise ValueError(f"Unknown intent: {intent}")

    state.wrist = seg.wrist[-1].copy()
    return seg


# ======================================================================
# Rendering one frame into MediaPipe-style landmarks
# ======================================================================


def render_hand(
    person: Participant, kind: str, pinch: float, palm_yaw: float,
    wrist: np.ndarray, width: int, height: int,
) -> np.ndarray:
    """(21, 3) normalized landmarks of the participant's hand for one frame."""
    rng = person.rng
    points = hand_pose(kind, pinch)
    yaw = palm_yaw + rng.normal(0, 5)
    if person.handedness == "Left":
        # A left hand is the mirror image of a right hand - and a mirrored
        # hand also turns the opposite way, so the yaw changes sign too.
        points[:, 0] = -points[:, 0]
        yaw = -yaw
    points = rotate(points, yaw, rng.normal(10, 5))
    points = points * person.hand_scale
    points = points + rng.normal(0, 1.5 * person.noise, size=points.shape)

    hand = np.empty((21, 3), dtype=np.float32)
    hand[:, 0] = wrist[0] + points[:, 0] / width
    hand[:, 1] = wrist[1] + points[:, 1] / height
    hand[:, 2] = points[:, 2] / width
    return hand


def head_and_eyes(person: Participant, gaze: np.ndarray, extra: np.ndarray) -> tuple:
    """Split 'looking at screen point gaze' into head angles and iris position.

    Returns (yaw, pitch, roll, eye_h, eye_v): eye_h/eye_v are the gaze
    ratios the features should measure (0.5 = looking straight ahead).
    """
    rng = person.rng
    offset = gaze - 0.5
    yaw = person.head_share * 30 * offset[0] + person.head_offset[0] + extra[0]
    pitch = -person.head_share * 20 * offset[1] + person.head_offset[1] + extra[1]
    roll = person.head_offset[2] + extra[2]
    eye_share = person.eye_gain * (1 - person.head_share)
    eye_h = 0.5 + eye_share * 0.5 * offset[0]
    eye_v = 0.5 + eye_share * 0.4 * offset[1]
    noise = rng.normal(0, 0.8 * person.noise, size=3)
    return yaw + noise[0], pitch + noise[1], roll + noise[2], eye_h, eye_v


def rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """4x4 matrix with R = Rz(roll) @ Ry(yaw) @ Rx(pitch), like face_features expects."""
    yaw, pitch, roll = np.radians([yaw_deg, pitch_deg, roll_deg])
    rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    matrix = np.eye(4)
    matrix[:3, :3] = rz @ ry @ rx
    matrix[:3, 3] = [0.0, 0.0, -50.0]
    return matrix


def render_face(
    person: Participant, eye_h: float, eye_v: float, blinking: bool,
    mouth_open: float, width: int, height: int,
) -> np.ndarray:
    """(478, 3) normalized face landmarks.

    Only the points our features read (eye corners, lids, irises, mouth)
    are placed carefully; every other point sits at the face center. That
    keeps fake files small and is enough for testing.
    """
    rng = person.rng
    scale = person.face_scale
    center = person.face_center + rng.normal(0, 1.0 * person.noise, size=2)
    pixels = np.tile(center, (NUM_FACE_LANDMARKS, 1))
    half_height = 1.0 if blinking else EYE_HALF_HEIGHT

    # The camera sees the person mirrored: looking to THEIR right moves the
    # iris to the image's left, so the raw position is 1 - eye_h.
    raw_h = 1.0 - eye_h
    eyes = [
        (RIGHT_EYE_CENTER, RIGHT_EYE_CORNERS, RIGHT_EYE_LIDS, RIGHT_IRIS_CENTER, RIGHT_EYE_EAR),
        (LEFT_EYE_CENTER, LEFT_EYE_CORNERS, LEFT_EYE_LIDS, LEFT_IRIS_CENTER, LEFT_EYE_EAR),
    ]
    for eye_center, corners, lids, iris, ear_points in eyes:
        cx, cy = center + scale * np.array(eye_center)
        w, h = scale * EYE_HALF_WIDTH, scale * half_height
        pixels[corners[0]] = (cx - w, cy)
        pixels[corners[1]] = (cx + w, cy)
        pixels[lids[0]] = (cx, cy - h)
        pixels[lids[1]] = (cx, cy + h)
        # Eye-aspect-ratio points: p1/p4 are the corners (already placed),
        # p2/p3 sit on the upper lid and p5/p6 on the lower lid.
        _, p2, p3, _, p5, p6 = ear_points
        pixels[p2], pixels[p3] = (cx - w / 3, cy - h), (cx + w / 3, cy - h)
        pixels[p5], pixels[p6] = (cx + w / 3, cy + h), (cx - w / 3, cy + h)
        iris_xy = np.array([cx - w + raw_h * 2 * w, cy - h + eye_v * 2 * h])
        iris_xy = iris_xy + rng.normal(0, 0.6 * person.noise, size=2)
        pixels[iris] = iris_xy
        for k in range(1, 5):  # the four points around the iris
            angle = k * np.pi / 2
            pixels[iris + k] = iris_xy + 5 * scale * np.array([np.cos(angle), np.sin(angle)])

    mx, my = center + scale * np.array([0.0, MOUTH_Y])
    pixels[61] = (mx - scale * MOUTH_HALF_WIDTH, my)
    pixels[291] = (mx + scale * MOUTH_HALF_WIDTH, my)
    pixels[13] = (mx, my - 3 * scale)
    pixels[14] = (mx, my + (3 + mouth_open) * scale)

    face = np.zeros((NUM_FACE_LANDMARKS, 3), dtype=np.float32)
    face[:, 0] = pixels[:, 0] / width
    face[:, 1] = pixels[:, 1] / height
    return face


def blendshapes_for(
    person: Participant, expression: dict[str, float], eye_h: float, eye_v: float, blinking: bool
) -> dict[str, float]:
    """Baseline expression + intent expression + where the eyes point + noise."""
    rng = person.rng
    scores = dict(person.baseline_blendshapes)
    for name, value in expression.items():
        scores[name] += value
    right, down = eye_h - 0.5, eye_v - 0.5
    scores["eyeLookOutRight"] += max(0.0, right) * 2.5
    scores["eyeLookInLeft"] += max(0.0, right) * 2.5
    scores["eyeLookOutLeft"] += max(0.0, -right) * 2.5
    scores["eyeLookInRight"] += max(0.0, -right) * 2.5
    scores["eyeLookDownLeft"] += max(0.0, down) * 2.5
    scores["eyeLookDownRight"] += max(0.0, down) * 2.5
    scores["eyeLookUpLeft"] += max(0.0, -down) * 2.5
    scores["eyeLookUpRight"] += max(0.0, -down) * 2.5
    if blinking:
        scores["eyeBlinkLeft"] += 0.85
        scores["eyeBlinkRight"] += 0.85
    for name in scores:
        scores[name] = float(np.clip(scores[name] + rng.normal(0, 0.03 * person.noise), 0, 1))
    return scores


class BlinkClock:
    """Produces occasional blinks of a few frames."""

    def __init__(self, rng: np.random.Generator, fps: int) -> None:
        self.rng, self.fps, self.remaining = rng, fps, 0

    def tick(self) -> bool:
        if self.remaining > 0:
            self.remaining -= 1
            return True
        if self.rng.random() < 1.0 / (BLINK_EVERY_SECONDS * self.fps):
            self.remaining = BLINK_FRAMES - 1
            return True
        return False


def render_segment(
    person: Participant, seg: Segment, blinks: BlinkClock, width: int, height: int
) -> list[FrameLandmarks]:
    """Turn a planned segment into per-frame landmarks."""
    frames = []
    for i in range(len(seg.pinch)):
        expression = {name: values[i] for name, values in seg.expression.items()}
        frame = FrameLandmarks(timestamp_ms=0, image_width=width, image_height=height)

        if seg.hand_present[i]:
            frame.hand = render_hand(
                person, seg.pose[i], seg.pinch[i], seg.palm_yaw[i], seg.wrist[i], width, height
            )
            frame.handedness = person.handedness

        if person.rng.random() < FACE_DETECTION_RATE:
            blinking = blinks.tick()
            yaw, pitch, roll, eye_h, eye_v = head_and_eyes(person, seg.gaze[i], seg.head_extra[i])
            mouth_open = MOUTH_OPEN_PX * expression.get("jawOpen", 0.0)
            frame.face = render_face(person, eye_h, eye_v, blinking, mouth_open, width, height)
            frame.face_matrix = rotation_matrix(yaw, pitch, roll)
            frame.blendshapes = blendshapes_for(person, expression, eye_h, eye_v, blinking)
        frames.append(frame)
    return frames


# ======================================================================
# Sessions
# ======================================================================


class SessionWriter:
    """Collects rows for one session and numbers frames and timestamps."""

    def __init__(self, person: Participant, session: str, session_type: str,
                 fps: int, synthetic_cfg: dict[str, Any]) -> None:
        self.person, self.session, self.session_type, self.fps = person, session, session_type, fps
        self.width, self.height = synthetic_cfg["image_width"], synthetic_cfg["image_height"]
        self.rows: list[dict[str, Any]] = []
        self.blinks = BlinkClock(person.rng, fps)

    def add(self, seg: Segment, phase: str, intent: str, trial: int,
            target_zone: int, step: int = -1, task: str = "") -> None:
        for frame in render_segment(self.person, seg, self.blinks, self.width, self.height):
            index = len(self.rows)
            frame.timestamp_ms = int(round(index * 1000 / self.fps))
            self.rows.append({
                "meta_participant": self.person.pid,
                "meta_session": self.session,
                "meta_session_type": self.session_type,
                "meta_trial": trial,
                "meta_step": step,
                "meta_task": task,
                "meta_frame": index,
                "meta_timestamp_ms": frame.timestamp_ms,
                "meta_phase": phase,
                "meta_intent": intent,
                "meta_target_zone": target_zone,
                "meta_glasses": self.person.glasses,
                "meta_image_width": self.width,
                "meta_image_height": self.height,
                "meta_synthetic": True,
                **frame_to_raw_columns(frame),
            })


def seconds_to_frames(seconds: float, fps: int) -> int:
    return int(round(seconds * fps))


def generate_trial_session(person: Participant, config: dict[str, Any], reps: int) -> list[dict]:
    """Single-intent trials in random order: ready -> active -> rest."""
    collection, fps = config["collection"], config["collection"]["fps"]
    writer = SessionWriter(person, "S1", "trials", fps, config["synthetic"])
    intents = [intent for intent in config["intents"] for _ in range(reps)]
    person.rng.shuffle(intents)
    state = MotionState(wrist=person.rest_wrist.copy(), target_zone=4)

    for trial, intent in enumerate(intents):
        state.target_zone = -1 if intent == "idle" else int(person.rng.integers(0, 9))
        for phase, seconds in (("ready", collection["ready_seconds"]),
                               ("active", collection["active_seconds"]),
                               ("rest", collection["rest_seconds"])):
            behaviour = intent if phase == "active" else phase
            seg = segment_for(behaviour, seconds_to_frames(seconds, fps), person, state, fps)
            writer.add(seg, phase, intent, trial, state.target_zone)
    return writer.rows


def step_target(intent: str, current: int, rng: np.random.Generator) -> int:
    """Which target a sequence step uses: moves pick a new one, clicks reuse it."""
    if intent in ("move", "scroll") or current < 0:
        return int(rng.integers(0, 9))
    return current


def generate_sequence_session(person: Participant, config: dict[str, Any], reps: int) -> list[dict]:
    """Scripted multi-step tasks performed continuously (for next-action prediction).

    The eyes move to the NEXT step's target ``EYE_LEAD_FRAMES`` before the
    current step ends: this is the "eyes lead the hand" effect that
    Phase 7's early prediction tries to exploit.
    """
    collection, fps, rng = config["collection"], config["collection"]["fps"], person.rng
    writer = SessionWriter(person, "S2", "sequence", fps, config["synthetic"])
    tasks = [name for name in config["sequence_tasks"] for _ in range(reps)]
    rng.shuffle(tasks)
    step_frames = seconds_to_frames(collection["sequence_step_seconds"], fps)
    state = MotionState(wrist=person.rest_wrist.copy(), target_zone=4)

    for trial, task in enumerate(tasks):
        steps = config["sequence_tasks"][task]
        targets, current = [], -1
        for intent in steps:
            current = step_target(intent, current, rng)
            targets.append(-1 if intent == "idle" else current)

        state.target_zone = targets[0]
        ready = segment_for("ready", seconds_to_frames(collection["ready_seconds"], fps), person, state, fps)
        writer.add(ready, "ready", steps[0], trial, targets[0], step=-1, task=task)

        for step, intent in enumerate(steps):
            state.target_zone = targets[step]
            seg = segment_for(intent, step_frames, person, state, fps)
            if step + 1 < len(steps) and targets[step + 1] >= 0 and targets[step + 1] != targets[step]:
                seg.gaze[-EYE_LEAD_FRAMES:] = zone_center(targets[step + 1])
            writer.add(seg, "active", intent, trial, targets[step], step=step, task=task)

        rest = segment_for("rest", seconds_to_frames(collection["rest_seconds"], fps), person, state, fps)
        writer.add(rest, "rest", steps[-1], trial, -1, step=-1, task=task)
    return writer.rows


def fit_synthetic_calibration(person: Participant, config: dict[str, Any]):
    """Fake 9-dot calibration: look at each dot, then fit the real mapping model."""
    synthetic, fps = config["synthetic"], config["collection"]["fps"]
    width, height = synthetic["image_width"], synthetic["image_height"]
    inputs, targets = [], []
    for zone in range(9):
        dot = zone_center(zone)
        for frame_index in range(CALIBRATION_FRAMES_PER_DOT):
            if frame_index < CALIBRATION_SKIP_FRAMES:
                continue  # the eyes are still travelling to the dot
            looking_at = dot + person.rng.normal(0, 0.01, size=2)
            yaw, pitch, roll, eye_h, eye_v = head_and_eyes(person, looking_at, np.zeros(3))
            face = render_face(person, eye_h, eye_v, False, 0.0, width, height)
            gaze = extract_gaze_features(
                face, {}, yaw, pitch, width, height,
                config["gaze_features"], config["gaze_grid"],
            )
            inputs.append([gaze[name] for name in CALIBRATION_INPUT_NAMES])
            targets.append(dot)
    return fit_gaze_mapping(np.array(inputs), np.array(targets), config["calibration"])


def generate_dataset(
    config: dict[str, Any], output_root: Path, n_participants: int,
    reps: int, sequence_reps: int, seed: int,
) -> list[Path]:
    """Write all fake sessions and calibrations. Returns the session paths."""
    raw_dir, calibration_dir = output_root / "raw", output_root / "calibration"
    paths = []
    for index in range(n_participants):
        person = make_participant(index, config["synthetic"], seed)
        save_calibration(fit_synthetic_calibration(person, config), calibration_dir / f"{person.pid}.joblib")

        trials = generate_trial_session(person, config, reps)
        paths.append(save_session(trials, raw_dir / f"{person.pid}_S1_trials.parquet"))
        if sequence_reps > 0:
            sequence = generate_sequence_session(person, config, sequence_reps)
            paths.append(save_session(sequence, raw_dir / f"{person.pid}_S2_sequence.parquet"))
        print(f"  {person.pid}: {person.handedness} hand, {len(trials)} trial frames, "
              f"{len(sequence) if sequence_reps > 0 else 0} sequence frames")
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate fake recordings to test the pipeline (NOT real results)."
    )
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument("--participants", type=int, default=None, help="Number of fake participants.")
    parser.add_argument("--reps", type=int, default=None, help="Trials per intent per participant.")
    parser.add_argument("--sequence-reps", type=int, default=None, help="Repetitions of each sequence task.")
    parser.add_argument("--out", default=None, help="Output folder (default: synthetic.output_root).")
    args = parser.parse_args()

    config = load_config(args.config)
    synthetic = config["synthetic"]
    output_root = project_path(args.out or synthetic["output_root"])
    n_participants = args.participants or synthetic["n_participants"]
    reps = args.reps or synthetic["reps_per_intent"]
    sequence_reps = synthetic["sequence_reps"] if args.sequence_reps is None else args.sequence_reps

    # Start clean so old fake files never mix with new ones.
    for sub in ("raw", "calibration"):
        shutil.rmtree(output_root / sub, ignore_errors=True)

    print(f"Generating {n_participants} fake participants into {output_root}")
    print("REMINDER: synthetic results are for testing the code only.")
    paths = generate_dataset(config, output_root, n_participants, reps, sequence_reps, config["random_state"])
    print(f"Wrote {len(paths)} session files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
