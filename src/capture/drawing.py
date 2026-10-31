"""Draw landmarks and text on video frames (used by the webcam test and the live demo).

We draw with plain OpenCV instead of MediaPipe's own drawing helpers,
because those helpers moved between MediaPipe versions. OpenCV drawing is
stable and easy to read.
"""

from __future__ import annotations

import cv2
import numpy as np

# Colours in OpenCV's BGR order.
GREEN = (0, 220, 0)
YELLOW = (0, 220, 255)
CYAN = (255, 220, 0)
GREY = (170, 170, 170)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

# Pairs of hand-landmark indices that form the "skeleton" of the hand.
#   0 = wrist, 1-4 = thumb, 5-8 = index, 9-12 = middle,
#   13-16 = ring, 17-20 = pinky (each finger: base knuckle -> tip)
HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index finger
    (9, 10), (10, 11), (11, 12),             # middle finger
    (13, 14), (14, 15), (15, 16),            # ring finger
    (0, 17), (17, 18), (18, 19), (19, 20),   # pinky
    (5, 9), (9, 13), (13, 17),               # across the palm
]

# Iris landmark indices in the 478-point face model (5 per eye).
IRIS_INDICES = range(468, 478)


def to_pixels(
    points: np.ndarray, width: int, height: int, mirror: bool = False
) -> np.ndarray:
    """Convert normalized (0..1) x, y coordinates to integer pixel positions.

    Landmarks are always detected on the un-mirrored camera image. When the
    picture is shown mirrored, x must be flipped too (x -> 1 - x) so the dots
    land on the right spot of the mirrored picture.
    """
    x = 1.0 - points[:, 0] if mirror else points[:, 0]
    pixels = np.empty((len(points), 2), dtype=np.int32)
    pixels[:, 0] = (x * width).astype(np.int32)
    pixels[:, 1] = (points[:, 1] * height).astype(np.int32)
    return pixels


def draw_hand(
    image: np.ndarray,
    hand: np.ndarray,
    point_radius: int,
    line_thickness: int,
    mirror: bool = False,
) -> None:
    """Draw the 21 hand landmarks and the lines between them, in place."""
    height, width = image.shape[:2]
    pixels = to_pixels(hand, width, height, mirror)

    for start, end in HAND_CONNECTIONS:
        cv2.line(image, tuple(pixels[start]), tuple(pixels[end]), GREEN, line_thickness)
    for x, y in pixels:
        cv2.circle(image, (int(x), int(y)), point_radius, YELLOW, -1)


def draw_face(
    image: np.ndarray, face: np.ndarray, point_radius: int, mirror: bool = False
) -> None:
    """Draw face-mesh points (small, grey) and the iris points (cyan), in place."""
    height, width = image.shape[:2]
    pixels = to_pixels(face, width, height, mirror)

    for index, (x, y) in enumerate(pixels):
        is_iris = index in IRIS_INDICES
        colour = CYAN if is_iris else GREY
        radius = point_radius + 1 if is_iris else point_radius
        cv2.circle(image, (int(x), int(y)), radius, colour, -1)


def draw_text_lines(
    image: np.ndarray, lines: list[str], origin: tuple[int, int] = (10, 30)
) -> None:
    """Write several lines of text with a dark outline so they stay readable."""
    x, y = origin
    for line in lines:
        cv2.putText(image, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, BLACK, 4, cv2.LINE_AA)
        cv2.putText(image, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
        y += 28
