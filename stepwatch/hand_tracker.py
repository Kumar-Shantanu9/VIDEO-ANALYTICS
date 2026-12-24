"""Finds hands in each frame.

MediaPipeHands  : real hand tracking (MediaPipe Hand Landmarker, 21 points per hand).
MouseHand       : the mouse pointer acts as one hand. For trying the step logic without a camera model.
HandIdAssigner  : keeps hand ids (A, B) stable from frame to frame by nearest position.
                  MediaPipe's own left/right label flips with gloves and overhead views, so it is not used.
"""
from __future__ import annotations

import contextlib
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import cv2

Point = Tuple[float, float]
PALM_IDX = (0, 5, 9, 13, 17)        # wrist + 4 knuckles
INDEX_TIP = 8
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def tracking_point(landmarks: List[Point], mode: str = "palm") -> Point:
    if mode == "index_tip":
        return landmarks[INDEX_TIP]
    xs = [landmarks[i][0] for i in PALM_IDX]
    ys = [landmarks[i][1] for i in PALM_IDX]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


@contextlib.contextmanager
def _no_library_chatter():
    """Hides the technical INFO lines MediaPipe writes to the terminal while it starts and stops."""
    try:
        sys.stderr.flush()
        saved, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    except (OSError, AttributeError):
        yield
        return
    try:
        os.dup2(null, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(null)


class MediaPipeHands:
    def __init__(self, model_path: str, max_hands: int = 2, min_detection: float = 0.5,
                 min_tracking: float = 0.5):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Hand model not found: {model_path}\nRun:  python download_model.py")
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self._mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_detection,
            min_tracking_confidence=min_tracking)
        with _no_library_chatter():
            self._lm = vision.HandLandmarker.create_from_options(opts)
        self._last_ts = -1

    def detect(self, frame_bgr, t_ms: float) -> List[List[Point]]:
        ts = int(t_ms)
        if ts <= self._last_ts:          # MediaPipe needs strictly increasing timestamps
            ts = self._last_ts + 1
        self._last_ts = ts
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._lm.detect_for_video(image, ts)
        h, w = frame_bgr.shape[:2]
        return [[(lm.x * w, lm.y * h) for lm in hand] for hand in (res.hand_landmarks or [])]

    def close(self):
        with _no_library_chatter():
            self._lm.close()


class MouseHand:
    """Hold the LEFT mouse button = hand is present at the pointer. Release = no hand."""

    def __init__(self):
        self.pos: Optional[Point] = None
        self.down = False

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.down = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.down = False
        self.pos = (float(x), float(y))

    def detect(self, frame_bgr, t_ms: float) -> List[List[Point]]:
        if not self.down or self.pos is None:
            return []
        h, w = frame_bgr.shape[:2]
        if not (0 <= self.pos[0] < w and 0 <= self.pos[1] < h):
            return []
        return [[self.pos] * 21]      # same shape as a real hand

    def close(self):
        pass


def one_hand(hands: List[List[Point]], points: List[Point], last: Point = None, near_px: float = 250) -> int:
    """One-hand mode: which hand to follow. The hand near where the followed hand was last seen,
    else the biggest one (the hand nearest to the camera, usually the worker's)."""
    if last is not None:
        d, i = min((math.dist(p, last), i) for i, p in enumerate(points))
        if d <= near_px:
            return i

    def size(h):
        xs, ys = [q[0] for q in h], [q[1] for q in h]
        return (max(xs) - min(xs)) * (max(ys) - min(ys))
    return max(range(len(hands)), key=lambda i: size(hands[i]))


class HandIdAssigner:
    """A hand that is lost for up to `keep_frames` frames gets its old id back when it returns near the
    same place. Without this, one missed detection would split one reach into two picks."""

    def __init__(self, max_jump_px: float = 250, keep_frames: int = 10):
        self.max_jump_px = max_jump_px
        self.keep_frames = keep_frames
        self.prev: Dict[str, Point] = {}
        self._missed: Dict[str, int] = {}     # hand id -> frames since it was last seen
        self._next = 0

    def _new_id(self) -> str:
        hid = "H" + str(self._next)
        self._next += 1
        return hid

    def assign(self, points: List[Point]) -> Dict[str, Point]:
        # hands seen in the last frame are matched before hands that were lost for a moment
        pairs = sorted((self._missed.get(hid, 0) > 0, math.dist(p, q), i, hid)
                       for i, p in enumerate(points) for hid, q in self.prev.items())
        used_i, used_h, out = set(), set(), {}
        for _, d, i, hid in pairs:
            if d > self.max_jump_px or i in used_i or hid in used_h:
                continue
            out[hid] = points[i]
            used_i.add(i)
            used_h.add(hid)
        for i, p in enumerate(points):
            if i not in used_i:
                out[self._new_id()] = p
        self._missed = {hid: self._missed.get(hid, 0) + 1 for hid in self.prev
                        if hid not in out and self._missed.get(hid, 0) < self.keep_frames}
        self.prev = {**{hid: self.prev[hid] for hid in self._missed}, **out}
        return out
