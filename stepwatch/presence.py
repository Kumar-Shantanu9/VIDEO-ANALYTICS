"""Object present / not present in a zone.

How it works
- At setup, one picture of each zone is saved while the zone is EMPTY (the "empty picture").
- Live, the zone is compared with its empty picture. If enough of the zone looks different,
  something is lying there: PRESENT. Otherwise: EMPTY.
- While a hand is in or near the zone the reading is paused (the hand itself would look like an object).
- A reading only counts when it stays the same for `stable_frames` frames in a row.

No AI training needed. Works best with steady light (LED bar) and objects that look different
from the table. If the light changes, take new empty pictures (key E in the live window).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .zones import Zone, ZoneSet

Point = Tuple[float, float]


@dataclass
class ZoneReading:
    present: Optional[bool] = None   # stable result, None = not known yet
    since_ms: float = 0.0            # when the current stable reading started
    ratio: float = 0.0               # share of the zone that looks different (0..1), last frame
    blocked: bool = False            # hand in or near the zone
    agree_ms: float = -1.0           # last time the zone was seen and looked like `present`
    old_seen_ms: float = -1.0        # last time it still looked like before the latest change
    _last: Optional[np.ndarray] = None   # small grey picture of the zone in the last frame, to notice movement
    _cand: Optional[bool] = None
    _cand_since: float = 0.0
    _count: int = 0


def _crop(gray: np.ndarray, poly) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.array(poly, dtype=np.int32)
    x, y, w, h = cv2.boundingRect(pts)
    H, W = gray.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None, None
    crop = gray[y0:y1, x0:x1]
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(mask, [pts - [x0, y0]], 255)
    return crop, mask


def _prep(frame_bgr):
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0)


def hands_mask(shape, hands, margin: int = 25) -> Optional[np.ndarray]:
    """Where the hands are, with a strip for the arm behind the wrist. hands: lists of 21 points (MediaPipe order)."""
    if not hands:
        return None
    m = np.zeros(shape[:2], np.uint8)
    for h in hands:
        pts = np.array(h, np.float32)
        cv2.fillConvexPoly(m, cv2.convexHull(pts).astype(np.int32), 255)
        wrist, palm = pts[0], pts[9]
        back = wrist - palm
        size = float(np.linalg.norm(back))
        if size > 5:
            end = wrist + back / size * 2000
            cv2.line(m, tuple(int(v) for v in wrist), tuple(int(v) for v in end), 255, max(int(size * 1.1), 20))
    return cv2.dilate(m, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))


N_BINS = 16 * 32 * 32


def color_bins(frame_bgr) -> np.ndarray:
    """One number per pixel: which small group of similar colours it belongs to."""
    lab = cv2.cvtColor(cv2.GaussianBlur(frame_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.int32)
    return (lab[..., 0] >> 4) * 1024 + (lab[..., 1] >> 3) * 32 + (lab[..., 2] >> 3)


def _color_counts(bins) -> np.ndarray:
    h = np.bincount(bins.ravel(), minlength=N_BINS).reshape(16, 32, 32).astype(np.float32)
    return (h + 0.5 * sum(np.roll(h, s, axis) for axis in range(3) for s in (-1, 1))).ravel()


def new_colors(pixels_before, pixels_now) -> np.ndarray:
    """Table (one entry per colour group): True for colours that are there now but were not there before.
    Both arguments are color_bins() values. Cloth that slides keeps its colours, so it is not marked;
    an object that was put down is."""
    return _color_counts(pixels_now) > 4 * _color_counts(pixels_before) + 10


class PresenceChecker:
    """A zone whose `presence` holds "object_colors" is judged by how many pixels in it have the colours of its object
    (1 = as many as at setup, see new_colors()). It is read around a hand, and that also works when the cloth slides.
    All other zones are compared pixel by pixel with their empty picture."""

    def __init__(self, folder: str, stable_frames: int = 8, hand_margin_px: float = 40,
                 pixel_diff: int = 30, min_changed: float = 0.06, stable_ms: float = 0):
        self.folder = folder
        self.stable_frames = stable_frames
        self.stable_ms = stable_ms      # and the same reading for at least this long, so more pictures a second change nothing
        self.hand_margin_px = hand_margin_px
        self.pixel_diff = pixel_diff
        self.min_changed = min_changed
        self.baselines: Dict[str, np.ndarray] = {}
        self.readings: Dict[str, ZoneReading] = {}
        self._tables: Dict[str, np.ndarray] = {}

    # --------------------------------------------------------- empty pictures
    def _path(self, zid):
        return os.path.join(self.folder, f"{zid}.png")

    def load(self, zones: ZoneSet) -> List[str]:
        """Load saved empty pictures. Returns ids of checked zones that have none."""
        missing = []
        for z in zones.zones:
            if z.presence is None:
                continue
            if "object_colors" in z.presence:            # needs no empty picture
                self.baselines[z.id] = np.zeros((1, 1), np.uint8)
                continue
            p = self._path(z.id)
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE) if os.path.exists(p) else None
            if img is None:
                missing.append(z.id)
            else:
                self.baselines[z.id] = img
        return missing

    def capture(self, frame_bgr, zones: ZoneSet, save: bool = True) -> List[str]:
        """Take the empty picture of every checked zone from this frame. Zones must be EMPTY now."""
        gray = _prep(frame_bgr)
        done = []
        if save:
            os.makedirs(self.folder, exist_ok=True)
        for z in zones.zones:
            if z.presence is None:
                continue
            crop, _ = _crop(gray, z.polygon)
            if crop is None:
                continue
            self.baselines[z.id] = crop.copy()
            self.readings[z.id] = ZoneReading()
            if save:
                cv2.imwrite(self._path(z.id), crop)
            done.append(z.id)
        return done

    # ------------------------------------------------------------------- live
    def _near_hand(self, z: Zone, points: Dict[str, Point]) -> bool:
        return any(z.contains(p, self.hand_margin_px) for p in points.values())

    def measure(self, gray: Optional[np.ndarray], z: Zone, frame_bgr: Optional[np.ndarray] = None,
                hidden: Optional[np.ndarray] = None) -> Optional[float]:
        if frame_bgr is not None and "object_colors" in z.presence:
            return self._object_share(frame_bgr, z, hidden)
        base = self.baselines.get(z.id)
        if base is None:
            return None
        crop, mask = _crop(gray, z.polygon)
        if crop is None:
            return None
        if crop.shape != base.shape:   # zone moved with its sticker: compare at the saved size
            crop = cv2.resize(crop, (base.shape[1], base.shape[0]))
            mask = cv2.resize(mask, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_NEAREST)
        limit = z.presence.get("pixel_diff", self.pixel_diff)
        ratio = self._share_changed(crop, base, mask, limit)
        return ratio

    def _object_share(self, frame_bgr, z: Zone, hidden) -> Optional[float]:
        if hidden is not None:                   # a hand in front of the object's own place: wait
            place, mask = _crop(hidden, z.presence.get("outline", z.polygon))
            if (place[mask > 0] > 0).mean() > 0.25:
                return None
        table = self._tables.get(z.id)
        if table is None:
            table = np.zeros(N_BINS, bool)
            table[z.presence["object_colors"]] = True
            self._tables[z.id] = table
        crop, mask = _crop(frame_bgr, z.polygon)
        step = 2 if crop.shape[0] * crop.shape[1] > 60000 else 1        # big zones: every second pixel is enough
        seen = int((table[color_bins(crop[::step, ::step])] & (mask[::step, ::step] > 0)).sum()) * step * step
        share = seen / max(z.presence["object_pixels"], 1)
        return share if share < 2.5 else None    # far too much of that colour: something else is in front

    def _moving(self, frame_bgr, z: Zone, r: ZoneReading) -> bool:
        crop, _ = _crop(frame_bgr, z.presence.get("outline", z.polygon))
        small = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (48, 32), interpolation=cv2.INTER_AREA)
        last, r._last = r._last, small
        return last is not None and float((cv2.absdiff(small, last) > 22).mean()) > 0.08

    @staticmethod
    def _share_changed(crop, base, mask, limit) -> float:
        changed = (cv2.absdiff(crop, base) > limit) & (mask > 0)
        return float(changed.sum()) / max(int((mask > 0).sum()), 1)

    def update(self, frame_bgr, zones: ZoneSet, hand_points: Dict[str, Point], t_ms: float, hands=None):
        """hands: all points of each hand. When given, zones judged by colour are read around the hand."""
        if not self.baselines:
            return
        gray = None
        hidden = hands_mask(frame_bgr.shape, hands)
        for z in zones.zones:
            if z.presence is None or z.id not in self.baselines:
                continue
            r = self.readings.setdefault(z.id, ZoneReading())
            around = "object_colors" in z.presence
            if not z.visible or (not around and self._near_hand(z, hand_points)):
                r.blocked = True
                r._cand, r._count = None, 0     # start a fresh reading after the hand leaves
                continue
            r.blocked = False
            if gray is None and not around:
                gray = _prep(frame_bgr)
            ratio = self.measure(gray, z, frame_bgr, hidden)
            if "object_colors" in z.presence and self._moving(frame_bgr, z, r):
                ratio = None                    # an arm or the object is moving here right now
            if ratio is None:
                r._cand, r._count = None, 0
                continue
            r.ratio = ratio
            limit = z.presence.get("min_changed", self.min_changed)
            raw = ratio >= (z.presence.get("min_keep", limit) if r.present else limit)
            if raw == r._cand:
                r._count += 1
            else:
                r._cand, r._count, r._cand_since = raw, 1, t_ms
            if r._count >= self.stable_frames and t_ms - r._cand_since >= self.stable_ms and (
                    r.present != raw or r.since_ms < r._cand_since):
                if r.present != raw:
                    r.old_seen_ms = r.agree_ms
                r.present, r.since_ms = raw, r._cand_since
            if raw == r.present:
                r.agree_ms = t_ms

    def settled(self, zid: str) -> bool:
        """True when the zone is in plain view and its reading is not changing at the moment."""
        r = self.readings.get(zid)
        return bool(r and not r.blocked and r.present is not None and r._cand == r.present
                    and r._count >= self.stable_frames)

    def reading_after(self, zid: str, t_ms: float) -> Optional[bool]:
        """Stable reading that started after time t_ms (that is, after the hand left). None = not yet."""
        r = self.readings.get(zid)
        if r is None or r.present is None or r.blocked or r.since_ms < t_ms:
            return None
        return r.present
