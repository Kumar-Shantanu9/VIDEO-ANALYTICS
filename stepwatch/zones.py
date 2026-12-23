"""Zones = boxes and areas in the camera picture.

A zone is a polygon in pixels. Type "box" produces PICK events, type "area" (for example the
assembly area) produces ASSEMBLE events when the hand stays there for `dwell_ms`.

Optional: a printed ArUco sticker on a box. Then the polygon is stored relative to the sticker,
and is moved every frame to wherever the sticker is now. So workers can move or swap boxes.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

Point = Tuple[float, float]
ARUCO_DICT = cv2.aruco.DICT_4X4_50 if hasattr(cv2, "aruco") else None


@dataclass
class Zone:
    id: str
    label: str
    type: str = "box"                    # "box" or "area"
    polygon: List[Point] = field(default_factory=list)
    dwell_ms: int = 2000                 # only for "area"
    marker_id: Optional[int] = None      # ArUco sticker number, optional
    marker_rel: Optional[List[Point]] = None   # polygon relative to the sticker (sticker sides, unrotated)
    presence: Optional[dict] = None      # {"min_changed": 0.06, "pixel_diff": 30} = check object there / not there
    visible: bool = True                 # False when its sticker has not been seen for a while
    _last_seen_ms: float = 0.0

    def contains(self, p: Point, padding_px: float = 0.0) -> bool:
        if len(self.polygon) < 3:
            return False
        pts = np.array(self.polygon, dtype=np.float32)
        d = cv2.pointPolygonTest(pts, (float(p[0]), float(p[1])), True)
        return d >= -padding_px

    def center(self) -> Point:
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    def to_json(self) -> dict:
        d = {"id": self.id, "label": self.label, "type": self.type,
             "polygon": [[round(x, 1), round(y, 1)] for x, y in self.polygon]}
        if self.type == "area":
            d["dwell_ms"] = self.dwell_ms
        if self.presence is not None:
            d["presence"] = self.presence
        if self.marker_id is not None:
            d["marker_id"] = self.marker_id
            d["marker_rel"] = [[round(x, 4), round(y, 4)] for x, y in self.marker_rel]
        return d


def _marker_pose(corners: np.ndarray) -> Tuple[Point, float, float]:
    """centre, side length (px), angle (rad) of one detected marker."""
    c = corners.reshape(4, 2)
    cx, cy = float(c[:, 0].mean()), float(c[:, 1].mean())
    side = float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))
    angle = math.atan2(c[1][1] - c[0][1], c[1][0] - c[0][0])
    return (cx, cy), side, angle


class MarkerDetector:
    def __init__(self):
        if ARUCO_DICT is None:
            raise RuntimeError("This OpenCV build has no aruco module. Install opencv-python>=4.8")
        d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
        if hasattr(cv2.aruco, "ArucoDetector"):
            det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
            self._detect = det.detectMarkers
        else:  # OpenCV < 4.7
            params = cv2.aruco.DetectorParameters_create()
            self._detect = lambda g: cv2.aruco.detectMarkers(g, d, parameters=params)

    def detect(self, frame_bgr) -> Dict[int, np.ndarray]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detect(gray)
        if ids is None:
            return {}
        return {int(i): c for i, c in zip(ids.flatten(), corners)}


def make_relative(polygon: List[Point], marker_corners: np.ndarray) -> List[Point]:
    (cx, cy), side, ang = _marker_pose(marker_corners)
    ca, sa = math.cos(-ang), math.sin(-ang)
    rel = []
    for x, y in polygon:
        dx, dy = (x - cx) / side, (y - cy) / side
        rel.append((dx * ca - dy * sa, dx * sa + dy * ca))
    return rel


def from_relative(rel: List[Point], marker_corners: np.ndarray) -> List[Point]:
    (cx, cy), side, ang = _marker_pose(marker_corners)
    ca, sa = math.cos(ang), math.sin(ang)
    return [(cx + (rx * ca - ry * sa) * side, cy + (rx * sa + ry * ca) * side) for rx, ry in rel]


class ZoneSet:
    def __init__(self, zones: List[Zone], image_size: Optional[Tuple[int, int]] = None):
        self.zones = zones
        self.image_size = image_size
        self.by_id = {z.id: z for z in zones}
        self._markers: Optional[MarkerDetector] = None
        ids = [z.id for z in zones]
        if len(ids) != len(set(ids)):
            raise ValueError("Zone ids must be unique")

    @property
    def uses_markers(self) -> bool:
        return any(z.marker_id is not None for z in self.zones)

    def labels(self) -> Dict[str, str]:
        return {z.id: z.label for z in self.zones}

    def zone_at(self, p: Optional[Point], padding_px: float = 0.0) -> Optional[Zone]:
        """Zone that contains the point. Boxes win over areas if they overlap; smaller wins among equals."""
        if p is None:
            return None
        hits = [z for z in self.zones if z.visible and z.contains(p, padding_px)]
        if not hits:
            return None
        hits.sort(key=lambda z: (z.type != "box", cv2.contourArea(np.array(z.polygon, dtype=np.float32))))
        return hits[0]

    def update_from_markers(self, frame_bgr, t_ms: float, lost_after_ms: float = 3000) -> List[Zone]:
        """Move sticker-linked zones to where their sticker is now. Returns zones that just became invisible."""
        if not self.uses_markers:
            return []
        if self._markers is None:
            self._markers = MarkerDetector()
        found = self._markers.detect(frame_bgr)
        newly_lost = []
        for z in self.zones:
            if z.marker_id is None:
                continue
            if z.marker_id in found:
                z.polygon = from_relative(z.marker_rel, found[z.marker_id])
                z._last_seen_ms = t_ms
                z.visible = True
            elif z.visible and t_ms - z._last_seen_ms > lost_after_ms:
                # a hand over the sticker hides it briefly: keep the last position until the timeout
                z.visible = False
                newly_lost.append(z)
        return newly_lost

    # ------------------------------------------------------------------ files
    @classmethod
    def load(cls, path: str) -> "ZoneSet":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        zones = []
        for d in data["zones"]:
            zones.append(Zone(
                id=d["id"], label=d.get("label", d["id"]), type=d.get("type", "box"),
                polygon=[tuple(p) for p in d.get("polygon", [])], dwell_ms=int(d.get("dwell_ms", 2000)),
                marker_id=d.get("marker_id"),
                presence=(d["presence"] if isinstance(d.get("presence"), dict)
                          else ({} if d.get("presence") else None)),
                marker_rel=[tuple(p) for p in d["marker_rel"]] if d.get("marker_rel") else None))
        for z in zones:
            if z.type not in ("box", "area"):
                raise ValueError(f"Zone {z.id}: type must be 'box' or 'area'")
            if len(z.polygon) < 3 and z.marker_id is None:
                raise ValueError(f"Zone {z.id}: polygon needs at least 3 points")
        size = tuple(data["image_size"]) if data.get("image_size") else None
        return cls(zones, size)

    def save(self, path: str):
        data = {"image_size": list(self.image_size) if self.image_size else None,
                "zones": [z.to_json() for z in self.zones]}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
