import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stepwatch.app import Station  # noqa: E402
from stepwatch.pick_detector import PickDetector  # noqa: E402
from stepwatch.zones import Zone, ZoneSet, from_relative, make_relative  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def zs():
    return ZoneSet([
        Zone("BOX_1", "Box 1", "box", [(0, 0), (100, 0), (100, 100), (0, 100)]),
        Zone("BOX_2", "Box 2", "box", [(200, 0), (300, 0), (300, 100), (200, 100)]),
        Zone("ASM", "Assembly", "area", [(0, 300), (300, 300), (300, 500), (0, 500)], dwell_ms=1000),
    ])


def feed(det, zones, path, step_ms=33):
    """path: list of points (or None) for one hand, one per frame."""
    events, t = [], 0
    for p in path:
        t += step_ms
        events += det.update({"H0": p} if p is not None else {}, zones, t)
    return events


def test_reach_into_box_is_one_pick():
    det = PickDetector(min_dwell_ms=200, exit_frames=3, padding_px=0)
    path = [(150, 200)] * 5 + [(50, 50)] * 10 + [(150, 200)] * 5
    ev = feed(det, zs(), path)
    assert [(e.type, e.zone) for e in ev] == [("PICK", "BOX_1")]


def test_passing_over_box_is_not_a_pick():
    det = PickDetector(min_dwell_ms=200, exit_frames=3, padding_px=0)
    path = [(150, 200)] * 3 + [(50, 50)] * 3 + [(150, 200)] * 5   # ~100 ms inside
    assert feed(det, zs(), path) == []


def test_single_dropout_does_not_split_pick():
    det = PickDetector(min_dwell_ms=200, exit_frames=3, padding_px=0)
    path = [(50, 50)] * 10 + [None] + [(50, 50)] * 10 + [(150, 200)] * 5
    ev = feed(det, zs(), path)
    assert len(ev) == 1


def test_lost_hand_inside_box_ends_pick():
    det = PickDetector(min_dwell_ms=200, exit_frames=3, padding_px=0)
    ev = feed(det, zs(), [(50, 50)] * 10 + [None] * 5)
    assert [e.zone for e in ev] == ["BOX_1"]


def test_box_to_box_directly_gives_two_picks():
    det = PickDetector(min_dwell_ms=200, exit_frames=3, padding_px=0)
    path = [(50, 50)] * 10 + [(250, 50)] * 12 + [(150, 200)] * 5
    assert [e.zone for e in feed(det, zs(), path)] == ["BOX_1", "BOX_2"]


def test_assembly_area_fires_once_after_dwell():
    det = PickDetector(min_dwell_ms=200, exit_frames=3, padding_px=0)
    ev = feed(det, zs(), [(150, 400)] * 60)       # ~2 s in the area
    assert [(e.type, e.zone) for e in ev] == [("ASSEMBLE", "ASM")]


def test_two_hands_independent():
    det = PickDetector(min_dwell_ms=200, exit_frames=3, padding_px=0)
    z, t, ev = zs(), 0, []
    for i in range(20):
        t += 33
        a = (50, 50) if i < 12 else (150, 200)
        b = (250, 50) if i < 15 else (150, 200)
        ev += det.update({"A": a, "B": b}, z, t)
    assert sorted(e.zone for e in ev) == ["BOX_1", "BOX_2"]


def test_marker_relative_round_trip():
    corners = np.array([[[100, 100], [140, 100], [140, 140], [100, 140]]], dtype=np.float32)
    poly = [(80, 80), (200, 80), (200, 180), (80, 180)]
    rel = make_relative(poly, corners)
    moved = corners + np.array([300, 50], dtype=np.float32)   # box moved right and down
    out = from_relative(rel, moved)
    assert np.allclose(out, [(x + 300, y + 50) for x, y in poly], atol=1e-3)


def test_marker_detection_moves_zone():
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    gen = cv2.aruco.generateImageMarker if hasattr(cv2.aruco, "generateImageMarker") else cv2.aruco.drawMarker
    m = gen(d, 3, 80)
    def frame_with_marker(x, y):
        f = np.full((480, 640), 255, np.uint8)
        f[y:y + 80, x:x + 80] = m
        return cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
    from stepwatch.zones import MarkerDetector
    f1 = frame_with_marker(100, 100)
    found = MarkerDetector().detect(f1)
    assert 3 in found
    poly = [(80, 80), (220, 80), (220, 220), (80, 220)]
    z = Zone("BOX_3", "Box 3", "box", poly, marker_id=3, marker_rel=make_relative(poly, found[3]))
    s = ZoneSet([z])
    s.update_from_markers(frame_with_marker(400, 300), 100)
    cx, cy = z.center()
    assert abs(cx - 450) < 3 and abs(cy - 350) < 3


class ScriptedHand:
    """Fake tracker: returns a scripted palm position per frame."""
    def __init__(self, path):
        self.path, self.i = path, 0

    def detect(self, frame, t_ms):
        p = self.path[self.i] if self.i < len(self.path) else None
        self.i += 1
        return [] if p is None else [[p] * 21]


def test_station_end_to_end_with_config_files():
    cfg = os.path.join(ROOT, "config")
    settings = json.load(open(os.path.join(cfg, "settings.json")))
    pick_lists = json.load(open(os.path.join(cfg, "pick_lists.json")))
    zones = ZoneSet.load(os.path.join(cfg, "zones.json"))
    st = Station(settings, zones, pick_lists)
    centre = {z.id: z.center() for z in zones.zones}
    rest = (640, 300)                       # between boxes and table
    path = []
    def reach(zid, frames=12):
        path.extend([centre[zid]] * frames + [rest] * 8)
    reach("BOX_1"); reach("BOX_3"); reach("BOX_3")
    reach("ASSEMBLY", 75)                    # 2.5 s at 30 fps
    reach("BOX_3"); reach("BOX_4")           # wrong box
    reach("BOX_3"); reach("BOX_5")
    path.extend([rest] * 60)
    tracker = ScriptedHand(path)
    frame = np.zeros((720, 1280, 3), np.uint8)
    for i in range(len(path)):
        st.process(frame, tracker, i * 33.3)
    img = st.draw(frame, len(path) * 33.3)
    assert img.shape[1] == 1280 + 380
    res = st.last_result
    assert res is not None, "cycle should auto-end when all steps are done"
    assert res.result == "NG"
    assert [e["code"] for e in res.errors] == ["WRONG_BOX"]


def test_hold_one_second_in_a_box_is_a_pick_at_once():
    from stepwatch.zones import Zone, ZoneSet
    from stepwatch.pick_detector import PickDetector
    zones = ZoneSet([Zone("B1", "Bin 1", "box", [(0, 0), (100, 0), (100, 100), (0, 100)])])
    det = PickDetector(200, 4, 10, hold_ms=1000)
    out, t = [], 0

    def go(p, secs):
        nonlocal t
        for _ in range(round(secs * 10)):
            out.extend((e.type, e.zone, t) for e in det.update({"H0": p} if p else {}, zones, t))
            t += 100
    go((50, 50), 0.6)            # not long enough
    go((300, 300), 1)
    assert out == []
    go((50, 50), 1.5)            # 1 s inside: PICK at 1 s, while the hand is still there, and only once
    assert out == [("PICK", "B1", t - 1500 + 1000)]
    go((300, 300), 1)            # leaving gives no second pick
    go((50, 50), 1.2)            # a new visit: a new pick
    assert len(out) == 2
