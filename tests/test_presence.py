import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stepwatch.app import Station  # noqa: E402
from stepwatch.presence import PresenceChecker  # noqa: E402
from stepwatch.zones import Zone, ZoneSet  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "config_pen_paper")


def canvas(objects=()):
    f = np.full((720, 1280, 3), 60, np.uint8)
    for (x, y, w, h) in objects:
        cv2.rectangle(f, (x, y), (x + w, y + h), (60, 200, 230), -1)
    return f


def test_present_and_empty_after_stable_frames():
    z = ZoneSet([Zone("PEN", "Pen", "box", [(80, 80), (340, 80), (340, 280), (80, 280)], presence={})])
    pc = PresenceChecker("unused", stable_frames=5)
    pc.capture(canvas(), z, save=False)
    for i in range(6):
        pc.update(canvas([(150, 130, 120, 100)]), z, {}, i * 33)
    assert pc.readings["PEN"].present is True
    for i in range(6, 12):
        pc.update(canvas(), z, {}, i * 33)
    assert pc.readings["PEN"].present is False


def test_hand_near_zone_pauses_reading():
    z = ZoneSet([Zone("PEN", "Pen", "box", [(80, 80), (340, 80), (340, 280), (80, 280)], presence={})])
    pc = PresenceChecker("unused", stable_frames=3)
    pc.capture(canvas(), z, save=False)
    for i in range(5):
        pc.update(canvas([(150, 130, 120, 100)]), z, {"H0": (200, 200)}, i * 33)
    r = pc.readings["PEN"]
    assert r.blocked and r.present is None
    assert pc.reading_after("PEN", 0) is None


def test_reading_after_needs_fresh_reading():
    z = ZoneSet([Zone("PEN", "Pen", "box", [(80, 80), (340, 80), (340, 280), (80, 280)], presence={})])
    pc = PresenceChecker("unused", stable_frames=3)
    pc.capture(canvas(), z, save=False)
    obj = [(150, 130, 120, 100)]
    for i in range(5):
        pc.update(canvas(obj), z, {}, i * 33)          # pen lying there
    assert pc.reading_after("PEN", 0) is True
    for i in range(5, 10):
        pc.update(canvas(obj), z, {"H0": (200, 200)}, i * 33)   # hand in the zone at ~165-300 ms
    assert pc.reading_after("PEN", 165) is None
    for i in range(10, 15):
        pc.update(canvas(obj), z, {}, i * 33)          # hand gone, pen still there
    assert pc.reading_after("PEN", 165) is True


class Script:
    """Scripted hand + scripted objects, frame by frame."""

    def __init__(self, zones):
        self.c = {z.id: z.center() for z in zones.zones}
        self.boxes = {z.id: cv2.boundingRect(np.array(z.polygon, dtype=np.int32)) for z in zones.zones}
        self.frames = []           # (hand point or None, set of zones that hold an object)
        self.objects = {"PEN", "PAPER"}
        self.i = 0

    def rest(self, n):
        self.frames += [((640, 330), set(self.objects))] * n

    def reach(self, zid, change=None, n=12):
        """Hand goes into zid; halfway the object there is taken (change='take') or put back ('put')."""
        for k in range(n):
            if k == n // 2 and change == "take":
                self.objects.discard(zid)
            if k == n // 2 and change == "put":
                self.objects.add(zid)
            self.frames.append((self.c[zid], set(self.objects)))
        self.rest(20)

    def frame(self, k):
        _, objs = self.frames[k]
        out = []
        for zid in objs:
            x, y, w, h = self.boxes[zid]
            out.append((x + w // 4, y + h // 4, w // 2, h // 2))
        return canvas(out)

    def detect(self, frame, t_ms):
        p = self.frames[self.i][0] if self.i < len(self.frames) else None
        self.i += 1
        return [] if p is None else [[p] * 21]


def run_station(script):
    settings = json.load(open(os.path.join(CFG, "settings.json")))
    pick_lists = json.load(open(os.path.join(CFG, "pick_lists.json")))
    zones = ZoneSet.load(os.path.join(CFG, "zones.json"))
    st = Station(settings, zones, pick_lists, load_empty_pictures=False)
    st.capture_empty(canvas(), 0, save=False)
    for k in range(len(script.frames)):
        st.process(script.frame(k), script, k * 33.3)
    st.draw(script.frame(len(script.frames) - 1), len(script.frames) * 33.3)
    return st


def build(script_fn):
    zones = ZoneSet.load(os.path.join(CFG, "zones.json"))
    s = Script(zones)
    s.rest(10)
    script_fn(s)
    s.rest(120)
    return s


def test_pen_paper_correct_cycle_is_ok():
    def go(s):
        s.reach("PEN", "take")
        s.reach("PAPER", "take")
        s.reach("WORK", n=75)
        s.reach("PAPER", "put")
        s.reach("PEN", "put")
    st = run_station(build(go))
    res = st.last_result
    assert res is not None and res.result == "OK", res
    assert all(step["object_ok"] is True for step in res.steps if step["expect"])


def test_hand_goes_to_pen_but_does_not_take_it():
    def go(s):
        s.reach("PEN")                 # reach, but pen stays
        s.reach("PAPER", "take")
        s.reach("WORK", n=75)
        s.reach("PAPER", "put")
        s.reach("PEN")
    st = run_station(build(go))
    codes = [e["code"] for e in st.last_result.errors]
    assert codes == ["NOT_TAKEN"], codes


def test_paper_not_put_back():
    def go(s):
        s.reach("PEN", "take")
        s.reach("PAPER", "take")
        s.reach("WORK", n=75)
        s.reach("PAPER")               # hand goes there, paper not put back
        s.reach("PEN", "put")
    st = run_station(build(go))
    codes = [e["code"] for e in st.last_result.errors]
    assert codes == ["NOT_PLACED"], codes


def test_paper_first_reports_pen_step_missed():
    def go(s):
        s.reach("PAPER", "take")       # paper first: step 1 (take pen) was skipped
    st = run_station(build(go))
    first = st.verifier.alerts[0]
    assert first.code == "MISSED_STEP" and first.step == 1
