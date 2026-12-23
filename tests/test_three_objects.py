"""Three objects instead of two: setup with three clicks, then a full task, then a wrong order."""
import json
import os
import shutil
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pen_notebook  # noqa: E402
from pen_notebook import Setup  # noqa: E402
from stepwatch.app import Station  # noqa: E402
from stepwatch.zones import ZoneSet  # noqa: E402

A, B, C = "OBJ1", "OBJ2", "OBJ3"
AT = {A: (1070, 450), B: (290, 460), C: (210, 160), "WRITE": (700, 480)}
AWAY = (700, 120)
BG = cv2.GaussianBlur(np.random.default_rng(1).integers(90, 170, (720, 1280, 3), np.uint8), (31, 31), 0)
STEPS = ([{"type": "pick", "zone": z, "expect": "taken", "extra_ok": True} for z in (A, B, C)]
         + [{"type": "assemble", "zone": "WRITE", "label": "Write"}]
         + [{"type": "pick", "zone": z, "expect": "placed", "extra_ok": True} for z in (C, B, A)])


def picture(objects):
    f = BG.copy()
    if A in objects:
        cv2.line(f, (930, 480), (1210, 420), (30, 30, 30), 24)               # pen
    if B in objects:
        cv2.rectangle(f, (90, 330), (490, 590), (170, 215, 60), -1)          # notebook
    if C in objects:
        cv2.rectangle(f, (150, 120), (270, 200), (40, 40, 200), -1)          # small red box
    return f


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(pen_notebook, "ITEMS", [(A, "Pen"), (B, "Notebook"), (C, "Box")])
    shutil.copy(os.path.join(ROOT, "config_pen_notebook", "settings.json"), tmp_path / "settings.json")
    s = json.load(open(tmp_path / "settings.json", encoding="utf-8"))
    s["stop_on_error"], s["print_coordinates"] = False, False
    json.dump(s, open(tmp_path / "settings.json", "w", encoding="utf-8"))
    json.dump({"models": [{"model": "Task", "steps": STEPS}]}, open(tmp_path / "pick_lists.json", "w"))
    pen_notebook.check_steps(str(tmp_path))
    return str(tmp_path)


def run(cfg, script, fps=10):
    s = Setup(cfg)
    s.frame = picture({A, B, C})
    for z in (A, B, C):
        assert not s.ready
        s.on_mouse(cv2.EVENT_LBUTTONDOWN, *AT[z])
        assert s.note == "", s.note
    assert s.ready
    s.on_space()
    load = lambda n: json.load(open(os.path.join(cfg, n), encoding="utf-8"))  # noqa: E731
    st = Station(load("settings.json"), ZoneSet.load(os.path.join(cfg, "zones.json")), load("pick_lists.json"),
                 empty_pictures_folder=os.path.join(cfg, "empty_pictures"))
    tracker = type("T", (), {"detect": lambda self, f, t: [[p] * 21 for p in self.pts]})()
    k = 0
    for secs, pts, objs in script:
        frame = picture(objs)
        for _ in range(round(secs * fps)):
            tracker.pts = pts
            st.process(frame, tracker, k * 1000 / fps)
            k += 1
    st.draw(picture(set()), k * 1000 / fps)
    return st


def take(z, before):
    after = before - {z}
    return [(.5, [AT[z]], before), (.3, [AT[z]], after), (1.5, [AWAY], after)], after


def put(z, before):
    after = before | {z}
    return [(.5, [AT[z]], before), (.3, [AT[z]], after), (1.5, [AWAY], after)], after


def script(order_taken, order_back):
    lying = {A, B, C}
    out = [(1, [AWAY], lying)]
    for z in order_taken:
        part, lying = take(z, lying)
        out += part
    out += [(6, [AT["WRITE"]], lying), (1, [AWAY], lying)]
    for z in order_back:
        part, lying = put(z, lying)
        out += part
    return out + [(4, [AWAY], lying)]


def test_three_objects_correct(cfg):
    st = run(cfg, script((A, B, C), (C, B, A)))
    assert st.last_result and st.last_result.result == "OK", st.last_result
    assert [s["object_ok"] for s in st.last_result.steps if s["expect"]] == [True] * 6


def test_three_objects_wrong_order(cfg):
    st = run(cfg, script((A, C, B), (C, B, A)))
    assert st.verifier.alerts[0].message == "Box taken at the wrong time. Next: Pick Notebook"
    assert st.last_result.result == "NG"
