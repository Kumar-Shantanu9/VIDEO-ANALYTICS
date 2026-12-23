"""Hand coordinates, events and results in the terminal ("print_coordinates" in settings.json)."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from stepwatch.app import Station  # noqa: E402
from stepwatch.zones import ZoneSet  # noqa: E402

CFG = os.path.join(ROOT, "config")


def station(**extra):
    load = lambda n: json.load(open(os.path.join(CFG, n), encoding="utf-8"))  # noqa: E731
    settings = {**load("settings.json"), "track_point": "palm", **extra}
    st = Station(settings, ZoneSet.load(os.path.join(CFG, "zones.json")), load("pick_lists.json"), load_empty_pictures=False)
    st.set_model(0, 0)
    return st


def play(st, script):
    tracker = type("T", (), {"detect": lambda self, f, t: [[self.p] * 21] if self.p else []})()
    t = 0
    for p, secs in script:
        tracker.p = p
        for _ in range(round(secs * 10)):
            st.process(np.zeros((720, 1280, 3), np.uint8), tracker, t)
            t += 100


def test_coordinates_events_and_results_are_printed(capsys):
    st = station(print_coordinates=True)
    st.print_zones()
    play(st, [((160, 135), .5), ((100, 330), .6), ((640, 135), .5), ((100, 330), .6), (None, .3)])
    out = capsys.readouterr().out
    assert "ZONE BOX_1 (Box 1 Housing): x 60 to 260, y 60 to 210, centre (160, 135)" in out
    assert "hand H0 (160, 135) in Box 1 Housing" in out and "hand H0 (100, 330) in -" in out
    assert "PICK Box 1 Housing  (hand H0)" in out and "no hand" in out
    assert "WARNING Step 2 missed" not in out and "WARNING Wrong box: Box 3 Screw" not in out    # Box 3 is step 2: no warning


def test_all_21_points_can_be_printed(capsys):
    st = station(print_coordinates=True, print_all_points=True)
    play(st, [((160, 135), .1)])
    assert "all 21 points: 0:(160,135) 1:(160,135)" in capsys.readouterr().out


def test_nothing_is_printed_when_it_is_off(capsys):
    st = station(print_coordinates=False)
    play(st, [((160, 135), .5), ((100, 330), .6)])
    assert capsys.readouterr().out == ""
