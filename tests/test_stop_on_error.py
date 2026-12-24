"""Stop at the first mistake ("stop_on_error" in settings.json), in the factory mode: a hand reaches into boxes."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from stepwatch.app import Station  # noqa: E402
from stepwatch.zones import ZoneSet  # noqa: E402

CFG = os.path.join(ROOT, "config")
AWAY = (100, 330)
FRAME = np.zeros((720, 1280, 3), np.uint8)


def station(stop):
    load = lambda n: json.load(open(os.path.join(CFG, n), encoding="utf-8"))  # noqa: E731
    settings = load("settings.json")
    settings["stop_on_error"] = stop
    st = Station(settings, ZoneSet.load(os.path.join(CFG, "zones.json")), load("pick_lists.json"), load_empty_pictures=False)
    st.set_model(0, 0)          # Product A: Box 1, Box 3 twice, assembly, Box 3 twice, Box 5
    return st


def play(st, script, t=0.0):
    """script: list of (where the hand is: a zone id or None, seconds). Returns the time at the end."""
    tracker = type("T", (), {"detect": lambda self, f, t: [[self.p] * 21] if self.p else []})()
    for zone, secs in script:
        if zone:
            x, y = np.array(st.zones.by_id[zone].polygon).mean(axis=0)
            tracker.p = (float(x), float(y))
        else:
            tracker.p = AWAY
        for _ in range(round(secs * 10)):
            st.process(FRAME, tracker, t)
            t += 100
    return t


def reach(*zones):
    return [step for z in zones for step in ((z, .5), (None, .6))]


def test_wrong_box_first_stops_the_task():
    st = station(True)
    t = play(st, reach("BOX_3"))
    assert st.locked and not st.verifier.active and st.last_result.result == "NG"
    assert [a.code for a in st.verifier.alerts] == ["MISSED_STEP"]
    play(st, reach("BOX_1", "BOX_3"), t)                    # nothing counts until SPACE
    assert st.locked and not st.verifier.active and st.next_text() == "STOPPED.  Press SPACE to start again"


def test_without_stop_on_error_the_task_goes_on():
    st = station(False)
    play(st, reach("BOX_3"))
    assert not st.locked and st.verifier.active


def test_space_after_a_stop_starts_a_new_task():
    st = station(True)
    t = play(st, reach("BOX_3"))
    st.unlock(t)
    assert not st.locked and st.verifier.active
    t = play(st, reach("BOX_1", "BOX_3", "BOX_3") + [("ASSEMBLY", 2.5), (None, .6)] + reach("BOX_3", "BOX_3", "BOX_5"), t)
    play(st, [(None, 2)], t)
    assert st.last_result.result == "OK" and not st.locked


def test_resume_after_error_goes_on_at_the_same_step():
    st = station(True)
    st.s["resume_after_error"] = True
    t = play(st, reach("BOX_1", "BOX_3", "BOX_5"))              # Box 3 is needed twice: Box 5 is a mistake
    assert st.locked and st.held and st.verifier.active
    assert [a.code for a in st.verifier.alerts if a.is_error] == ["OUT_OF_ORDER"]
    st.unlock(t)
    assert not st.locked and st.verifier.counts[:2] == [1, 1]   # Box 1 and the first Box 3 still count
    t = play(st, reach("BOX_3") + [("ASSEMBLY", 2.5), (None, .6)] + reach("BOX_3", "BOX_3", "BOX_5"), t)
    play(st, [(None, 2)], t)
    assert st.last_result.result == "NG_FIXED"
