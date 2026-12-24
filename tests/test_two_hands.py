"""Two hands at the same time: same bin = one pick, two bins = checked in step order, one-hand mode."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import live_label as L  # noqa: E402
from stepwatch.app import Station  # noqa: E402
from stepwatch.hand_tracker import one_hand  # noqa: E402
from stepwatch.pick_detector import PickDetector  # noqa: E402
from stepwatch.zones import Zone, ZoneSet  # noqa: E402


def box(name, x):
    return Zone(name, name, "box", [(x, 60), (x + 200, 60), (x + 200, 240), (x, 240)])


ZONES = ZoneSet([box("Nuts", 100), box("Yellow", 340), box("Blue", 580)])
N, N2, Y, B, AWAY = (200, 150), (230, 170), (440, 150), (680, 150), (640, 600)


class FakeHands:
    """Each point becomes a hand of 21 landmarks around it; `size` makes a hand look nearer (bigger)."""
    def __init__(self):
        self.hands = []

    def detect(self, frame, t_ms):
        return self.hands


def hand(p, size=20):
    x, y = p
    return [(x - size, y - size), (x + size, y + size)] + [(x, y)] * 19


def run(order, script, **extra):
    s = {**L.DEFAULTS, "print_coordinates": False, **extra}
    steps = [{"type": "pick", "zone": z, "count": n} for z, n in order]
    st = Station(s, ZONES, {"models": [{"model": "T", "steps": steps}]}, load_empty_pictures=False)
    tracker, frame, t = FakeHands(), np.zeros((720, 1280, 3), np.uint8), 0
    for hands, secs in script:
        for _ in range(round(secs * 10)):
            tracker.hands = [h if isinstance(h, list) else hand(h) for h in hands]
            st.process(frame, tracker, t)
            t += 100
    return st, [a.message for a in st.verifier.alerts if a.is_error]


def test_two_hands_in_the_same_bin_are_one_pick():
    st, errors = run([("Nuts", 1), ("Yellow", 1)], [([N, N2], 1.3), ([AWAY], 1)])
    assert st.verifier.counts == [1, 0] and errors == [] and not st.locked


def test_two_hands_in_the_same_bin_one_after_the_other_while_the_first_is_still_in_are_one_pick():
    st, errors = run([("Nuts", 2)], [([N], 0.5), ([N, N2], 1.5), ([AWAY], 1)])
    assert st.verifier.counts == [1] and errors == []


def test_the_same_bin_twice_with_two_hands_one_after_the_other_is_two_picks():
    st, errors = run([("Nuts", 2), ("Yellow", 1)], [([N], 1.2), ([AWAY], 0.5), ([N2], 1.2), ([AWAY], 1)])
    assert st.verifier.counts == [2, 0] and errors == []


def test_two_bins_at_the_same_moment_in_the_right_order_is_no_mistake():
    st, errors = run([("Nuts", 1), ("Yellow", 1)], [([N, Y], 1.3), ([AWAY], 3)])
    assert errors == [] and st.last_result.result == "OK"


def test_later_bin_held_first_waits_for_the_other_hand():
    st, errors = run([("Nuts", 1), ("Yellow", 1)], [([Y], 0.3), ([Y, N], 1.3), ([AWAY], 3)])
    assert errors == [] and st.last_result.result == "OK"


def test_a_wrong_bin_is_still_a_mistake_with_two_hands():
    st, errors = run([("Nuts", 1), ("Yellow", 1)], [([N, B], 1.3), ([AWAY], 3)])
    assert st.verifier.counts == [1, 0] and st.locked and len(errors) == 1 and "Blue" in errors[0]


def test_a_wrong_bin_alone_stops_at_once():
    st, errors = run([("Nuts", 1), ("Yellow", 1)], [([Y], 1.1)])
    assert st.locked and errors


def test_one_hand_mode_does_not_count_a_second_hand():
    # the worker's hand (big) picks Nuts then Yellow; a small hand of someone else goes into Blue meanwhile
    script = [([hand(N, 40), hand(B, 10)], 1.3), ([hand(AWAY, 40)], 0.5), ([hand(Y, 40), hand(B, 10)], 1.3),
              ([hand(AWAY, 40)], 3)]
    st, errors = run([("Nuts", 1), ("Yellow", 1)], script, one_hand=True)
    assert errors == [] and st.last_result.result == "OK"
    st, errors = run([("Nuts", 1), ("Yellow", 1)], script)                # with both hands followed: a mistake
    assert errors


def test_one_hand_keeps_following_the_same_hand():
    hands, pts = [hand((100, 100), 40), hand((600, 100), 10)], [(100, 100), (600, 100)]
    assert one_hand(hands, pts) == 0                       # no hand yet: the biggest
    assert one_hand(hands, pts, last=(590, 110)) == 1      # the hand near where it was


def test_detector_merges_only_while_the_other_hand_is_inside():
    d = PickDetector(200, 4, 10, hold_ms=1000)
    picks, t = [], 0
    for pts, secs in [({"A": N, "B": N2}, 1.3), ({}, 1), ({"B": N2}, 1.3)]:
        for _ in range(round(secs * 10)):
            picks += d.update(pts, ZONES, t)
            t += 100
    assert [e.zone for e in picks] == ["Nuts", "Nuts"]          # together = 1, then B again alone = 1


def test_hands_button_and_key(tmp_path):
    lab = L.LiveLabeler(str(tmp_path), dict(L.DEFAULTS), say=lambda *a: None)
    lab.frame = np.zeros((720, 1280, 3), np.uint8)
    lab.draw()
    lab.on_mouse(0, 0, 0, 0, None)
    import cv2
    lab.on_mouse(cv2.EVENT_LBUTTONDOWN, lab.draw().shape[1] - 50, lab.tab_top + 20, 0, None)
    assert lab.s["one_hand"] is True
    assert L.load_json(os.path.join(str(tmp_path), "settings.json"))["one_hand"] is True
    lab.on_key(ord("h"))
    assert lab.s["one_hand"] is False and lab.screen == "label"
