"""The pen and notebook task: simple setup, then full runs with scripted hands and objects."""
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
from stepwatch import app  # noqa: E402
from stepwatch.app import Station  # noqa: E402
from stepwatch.hand_tracker import HandIdAssigner  # noqa: E402
from stepwatch.pick_detector import PickDetector  # noqa: E402
from stepwatch.presence import PresenceChecker  # noqa: E402
from stepwatch.zones import Zone, ZoneSet  # noqa: E402

CFG = os.path.join(ROOT, "config_pen_notebook")
P, N = pen_notebook.ITEMS[0][0], pen_notebook.ITEMS[1][0]     # ids used in pick_lists.json
AT = {P: (1070, 450), N: (290, 460), "WRITE": (700, 480)}
AWAY = (700, 120)
BG = np.random.default_rng(1).integers(90, 170, (720, 1280, 3), np.uint8)     # patterned cloth
BG = cv2.GaussianBlur(BG, (31, 31), 0)


def picture(objects):
    f = BG.copy()
    if P in objects:
        cv2.line(f, (930, 480), (1210, 420), (30, 30, 30), 24)
    if N in objects:
        cv2.rectangle(f, (90, 330), (490, 590), (170, 215, 60), -1)
    return f


def click(s, x, y):
    s.on_mouse(cv2.EVENT_LBUTTONDOWN, x, y)
    s.on_mouse(cv2.EVENT_LBUTTONUP, x, y)


@pytest.fixture(autouse=True)
def names(monkeypatch):
    monkeypatch.setattr(pen_notebook, "ITEMS", [(P, "Pen", *pen_notebook.ITEMS[0][2:]), (N, "Notebook", *pen_notebook.ITEMS[1][2:])])


def set_stop(cfg, on):
    path = os.path.join(cfg, "settings.json")
    s = json.load(open(path, encoding="utf-8"))
    s["stop_on_error"] = on
    json.dump(s, open(path, "w", encoding="utf-8"))


@pytest.fixture
def cfg(tmp_path):
    """The task goes on after a mistake, whatever settings.json says (see stop_cfg for the other way)."""
    for f in ("settings.json", "pick_lists.json"):
        shutil.copy(os.path.join(CFG, f), tmp_path / f)
    set_stop(str(tmp_path), False)
    return str(tmp_path)


@pytest.fixture
def stop_cfg(cfg):
    set_stop(cfg, True)
    return cfg


def do_setup(cfg):
    s = Setup(cfg)
    s.frame = picture({P, N})
    click(s, *AT[P])
    click(s, *AT[N])
    assert s.ready, s.note
    s.on_space()
    assert s.done
    return s


def run(cfg, script, fps=10, st=None):
    """script: list of (seconds, [hand points], objects now lying in their place). st: go on with this station."""
    if st is None:
        do_setup(cfg)
        load = lambda n: json.load(open(os.path.join(cfg, n), encoding="utf-8"))  # noqa: E731
        st = Station(load("settings.json"), ZoneSet.load(os.path.join(cfg, "zones.json")), load("pick_lists.json"),
                     empty_pictures_folder=os.path.join(cfg, "empty_pictures"))
        assert st.missing_empty == []
        st.test_k = 0
    tracker = type("T", (), {"detect": lambda self, f, t: [[p] * 21 for p in self.pts]})()
    for secs, pts, objs in script:
        frame = picture(objs)
        for _ in range(round(secs * fps)):
            tracker.pts = pts
            st.process(frame, tracker, st.test_k * 1000 / fps)
            st.test_k += 1
    st.draw(picture(set()), st.test_k * 1000 / fps)
    return st


BOTH, NB, PEN, NONE = {P, N}, {N}, {P}, set()
START = [(1, [AWAY], BOTH)]
TAKE_PEN = [(.5, [AT[P]], BOTH), (.3, [AT[P]], NB), (1.5, [AWAY], NB)]
TAKE_NB = [(.5, [AT[N]], NB), (.3, [AT[N]], NONE), (1, [AWAY], NONE)]
WRITE = [(6, [AT["WRITE"]], NONE), (1, [AWAY], NONE)]
PUT_NB = [(.5, [AT[N]], NONE), (.3, [AT[N]], NB), (1.5, [AWAY], NB)]
PUT_PEN = [(.5, [AT[P]], NB), (.3, [AT[P]], BOTH), (4, [AWAY], BOTH)]


def codes(st):
    return [a.code for a in st.verifier.alerts if a.is_error]


def test_correct_task(cfg):
    st = run(cfg, START + TAKE_PEN + TAKE_NB + WRITE + PUT_NB + PUT_PEN)
    assert st.last_result and st.last_result.result == "OK", st.last_result
    assert all(s["object_ok"] is True for s in st.last_result.steps if s["expect"])
    assert st.result_text("OK") == "ALL CORRECT"


def test_notebook_before_pen_is_warned(cfg):
    st = run(cfg, START + [(.5, [AT[N]], BOTH), (.3, [AT[N]], PEN), (1.5, [AWAY], PEN)])
    assert st.verifier.alerts[0].message == "Step 1 missed: Pick Pen"


def test_reach_without_taking_pen_changes_nothing(cfg):
    st = run(cfg, START + [(.8, [AT[P]], BOTH), (1.5, [AWAY], BOTH)])
    assert not st.verifier.active and st.next_text() == "Pick Pen"
    st = run(cfg, START + [(.8, [AT[P]], BOTH), (1.5, [AWAY], BOTH)]
             + TAKE_PEN + TAKE_NB + WRITE + PUT_NB + PUT_PEN)
    assert st.last_result.result == "OK"


def test_no_writing_is_warned(cfg):
    st = run(cfg, START + TAKE_PEN + TAKE_NB + [(2, [AWAY], NONE)] + PUT_NB + PUT_PEN)
    assert [a.message for a in st.verifier.alerts] == ["Step 3 missed: Write"] and st.last_result.result == "NG"


def test_pen_put_back_before_notebook(cfg):
    pen_back = [(.5, [AT[P]], NONE), (.3, [AT[P]], PEN), (2, [AWAY], PEN)]
    st = run(cfg, START + TAKE_PEN + TAKE_NB + WRITE + pen_back)
    assert [a.message for a in st.verifier.alerts] == ["Pen put back at the wrong time. Next: Put Notebook back"]
    st = run(cfg, START + TAKE_PEN + TAKE_NB + WRITE + pen_back
             + [(.5, [AT[N]], PEN), (.3, [AT[N]], BOTH), (4, [AWAY], BOTH)])
    assert st.last_result and st.last_result.result == "NG"       # it ends, although the pen was not moved again


NB_FIRST = [(.5, [AT[N]], BOTH), (.3, [AT[N]], PEN), (1.5, [AWAY], PEN)]


def test_with_stop_on_error_a_correct_task_is_ok(stop_cfg):
    st = run(stop_cfg, START + TAKE_PEN + TAKE_NB + WRITE + PUT_NB + PUT_PEN)
    assert st.last_result.result == "OK" and not st.locked
    flicker = [(1, [], NB), (.8, [], BOTH), (1.5, [], NB)]      # the pen seems back for a moment: still no mistake
    st = run(stop_cfg, START + flicker + TAKE_NB + WRITE + PUT_NB + PUT_PEN)
    assert st.last_result.result == "OK" and not st.locked


def test_first_mistake_stops_the_task_and_nothing_counts_after_it(stop_cfg):
    take_pen_too = [(.5, [AT[P]], PEN), (.3, [AT[P]], NONE), (1.5, [AWAY], NONE)]
    st = run(stop_cfg, START + NB_FIRST + take_pen_too + WRITE)
    assert st.locked and not st.verifier.active and st.last_result.result == "NG"
    assert [a.message for a in st.verifier.alerts] == ["Step 1 missed: Pick Pen"]       # later steps are not listed
    assert st.banner[0] == "NOT CORRECT: Step 1 missed: Pick Pen"
    assert st.next_text() == "STOPPED.  Put everything back, then press SPACE"


def test_no_writing_stops_when_the_notebook_comes_back(stop_cfg):
    st = run(stop_cfg, START + TAKE_PEN + TAKE_NB + [(2, [AWAY], NONE)] + PUT_NB + PUT_PEN)
    assert st.locked and [a.message for a in st.verifier.alerts] == ["Step 3 missed: Write"]


def test_pen_back_too_early_stops_the_task(stop_cfg):
    pen_back = [(.5, [AT[P]], NONE), (.3, [AT[P]], PEN), (2, [AWAY], PEN)]
    st = run(stop_cfg, START + TAKE_PEN + TAKE_NB + WRITE + pen_back)
    assert st.locked and [a.code for a in st.verifier.alerts] == ["OUT_OF_ORDER"]


def test_after_a_stop_space_then_a_correct_task_is_ok(stop_cfg):
    nb_back = [(.5, [AT[N]], PEN), (.3, [AT[N]], BOTH), (2, [AWAY], BOTH)]
    st = run(stop_cfg, START + NB_FIRST + nb_back)          # putting things back does not start a new task
    assert st.locked and not st.verifier.active
    st.unlock(st.test_k * 100)
    assert not st.locked and st.banner is None and not st.verifier.active and st.next_text() == "Pick Pen"
    st = run(stop_cfg, TAKE_PEN + TAKE_NB + WRITE + PUT_NB + PUT_PEN, st=st)
    assert st.last_result.result == "OK" and codes(st) == []


def test_hand_is_never_needed_not_even_for_writing(cfg):
    st = run(cfg, [(1, [], BOTH), (2, [], NB), (8, [], NONE), (2, [], NB), (4, [], BOTH)])
    assert st.last_result and st.last_result.result == "OK", st.last_result


def test_space_during_the_task_starts_again_without_a_flood_of_warnings(cfg):
    st = run(cfg, START + TAKE_PEN)
    st.start_cycle(99999)
    assert codes(st) == [] and st.next_text() == "First put the Pen in place"


def test_two_hands_and_short_dropouts_are_not_extra_picks(cfg):
    x, y = AT[N]
    two = [(.5, [(x - 150, y), (x + 150, y)], NB), (.1, [], NB), (.3, [(x - 150, y), (x + 150, y)], NONE),
           (.8, [AWAY, (x + 150, y)], NONE), (1.5, [AWAY], NONE)]
    write = [(1.5, [AT["WRITE"]], NONE), (.2, [], NONE), (4, [AT["WRITE"]], NONE), (1, [AWAY], NONE)]
    st = run(cfg, START + TAKE_PEN + two + write + PUT_NB + PUT_PEN)
    assert st.last_result and st.last_result.result == "OK", st.last_result


def test_one_missed_detection_is_still_one_pick():
    z = ZoneSet([Zone("PEN", "Pen", "box", [(100, 100), (300, 100), (300, 300), (100, 300)])])
    ids, det, n = HandIdAssigner(), PickDetector(200, 4, 10), 0
    for k in range(40):
        pts = [] if k == 10 else [(200, 200) if 3 <= k < 20 else (200, 500)]
        n += sum(e.type == "PICK" for e in det.update(ids.assign(pts), z, k * 100))
    assert n == 1


def test_lost_hand_gets_a_new_id_after_keep_frames():
    ids = HandIdAssigner(keep_frames=3)
    first = set(ids.assign([(100, 100)]))
    for _ in range(3):
        assert ids.assign([]) == {}
    assert set(ids.assign([(110, 100)])) == first
    for _ in range(4):
        ids.assign([])
    assert set(ids.assign([(110, 100)])) != first


def test_warning_names_the_right_next_step(cfg):
    st = run(cfg, START + TAKE_PEN + TAKE_NB + WRITE)
    assert st.verifier.expected_text() == "Put Notebook back"


class FlakyCapture:
    """A camera that fails for a while. `script`: result of each read; new captures continue the same script."""
    script, opened = [], 0

    def __init__(self, *a):
        FlakyCapture.opened += 1

    def isOpened(self):
        return True

    def set(self, *a):
        return True

    def release(self):
        pass

    def read(self):
        ok = FlakyCapture.script.pop(0) if FlakyCapture.script else True
        return ok, (np.zeros((720, 1280, 3), np.uint8) if ok else None)


def test_camera_that_fails_for_a_moment_does_not_stop_the_program(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(app.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(app.cv2, "VideoCapture", FlakyCapture)
    FlakyCapture.script, FlakyCapture.opened = [True, False, True], 0
    cam = app.Camera({}, give_up_s=20)
    assert cam.read()[1] is not None
    assert cam.read() == (True, None)                 # one bad picture
    assert cam.read()[1] is not None and FlakyCapture.opened == 1
    FlakyCapture.script = [False] * 8                 # gone for longer: it is opened again
    got = []
    for _ in range(12):
        clock[0] += 1
        got.append(cam.read()[1] is not None)
    assert got[-1] and FlakyCapture.opened > 1
    FlakyCapture.script = [False] * 100
    for _ in range(25):
        clock[0] += 1
        last = cam.read()
    assert last == (False, None)                      # really gone


class PickyCamera(FlakyCapture):
    """A camera that gives no pictures in MJPG (when `likes_mjpg` is False)."""
    likes_mjpg = False

    def __init__(self, *a):
        self.mjpg = False

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_FOURCC:
            self.mjpg = value == cv2.VideoWriter_fourcc(*"MJPG")
        return True

    def read(self):
        ok = PickyCamera.likes_mjpg or not self.mjpg
        return ok, (np.zeros((720, 1280, 3), np.uint8) if ok else None)


def test_camera_is_asked_for_mjpg_and_opened_normally_if_it_cannot(monkeypatch):
    monkeypatch.setattr(app.cv2, "VideoCapture", PickyCamera)
    for likes in (True, False):
        PickyCamera.likes_mjpg = likes
        cap = app.open_source({"camera_mjpg": True}, None)
        assert cap.mjpg is likes and cap.read()[0]


def test_any_object_can_be_first(cfg):
    s = Setup(cfg)
    s.frame = picture(BOTH)
    click(s, *AT[N])                                          # the big one first
    click(s, *AT[P])
    assert s.ready, s.note
    big, small = s.zones
    assert (big.presence["min_changed"], small.presence["min_changed"]) == (0.7, 0.5)
    for z, area in ((big, 400 * 260), (small, 280 * 24)):
        assert .7 * area < cv2.contourArea(np.array(z.presence["outline"], np.int32)) < 1.3 * area


def test_long_thin_object_is_found_whole(cfg):
    s = Setup(cfg)
    s.frame = picture(BOTH)
    cv2.line(s.frame, (120, 660), (1160, 640), (40, 40, 160), 22)       # longer than the part searched for small things
    click(s, 640, 650)
    assert s.ready is False and len(s.zones) == 1, s.note
    xs = [x for x, _ in s.zones[0].presence["outline"]]
    assert max(xs) - min(xs) > 950 and s.zones[0].presence["min_changed"] == 0.7


def test_more_pictures_a_second_still_wait_half_a_second(cfg):
    # 20 pictures a second: 6 equal readings take only 0.3 s, but a change must also last 0.5 s
    gone_for_04s = START + [(.5, [AT[P]], BOTH), (.4, [AWAY], NB)]
    path = os.path.join(cfg, "settings.json")
    s = json.load(open(path, encoding="utf-8"))
    assert s["presence_stable_ms"] == 500
    json.dump({**s, "presence_stable_ms": 0}, open(path, "w", encoding="utf-8"))
    assert run(cfg, gone_for_04s, fps=20).obj_state[P] is False          # without the rule: already "taken"
    json.dump(s, open(path, "w", encoding="utf-8"))
    st = run(cfg, gone_for_04s, fps=20)
    assert st.obj_state[P] is True and not st.verifier.active
    st = run(cfg, [(.3, [AWAY], NB)], fps=20, st=st)
    assert st.obj_state[P] is False and st.verifier.active
    st = run(cfg, TAKE_NB + WRITE + PUT_NB + PUT_PEN, fps=20, st=st)
    assert st.last_result.result == "OK", st.last_result


def test_pen_that_seems_back_for_a_moment_is_no_mistake(cfg):
    flicker = [(1, [], NB), (.8, [], BOTH), (1.5, [], NB)]
    st = run(cfg, START + flicker + TAKE_NB + WRITE + PUT_NB + PUT_PEN)
    assert st.last_result and st.last_result.result == "OK", st.last_result


def test_task_ends_when_everything_is_back_too_early(cfg):
    quick = [(1, [], NONE), (1, [], NB), (1, [], BOTH)]        # notebook up and down at once, then the pen back
    st = run(cfg, START + TAKE_PEN + quick + [(6, [], BOTH)])
    assert not st.verifier.active and st.last_result.result == "NG"


def test_notebook_moved_only_partly_aside_counts_as_taken(cfg):
    st = run(cfg, START + TAKE_PEN)
    f = picture(NONE)
    cv2.rectangle(f, (90, 170), (490, 430), (170, 215, 60), -1)      # 160 px further up, still partly in its place
    tracker = type("T", (), {"detect": lambda self, f, t: []})()
    for k in range(12):
        st.process(f, tracker, 100000 + k * 100)
    assert st.obj_state[N] is False


def test_seconds_of_writing_are_shown(cfg):
    st = run(cfg, START + TAKE_PEN + TAKE_NB + [(2, [], NONE)])
    assert st.next_text().startswith("Write   (") and st.next_text().endswith("of 5 seconds)")


def patterned(objects, slide=0):
    cloth = np.full((720, 1280, 3), (210, 215, 220), np.uint8)
    for y in range(20, 720, 60):
        for x in range(20, 1280, 60):
            cv2.circle(cloth, (x, y), 18, (70, 60, 140), -1)
    f, on = np.roll(cloth, slide, 1), np.any(picture(objects) != picture(NONE), axis=2)
    f[on] = picture(objects)[on]
    return f


def test_click_outlines_only_the_object_even_on_patterned_cloth(cfg):
    s = Setup(cfg)
    s.frame = patterned(BOTH)
    click(s, 1070, 462)                                       # not exactly on the pen
    click(s, *AT[N])
    assert s.ready, s.note
    for z, area in zip(s.zones, (280 * 24, 400 * 260)):
        assert .7 * area < cv2.contourArea(np.array(z.presence["outline"], np.int32)) < 1.3 * area
    pc = PresenceChecker("")
    for objects in (NONE, PEN, NB, BOTH):                     # the cloth has moved: still right
        f = patterned(objects, 23)
        assert {z.id for z in s.zones if pc.measure(None, z, f) >= z.presence["min_changed"]} == objects


def test_click_on_cloth_is_refused_and_r_starts_again(cfg):
    s = Setup(cfg)
    s.frame = patterned(BOTH)
    for x, y in ((700, 150), (620, 620)):
        click(s, x, y)
        assert not s.zones and "not the Pen" in s.note
    s.on_space()
    assert not s.done and "First: Click on the Pen" in s.note
    click(s, *AT[P])
    click(s, *AT[P])                                      # the pen again instead of the notebook
    assert len(s.zones) == 1 and "not the Notebook" in s.note
    s.restart()
    assert not s.zones
