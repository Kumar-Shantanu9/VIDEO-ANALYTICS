"""Live labels: make bins and objects with the mouse on the running picture, name them, and count."""
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import live_label  # noqa: E402
from live_label import FileSource, LiveLabeler, shown  # noqa: E402
from stepwatch.zones import ZoneSet  # noqa: E402

PEN_AT, BOOK_AT, AWAY = (1070, 450), (290, 460), (700, 650)
BIN = ((100, 60), (360, 240))
IN_BIN = (230, 150)
BG = cv2.GaussianBlur(np.random.default_rng(1).integers(90, 170, (720, 1280, 3), np.uint8), (31, 31), 0)


def picture(objects=("pen", "book")):
    f = BG.copy()
    if "pen" in objects:
        cv2.line(f, (930, 480), (1210, 420), (30, 30, 30), 24)
    if "book" in objects:
        cv2.rectangle(f, (90, 330), (490, 590), (170, 215, 60), -1)
    return f


class Hand:
    """Fake hand tracker: all 21 points of each hand at the given place."""
    pts = []

    def detect(self, frame, t_ms):
        return [[p] * 21 for p in self.pts]


@pytest.fixture
def lab(tmp_path):
    said = []
    lab = LiveLabeler(str(tmp_path), dict(live_label.DEFAULTS), log=None, say=said.append)
    lab.said, lab.hand, lab.k = said, Hand(), 0
    play(lab, 0.1, [], ("pen", "book"))
    return lab


def play(lab, secs, pts, objects, fps=10):
    frame = picture(objects)
    for _ in range(round(secs * fps)):
        lab.hand.pts = pts
        lab.process(frame, lab.k * 1000 / fps, lab.hand)
        lab.k += 1


def drag(lab, a, b, flags=0):
    lab.on_mouse(cv2.EVENT_LBUTTONDOWN, *a, flags)
    lab.on_mouse(cv2.EVENT_MOUSEMOVE, (a[0] + b[0]) // 2, (a[1] + b[1]) // 2, flags)
    lab.on_mouse(cv2.EVENT_MOUSEMOVE, *b, flags)
    lab.on_mouse(cv2.EVENT_LBUTTONUP, *b, flags)


def click(lab, p, flags=0):
    lab.on_mouse(cv2.EVENT_LBUTTONDOWN, *p, flags)
    lab.on_mouse(cv2.EVENT_LBUTTONUP, *p, flags)


def keys(lab, text):
    for c in text:
        lab.on_key(ord(c))


def saved(lab):
    return [z.id for z in ZoneSet.load(lab.path).zones]


def test_drag_makes_a_bin_and_enter_keeps_the_name(lab):
    drag(lab, *BIN)
    assert lab.mode == "name" and lab.text == "BIN 1"
    lab.on_key(13)
    assert saved(lab) == ["BIN 1"] and lab.note == "Saved: BIN 1"
    again = LiveLabeler(lab.config, dict(live_label.DEFAULTS), log=None, say=lambda s: None)
    assert [z.id for z in again.labels] == ["BIN 1"]


def test_typing_replaces_the_name_and_backspace_works(lab):
    drag(lab, *BIN)
    keys(lab, "Screwx")
    lab.on_key(8)
    keys(lab, "s/")                      # "/" is not allowed in a name: left out
    lab.on_key(13)
    assert saved(lab) == ["Screws"]


def test_same_name_twice_is_refused(lab):
    drag(lab, *BIN)
    keys(lab, "Box A")
    lab.on_key(13)
    drag(lab, (500, 60), (700, 240))
    keys(lab, "box a")
    lab.on_key(13)
    assert lab.mode == "name" and "already a label called box a" in lab.note
    lab.on_key(27)
    assert saved(lab) == ["Box A"] and lab.mode is None


def test_the_bin_ends_where_the_mouse_is_let_go(lab):
    lab.on_mouse(cv2.EVENT_LBUTTONDOWN, 100, 60)
    lab.on_mouse(cv2.EVENT_MOUSEMOVE, 300, 200)
    lab.on_mouse(cv2.EVENT_LBUTTONUP, 360, 240)
    lab.on_key(13)
    assert ZoneSet.load(lab.path).zones[0].polygon[2] == (360.0, 240.0)


def test_tiny_drag_is_not_a_bin(lab):
    drag(lab, (100, 100), (112, 112))
    assert lab.mode is None and "too small" in lab.note


def test_hand_in_and_out_of_a_bin_counts_picks(lab):
    drag(lab, *BIN)
    lab.on_key(13)
    play(lab, 1.2, [IN_BIN], ("pen", "book"))
    assert lab.picks == {"BIN 1": 1}                # counted after 1 s, while the hand is still in the bin
    play(lab, 1, [AWAY], ("pen", "book"))
    assert lab.picks == {"BIN 1": 1}                # leaving gives no second pick
    play(lab, 1.2, [IN_BIN], ("pen", "book"))
    play(lab, 1, [AWAY], ("pen", "book"))
    play(lab, .6, [IN_BIN], ("pen", "book"))     # less than 1 s in the bin: no pick
    play(lab, 1, [AWAY], ("pen", "book"))
    assert lab.picks == {"BIN 1": 2}
    assert any(s.endswith("PICK BIN 1  (hand H0)") for s in lab.said)


def test_shift_click_on_an_object_then_taken_and_put_back_are_counted(lab):
    click(lab, PEN_AT, cv2.EVENT_FLAG_SHIFTKEY)
    assert lab.mode == "name" and lab.text == "OBJ 1"
    keys(lab, "pen")
    lab.on_key(13)
    play(lab, 1, [AWAY], ("pen", "book"))
    assert lab.obj_state["pen"] is True and lab.taken == {}
    play(lab, .5, [PEN_AT], ("pen", "book"))
    play(lab, .3, [PEN_AT], ("book",))
    play(lab, 1.5, [AWAY], ("book",))
    assert lab.taken == {"pen": 1} and lab.obj_state["pen"] is False
    play(lab, .5, [PEN_AT], ("book",))
    play(lab, .3, [PEN_AT], ("pen", "book"))
    play(lab, 1.5, [AWAY], ("pen", "book"))
    assert lab.put == {"pen": 1} and lab.obj_state["pen"] is True
    assert [s.split("s  ", 1)[1] for s in lab.said if "TAKEN" in s or "PUT BACK" in s] == ["TAKEN pen", "PUT BACK pen"]


def test_click_where_no_parts_are_found_places_a_box_at_the_click(lab):
    click(lab, (700, 120))
    assert lab.mode == "name" and lab.note.startswith("Parts not found exactly")
    lab.on_key(13)
    assert ZoneSet.load(lab.path).zones[0].polygon == [(620.0, 40.0), (780.0, 40.0), (780.0, 200.0), (620.0, 200.0)]


def bin_with_parts():
    """A blue bin on a light shelf, with a pile of yellow rings in its upper part."""
    f = np.full((720, 1280, 3), 215, np.uint8)
    cv2.rectangle(f, (300, 100), (560, 520), (200, 90, 40), -1)              # blue bin (BGR)
    rng = np.random.default_rng(3)
    for _ in range(40):
        x, y = rng.integers(340, 500), rng.integers(140, 230)
        cv2.circle(f, (int(x), int(y)), 11, (60, 200, 230), -1)              # yellow rings
        cv2.circle(f, (int(x), int(y)), 4, (200, 90, 40), -1)
    return f


def test_click_on_the_parts_finds_the_pile():
    box = live_label.items_at(bin_with_parts(), (420, 180))
    assert box is not None
    (x0, y0), (x1, _), (_, y1), _ = box
    m = live_label.ITEM_MARGIN_PX
    assert 329 - m - 2 <= x0 <= 329 - m + 15 and 511 + m - 15 <= x1 <= 511 + m + 2      # the pile and room for the hand
    assert y1 < 330                                                                         # not the whole bin
    assert live_label.items_at(bin_with_parts(), (420, 450)) is None       # empty bin floor: nothing to find
    assert live_label.items_at(bin_with_parts(), (900, 400)) is None       # the shelf: no bin there


def test_click_on_parts_in_the_window_makes_a_bin(lab):
    lab.process(bin_with_parts(), 0, lab.hand)
    click(lab, (420, 180))
    assert lab.mode == "name" and lab.note == ""
    keys(lab, "Yellow rings")
    lab.on_key(13)
    assert saved(lab) == ["Yellow rings"]


def test_shift_click_finds_an_object_inside_a_bin(lab):
    drag(lab, (60, 300), (520, 620))          # a bin around the notebook
    lab.on_key(13)
    click(lab, BOOK_AT)
    assert lab.mode is None and lab.selected == "BIN 1"     # a plain click selects the bin
    click(lab, BOOK_AT, cv2.EVENT_FLAG_SHIFTKEY)
    assert lab.mode == "name" and lab.text == "OBJ 1"


def test_select_and_move_a_bin_then_fit_a_corner(lab):
    drag(lab, *BIN)
    lab.on_key(13)
    click(lab, IN_BIN)
    assert lab.selected == "BIN 1"
    drag(lab, IN_BIN, (IN_BIN[0] + 50, IN_BIN[1] + 20))
    poly = ZoneSet.load(lab.path).zones[0].polygon
    assert poly[0] == (150.0, 80.0) and poly[2] == (410.0, 260.0)
    drag(lab, (150, 80), (130, 70))           # top left corner
    assert ZoneSet.load(lab.path).zones[0].polygon[0] == (130.0, 70.0)


def test_a_small_click_on_a_label_does_not_move_it(lab):
    drag(lab, *BIN)
    lab.on_key(13)
    drag(lab, IN_BIN, (IN_BIN[0] + 4, IN_BIN[1] + 4))
    assert ZoneSet.load(lab.path).zones[0].polygon[0] == (100.0, 60.0)


def test_rename_keeps_the_counts(lab):
    drag(lab, *BIN)
    lab.on_key(13)
    play(lab, 1.2, [IN_BIN], ("pen", "book"))
    play(lab, 1, [AWAY], ("pen", "book"))
    click(lab, IN_BIN)
    lab.on_key(ord("n"))
    assert lab.mode == "name" and lab.text == "BIN 1"
    keys(lab, "Washers")
    lab.on_key(13)
    assert saved(lab) == ["Washers"] and lab.picks == {"Washers": 1}


def test_delete_with_d_or_the_delete_key(lab):
    drag(lab, *BIN)
    lab.on_key(13)
    drag(lab, (500, 60), (700, 240))
    lab.on_key(13)
    click(lab, IN_BIN)
    lab.on_key(ord("d"))
    click(lab, (600, 150))
    lab.on_key(live_label.DELETE_KEYS[0])
    assert saved(lab) == []


def test_q_quits_but_is_a_letter_while_naming(lab):
    drag(lab, *BIN)
    assert lab.on_key(ord("q")) is False and lab.text == "q"
    lab.on_key(13)
    assert lab.on_key(ord("q")) is True


def test_space_pauses_and_counts_can_be_cleared(lab):
    lab.on_key(ord(" "))
    assert lab.paused
    lab.picks = {"x": 3}
    lab.on_key(ord("c"))
    assert lab.picks == {} and not lab.events


def test_screen_is_drawn_with_labels_hands_and_name_box(lab):
    drag(lab, *BIN)
    lab.on_key(13)
    click(lab, PEN_AT, cv2.EVENT_FLAG_SHIFTKEY)
    play(lab, .5, [IN_BIN], ("pen", "book"))
    img = lab.draw()
    assert img.shape == (720 + live_label.BAR_H + live_label.TAB_H, 1280 + live_label.PANEL_W, 3)


def test_password_is_not_shown():
    assert shown("rtsp://admin:secret@10.0.0.5:554/stream1") == "rtsp://***@10.0.0.5:554/stream1"
    assert shown(None) == "camera 0"


def test_video_file_plays_and_time_goes_on_after_a_restart(tmp_path):
    path = str(tmp_path / "v.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(6):
        out.write(np.full((48, 64, 3), i * 40, np.uint8))
    out.release()
    src = FileSource(path)
    times = []
    while True:
        ok, frame = src.read()
        if not ok:
            break
        times.append(src.time_ms())
    assert len(times) == 6 and times == sorted(times) and src.ended
    src.restart()
    ok, _ = src.read()
    assert ok and src.time_ms() > times[-1]
    src.release()



# ---------------------------------------------------------------- 1 label, 2 order, 3 check: all on the screen
BOXES = {"Blue rings": ((100, 60), (300, 240)), "Yellow rings": ((340, 60), (540, 240)), "Nuts": ((580, 60), (780, 240))}


def mid(name):
    (x0, y0), (x1, y1) = BOXES[name]
    return ((x0 + x1) // 2, (y0 + y1) // 2)


def three_bins(lab):
    for name, (a, b) in BOXES.items():
        drag(lab, a, b)
        keys(lab, name)
        lab.on_key(13)


def button(lab, i):
    """Click on button i (0, 1, 2) under the picture."""
    lab.draw()
    lab.on_mouse(cv2.EVENT_LBUTTONDOWN, int((i + 0.5) * lab.tab_w), lab.tab_top + 20)


def pick(lab, name, secs_in=1.2):
    play(lab, secs_in, [mid(name)], ())
    play(lab, 1, [AWAY], ())


def test_set_the_order_by_clicking_bins(lab):
    three_bins(lab)
    button(lab, 1)
    assert lab.screen == "order"
    for name in ("Nuts", "Nuts", "Yellow rings", "Blue rings"):
        click(lab, mid(name))
    assert lab.order == [["Nuts", 2], ["Yellow rings", 1], ["Blue rings", 1]]
    lab.on_key(8)                                        # BACKSPACE: the last one off again
    click(lab, (1000, 600))                              # not a bin
    assert lab.order == [["Nuts", 2], ["Yellow rings", 1]] and lab.note.startswith("Click inside a bin")
    import json
    steps = json.load(open(lab.order_path))["models"][0]["steps"]
    assert steps == [{"type": "pick", "zone": "Nuts", "count": 2}, {"type": "pick", "zone": "Yellow rings", "count": 1}]
    again = LiveLabeler(lab.config, dict(live_label.DEFAULTS), log=None, say=lambda s: None)
    assert again.order == lab.order                      # still there after a restart


def test_check_on_the_screen_ok_then_a_mistake_goes_on_at_the_same_step(lab):
    three_bins(lab)
    lab.on_key(ord("2"))
    for name in ("Nuts", "Nuts", "Yellow rings", "Blue rings"):
        click(lab, mid(name))
    button(lab, 2)
    assert lab.screen == "check" and lab.station is not None

    def go(pts, secs):
        for _ in range(round(secs * 10)):
            lab.hand.pts = pts
            lab.step(picture(()), lab.k * 100, lab.hand)
            lab.k += 1

    def pick(name):
        go([mid(name)], 1.2)
        go([AWAY], 1)
    for name in ("Nuts", "Nuts", "Yellow rings", "Blue rings"):
        pick(name)
    go([AWAY], 3)
    assert lab.station.last_result.result == "OK"

    # second task: Nuts once, then by mistake Blue rings
    pick("Nuts")
    pick("Blue rings")
    st = lab.station
    assert st.locked and st.held and st.verifier.active
    assert st.verifier.counts[0] == 1                            # the first Nuts pick still counts
    assert st.next_text().startswith("STOPPED.  Put it back and press SPACE.   Then: Nuts")
    pick("Yellow rings")                                         # nothing counts while stopped
    assert st.verifier.counts[2] == 0
    assert lab.draw().shape[0] > lab.tab_top                     # the check screen has the buttons too
    lab.on_key(ord(" "))                                         # SPACE: go on at the same step
    assert not st.locked and st.verifier.counts[0] == 1
    for name in ("Nuts", "Yellow rings", "Blue rings"):          # only the rest, not from step 1
        pick(name)
    go([AWAY], 3)
    assert st.last_result.result == "NG_FIXED" and st.result_text("NG_FIXED") == "CORRECTED"
    button(lab, 0)
    assert lab.screen == "label" and lab.station is None


def test_check_needs_an_order_first(lab):
    three_bins(lab)
    lab.on_key(ord("3"))
    assert lab.screen == "label" and lab.note.startswith("First set the order")


def test_renaming_or_deleting_a_bin_keeps_the_order_right(lab):
    three_bins(lab)
    lab.on_key(ord("2"))
    for name in ("Nuts", "Yellow rings", "Nuts"):
        click(lab, mid(name))
    lab.on_key(ord("1"))
    click(lab, mid("Nuts"))
    lab.on_key(ord("n"))
    keys(lab, "Hex nuts")
    lab.on_key(13)
    assert lab.order == [["Hex nuts", 1], ["Yellow rings", 1], ["Hex nuts", 1]]
    click(lab, mid("Yellow rings"))
    lab.on_key(ord("d"))
    assert lab.order == [["Hex nuts", 2]]


def test_label_keys_do_nothing_on_the_order_screen(lab):
    three_bins(lab)
    lab.on_key(ord("2"))
    lab.on_key(ord("d"))
    lab.on_key(ord("n"))
    assert saved(lab) == list(BOXES) and lab.mode is None


def test_a_new_bin_can_start_right_at_the_corner_of_the_last_one(lab):
    drag(lab, (100, 60), (300, 240))
    keys(lab, "Blue rings")
    lab.on_key(13)
    drag(lab, (306, 60), (500, 240))          # 6 px from the corner of Blue rings
    assert lab.mode == "name"
    keys(lab, "Yellow rings")
    lab.on_key(13)
    assert saved(lab) == ["Blue rings", "Yellow rings"]
