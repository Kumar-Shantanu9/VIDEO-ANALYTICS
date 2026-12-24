"""Live labels: everything on the screen, in one window with three buttons at the bottom:

    1 LABEL BINS    click on the parts in each bin (or drag a box) and type its name
    2 SET ORDER     click the bins in the order the worker must pick (same bin again = one more)
    3 START CHECK   a hand that stays 1 second in a bin = picked; a wrong bin, count or order = red warning,
                    then SPACE goes on at the same step

On the label screen the counts show at once how often a hand reaches into each bin and when each
object is taken or put back.

    python live_label.py                            laptop camera
    python live_label.py --source 1                 second camera (USB)
    python live_label.py --source rtsp://...        IP camera stream
    python live_label.py --source D:\\videos\\a.mp4   a recorded video
    python live_label.py --config config_line1      folder for the labels (default: config_live)

Label screen:  click on the parts in a bin = a box around them (the app finds the pile)    drag a box = own box
               Shift + click on an object = an object that is taken and put back
               click on a label = select it; drag it to move it; drag a corner of a bin to fit it
               N rename   D delete   C counts to 0
Order screen:  click the bins in order    BACKSPACE = remove the last
Check screen:  SPACE = start again after a stop
Everywhere:    keys 1 2 3 = the three screens    H = HANDS 2 / 1 (1 = only the worker's hand counts)
               SPACE pause (label and order screen)    Q quit
Labels and order are saved at once in <config>/zones.json and <config>/pick_lists.json.
Every pick, taken and put back is written to the terminal and to logs/live_<date>.csv.
"""
if __name__ == "__main__":       # started with another Python: use the project's own (.venv)
    import use_venv
    use_venv.ensure(__file__)
import argparse
import csv
import json
import math
import os
import re
import threading
import time
from datetime import datetime

import cv2
import numpy as np

from pen_notebook import object_at
from stepwatch.app import Camera, Station, load_json
from stepwatch.outputs import CsvLog
from stepwatch.hand_tracker import HAND_CONNECTIONS, HandIdAssigner, MediaPipeHands, one_hand, tracking_point
from stepwatch.pick_detector import PickDetector
from stepwatch.presence import PresenceChecker
from stepwatch.zones import Zone, ZoneSet

WIN = "StepWatch - live labels"
PANEL_W = 400
BAR_H = 96
TAB_H = 60
SCREENS = ("label", "order", "check")
TAB_TEXT = {"label": "1   LABEL BINS", "order": "2   SET ORDER", "check": "3   START CHECK"}
HANDS_W = 260                          # the HANDS button right of the three screen buttons
DRAG_PX = 10          # a mouse move shorter than this is a click
CORNER_PX = 16        # a corner of the selected bin can be grabbed this close
ITEM_MARGIN_PX = 40   # a box found from a click on parts: this much room around the pile for the hand
DEFAULT_BOX = 160     # a click where no pile is found: a box this big around the click
FLASH_MS = 700        # a bin or object lights up this long after its event
NAME_OK = re.compile(r"[A-Za-z0-9 _-]{1,30}")
DELETE_KEYS = (3014656, 65535)      # the Delete key (Windows, Linux)

DEFAULTS = {
    "camera_index": 0, "width": 1280, "height": 720, "use_directshow": True, "camera_mjpg": True,
    "hand_model_path": "models/hand_landmarker.task", "max_hands": 2, "one_hand": False, "min_detection": 0.5, "min_tracking": 0.5,
    "track_point": "palm", "min_dwell_ms": 200, "exit_frames": 4, "zone_padding_px": 10,
    "pick_hold_ms": 1000,      # a hand that stays this long in a bin = picked
    "presence_stable_frames": 6, "presence_stable_ms": 500, "presence_hand_margin_px": 15,
    "log_folder": "logs", "stop_on_error": True,
    "resume_after_error": True,    # after a mistake and SPACE: go on at the same step, not from step 1
    "result_words": {"OK": "ALL CORRECT", "NG": "NOT CORRECT", "NG_FIXED": "CORRECTED"},
}

WHITE, GREY, YELLOW = (235, 235, 235), (150, 150, 150), (0, 215, 255)
GREEN, RED, ORANGE, BLUE = (80, 200, 80), (60, 60, 230), (0, 140, 255), (230, 160, 40)


def _put(img, s, org, scale=0.6, col=WHITE, thick=1):
    # the dark edge is the same text moved a little in each direction: thicker text would be wider and look doubled
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)):
        cv2.putText(img, s, (org[0] + dx, org[1] + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def _area(poly):
    return abs(cv2.contourArea(np.array(poly, np.float32)))


def is_object(z: Zone) -> bool:
    return z.presence is not None


class EventLog:
    """logs/live_<date>.csv: one line per pick, taken, put back and new label."""

    def __init__(self, folder: str):
        self.folder, self.warned = folder, False

    def write(self, t_s: float, kind: str, label: str, hand: str = ""):
        path = os.path.join(self.folder, f"live_{datetime.now():%Y%m%d}.csv")
        try:
            os.makedirs(self.folder, exist_ok=True)
            new = not os.path.exists(path)
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["time", "video_seconds", "event", "label", "hand"])
                w.writerow([datetime.now().isoformat(timespec="seconds"), f"{t_s:.2f}", kind, label, hand])
        except OSError:
            if not self.warned:
                print(f"Could not write {path} (is it open in Excel?). The terminal still shows everything.")
                self.warned = True


class LiveLabeler:
    """All of the labelling and counting, without a window: the main loop and the tests drive it."""

    def __init__(self, config: str, settings: dict, log: EventLog = None, say=print, check_log=None):
        self.config, self.s, self.log, self.say, self.check_log = config, settings, log, say, check_log
        self.path = os.path.join(config, "zones.json")
        self.order_path = os.path.join(config, "pick_lists.json")
        self.labels = ZoneSet.load(self.path).zones if os.path.exists(self.path) else []
        self.screen = "label"
        self.station = None                  # the check, while the check screen is on
        self.model_name, self.order = self._load_order()
        self.fps, self._wall = 0.0, None
        self.tab_top, self.tab_w = None, None
        self.picker = PickDetector(settings["min_dwell_ms"], settings["exit_frames"], settings["zone_padding_px"],
                                   settings.get("pick_hold_ms"))
        self.ids = HandIdAssigner()
        self._one_last = None
        self.picks, self.taken, self.put, self.flash = {}, {}, {}, {}
        self.obj_state = {}
        self.events = []                     # last events, for the side panel
        self.frame, self.t_ms = None, 0.0
        self.hands, self.points = [], {}
        self.selected = None                 # id of the selected label
        self.mode = None                     # None, press, drag, grab, move, corner, name
        self.press = self.drag_to = None
        self.corner = None
        self.changed = False
        self.pending = None                  # the label waiting for its name
        self.renaming = None                 # id of the label being renamed
        self.text, self.fresh = "", True
        self.note = "Click on the parts in each bin." if not self.labels else ""
        self.paused = False
        self._rebuild()

    # ------------------------------------------------------------ labels
    def _rebuild(self):
        """Fresh zone sets after a change. Objects start a new reading (no event for the first one)."""
        self.bins = ZoneSet([z for z in self.labels if not is_object(z)])
        self.objects = ZoneSet([z for z in self.labels if is_object(z)])
        self.presence = PresenceChecker(os.path.join(self.config, "empty_pictures"),
                                        self.s["presence_stable_frames"], self.s["presence_hand_margin_px"],
                                        stable_ms=self.s["presence_stable_ms"])
        self.presence.load(self.objects)
        self.obj_state = {z.id: None for z in self.objects.zones}

    def _save(self):
        os.makedirs(self.config, exist_ok=True)
        size = (self.frame.shape[1], self.frame.shape[0]) if self.frame is not None else None
        ZoneSet(self.labels, size).save(self.path)

    # ------------------------------------------------------------ order
    def _load_order(self):
        """[[bin, count], ...] from pick_lists.json (first task). Steps for bins that are gone are left out."""
        if not os.path.exists(self.order_path):
            return "Task 1", []
        m = load_json(self.order_path)["models"][0]
        known = {z.id for z in self.labels if not is_object(z)}
        return m.get("model", "Task 1"), [[s["zone"], int(s.get("count", 1))] for s in m["steps"]
                                          if s.get("type", "pick") == "pick" and s["zone"] in known]

    def _save_order(self):
        os.makedirs(self.config, exist_ok=True)
        steps = [{"type": "pick", "zone": b, "count": n} for b, n in self.order]
        with open(self.order_path, "w", encoding="utf-8") as f:
            json.dump({"models": [{"model": self.model_name, "steps": steps}]}, f, indent=2)

    def add_step(self, zid):
        if self.order and self.order[-1][0] == zid:
            self.order[-1][1] += 1
        else:
            self.order.append([zid, 1])
        self._save_order()
        self.note = f"Step {len(self.order)}: {zid} x{self.order[-1][1]}"

    def remove_step(self):
        if not self.order:
            self.note = "The order is empty."
            return
        self.order[-1][1] -= 1
        if self.order[-1][1] == 0:
            self.order.pop()
        self._save_order()
        self.note = "Removed the last one."

    def _order_changed_bin(self, old, new=None):
        """A bin was renamed (new) or deleted (None): keep the order right."""
        kept = []
        for b, n in self.order:
            if b == old and new is None:
                continue
            b = new if b == old else b
            if kept and kept[-1][0] == b:
                kept[-1][1] += n
            else:
                kept.append([b, n])
        if kept != self.order or new is not None:
            self.order = kept
            if os.path.exists(self.order_path) or kept:
                self._save_order()

    # ------------------------------------------------------------ screens
    def go(self, screen):
        if screen == self.screen or self.mode == "name":
            return
        if screen == "check":
            if not self.order:
                self.note = "First set the order: press 2 and click the bins."
                return
            bins = [z for z in self.labels if not is_object(z)]
            steps = [{"type": "pick", "zone": b, "count": n} for b, n in self.order]
            settings = {**self.s, "print_coordinates": False}
            self.station = Station(settings, ZoneSet(bins), {"models": [{"model": self.model_name, "steps": steps}]},
                                   self.check_log, load_empty_pictures=False)
            self.paused = False
        elif self.station is not None:
            if self.station.verifier.active:
                self.station.end_cycle(self.t_ms)
            self.station = None
        self.screen, self.selected, self.mode = screen, None, None
        self.note = {"label": "", "order": "Click the bins in the order the worker must pick.",
                     "check": ""}[screen]

    def step(self, frame, t_ms: float, tracker):
        """One picture: counted on the label and order screen, checked on the check screen."""
        now = time.monotonic()
        if self._wall is not None:
            self.fps = 0.9 * self.fps + 0.1 / max(now - self._wall, 1e-6)
        self._wall = now
        if self.station is not None:
            self.frame, self.t_ms = frame, t_ms
            self.station.process(frame, tracker, t_ms)
        else:
            self.process(frame, t_ms, tracker)

    def by_id(self, zid):
        return next((z for z in self.labels if z.id == zid), None)

    def _label_at(self, p):
        """The label under the mouse; the smallest wins, so an object in a bin can be picked."""
        hits = [z for z in self.labels if z.contains(p)]
        return min(hits, key=lambda z: _area(z.polygon)) if hits else None

    def _corner_at(self, p):
        z = self.by_id(self.selected)
        if z is None or is_object(z):
            return None
        for i, c in enumerate(z.polygon):
            if math.dist(c, p) <= CORNER_PX:
                return i
        return None

    def _free_name(self, prefix):
        used = {z.id.lower() for z in self.labels}
        k = 1
        while f"{prefix} {k}".lower() in used:
            k += 1
        return f"{prefix} {k}"

    def _ask_name(self, zone, default, renaming=None):
        self.pending, self.renaming = zone, renaming
        self.text, self.fresh, self.mode = default, True, "name"
        self.note = ""

    def _finish_name(self):
        name = self.text.strip()
        if not name:
            self.note = "Type a name first."
            return
        if any(z.id.lower() == name.lower() and z.id != self.renaming for z in self.labels):
            self.note = f"There is already a label called {name}. Use another name."
            return
        z = self.pending
        if self.renaming:
            old = self.renaming
            for d in (self.picks, self.taken, self.put, self.flash):
                if old in d:
                    d[name] = d.pop(old)
            z.id = z.label = name
            if not is_object(z):
                self._order_changed_bin(old, name)
            self._event("RENAMED", f"{old} -> {name}")
        else:
            z.id = z.label = name
            self.labels.append(z)
            self._event("NEW BIN" if not is_object(z) else "NEW OBJECT", name)
        # nothing stays selected: the next box may start right at this bin's corner without grabbing it
        self.selected, self.pending, self.renaming, self.mode = None, None, None, None
        self._save()
        self._rebuild()
        self.note = f"Saved: {name}"

    def delete_selected(self):
        z = self.by_id(self.selected)
        if z is None:
            self.note = "First click on a label to select it."
            return
        self.labels.remove(z)
        for d in (self.picks, self.taken, self.put, self.flash):
            d.pop(z.id, None)
        self.selected = None
        self._save()
        self._rebuild()
        if not is_object(z):
            self._order_changed_bin(z.id)
        self._event("DELETED", z.id)

    def clear_counts(self):
        self.picks, self.taken, self.put, self.flash = {}, {}, {}, {}
        self.events = []
        self.note = "All counts are 0 again."

    # ------------------------------------------------------------ mouse
    def on_mouse(self, event, x, y, flags=0, param=None):
        if self.frame is None or self.mode == "name":
            return
        if event == cv2.EVENT_LBUTTONDOWN and self.tab_top is not None and y >= self.tab_top:
            if x >= 3 * self.tab_w:
                self.toggle_hands()                                  # the HANDS button
            else:
                self.go(SCREENS[min(int(x // self.tab_w), 2)])      # one of the three buttons
            return
        h, w = self.frame.shape[:2]
        p = (float(min(max(x, 0), w - 1)), float(min(max(y, 0), h - 1)))
        if self.screen != "label":
            if self.screen == "order" and event == cv2.EVENT_LBUTTONDOWN and x < w and y < h:
                z = min([z for z in self.labels if not is_object(z) and z.contains(p)],
                        key=lambda z: _area(z.polygon), default=None)
                if z is None:
                    self.note = "Click inside a bin. New bins: press 1."
                else:
                    self.add_step(z.id)
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            if x >= w or y >= h:
                return
            self.press, self.changed = p, False
            self.corner = self._corner_at(p)
            if self.corner is not None:
                self.mode = "corner"
                return
            z = None if flags & cv2.EVENT_FLAG_SHIFTKEY else self._label_at(p)
            if z is not None:
                self.selected, self.mode = z.id, "grab"
                self.note = f"{z.id} selected.   Drag to move it   N rename   D delete"
                return
            self.selected, self.mode, self.drag_to = None, "press", p
        elif event == cv2.EVENT_MOUSEMOVE and self.mode:
            if self.mode in ("press", "grab") and math.dist(p, self.press) > DRAG_PX:
                self.mode = "drag" if self.mode == "press" else "move"
            if self.mode == "drag":
                self.drag_to = p
            elif self.mode == "move":
                self._shift(self.by_id(self.selected), p[0] - self.press[0], p[1] - self.press[1])
                self.press, self.changed = p, True
            elif self.mode == "corner":
                self.by_id(self.selected).polygon[self.corner] = p
                self.changed = True
        elif event == cv2.EVENT_LBUTTONUP and self.mode:
            mode, self.mode = self.mode, None
            if mode == "drag":
                self._new_bin(self.press, p)
            elif mode == "press" and flags & cv2.EVENT_FLAG_SHIFTKEY:
                self._new_object(p)
            elif mode == "press":
                self._new_items(p)
            elif mode in ("move", "corner") and self.changed:
                self._save()
                self.note = f"Saved: {self.selected}"

    @staticmethod
    def _shift(z, dx, dy):
        z.polygon = [(px + dx, py + dy) for px, py in z.polygon]
        if is_object(z):
            z.presence["outline"] = [[int(round(px + dx)), int(round(py + dy))] for px, py in z.presence["outline"]]

    def _new_bin(self, a, b):
        x0, x1 = sorted((a[0], b[0]))
        y0, y1 = sorted((a[1], b[1]))
        if x1 - x0 < 20 or y1 - y0 < 20:
            self.note = "That box is too small. Drag a bigger box around the bin."
            return
        self._ask_name(Zone("", "", "box", [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]), self._free_name("BIN"))

    def _new_items(self, p):
        """A click on the parts in a bin: a box around the pile of parts, with room for the hand."""
        box = items_at(self.frame, (int(p[0]), int(p[1])))
        if box is not None and self._overlap(box) > 0.3:
            box = None                         # it ran into a bin that is already labelled
        found = box is not None
        if box is None:
            x, y, r, (h, w) = p[0], p[1], DEFAULT_BOX // 2, self.frame.shape[:2]
            x0, y0, x1, y1 = max(x - r, 0), max(y - r, 0), min(x + r, w - 1), min(y + r, h - 1)
            box = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        self._ask_name(Zone("", "", "box", box), self._free_name("BIN"))
        if not found:
            self.note = "Parts not found exactly: box placed at the click. After saving, drag its corners to fit."

    def _overlap(self, box):
        """Share of the box that already belongs to a labelled bin."""
        h, w = self.frame.shape[:2]
        new = np.zeros((h // 4, w // 4), np.uint8)
        cv2.fillPoly(new, [(np.array(box, np.float32) / 4).astype(np.int32)], 1)
        old = np.zeros_like(new)
        for z in self.labels:
            if not is_object(z):
                cv2.fillPoly(old, [(np.array(z.polygon, np.float32) / 4).astype(np.int32)], 1)
        return float((new & old).sum()) / max(int(new.sum()), 1)

    def _new_object(self, p):
        for z in self.labels:
            if is_object(z) and cv2.pointPolygonTest(np.array(z.presence["outline"], np.float32), p, False) >= 0:
                self.note = f"This is already labelled: {z.id}."
                return
        self.note = "Looking for the object..."
        found = object_at(self.frame, (int(p[0]), int(p[1])))
        if found is None:
            self.note = "No object found here. Click in the middle of it, or drag a box to mark a bin."
            return
        back, keep = (0.5, 0.3) if found["small"] else (0.7, 0.6)
        self._ask_name(Zone("", "", "box", [tuple(q) for q in found["place"]], presence={
            "min_changed": back, "min_keep": keep, "outline": found["outline"],
            "object_colors": found["colors"], "object_pixels": found["pixels"]}), self._free_name("OBJ"))

    # ------------------------------------------------------------ keys
    def on_key(self, key: int) -> bool:
        """Returns True when the user wants to quit."""
        if key is None or key < 0:
            return False
        if self.mode == "name":
            self._name_key(key)
            return False
        if self.screen == "order" and (key == 8 or key in DELETE_KEYS):
            self.remove_step()
            return False
        if key in DELETE_KEYS:
            if self.screen == "label":
                self.delete_selected()
            return False
        if key > 255:
            return False
        c = chr(key).lower()
        if c == "q":
            if self.station is not None and self.station.verifier.active:
                self.station.end_cycle(self.t_ms)
            return True
        if c in "123":
            self.go(SCREENS[int(c) - 1])
            return False
        if c == "h":
            self.toggle_hands()
            return False
        if self.screen == "check":
            if c == " ":
                st = self.station
                if st.locked:
                    st.unlock(self.t_ms)
                elif st.verifier.active:
                    st.end_cycle(self.t_ms)
                else:
                    st.start_cycle(self.t_ms)
            return False
        if c == " ":
            self.paused = not self.paused
        elif self.screen != "label":
            return False
        elif c == "n":
            z = self.by_id(self.selected)
            if z is None:
                self.note = "First click on a label to select it."
            else:
                self._ask_name(z, z.id, renaming=z.id)
        elif c == "d":
            self.delete_selected()
        elif c == "c":
            self.clear_counts()
        return False

    def _name_key(self, key):
        if key == 27:
            self.pending = self.renaming = self.mode = None
            self.note = "Not saved."
        elif key in (13, 10):
            self._finish_name()
        elif key == 8:
            self.text = "" if self.fresh else self.text[:-1]
            self.fresh = False
        elif 32 <= key < 127:
            if self.fresh:
                self.text, self.fresh = "", False
            if NAME_OK.fullmatch(self.text + chr(key)):
                self.text += chr(key)

    # ------------------------------------------------------------ frames
    def process(self, frame, t_ms: float, tracker):
        self.frame, self.t_ms = frame, t_ms
        self.hands = tracker.detect(frame, t_ms)
        pts = [tracking_point(h, self.s["track_point"]) for h in self.hands]
        if self.s.get("one_hand") and len(pts) > 1:
            i = one_hand(self.hands, pts, self._one_last)
            self.hands, pts = [self.hands[i]], [pts[i]]
        self._one_last = pts[0] if pts else self._one_last
        self.points = self.ids.assign(pts)
        for ev in self.picker.update(self.points, self.bins, t_ms):
            self.picks[ev.zone] = self.picks.get(ev.zone, 0) + 1
            self.flash[ev.zone] = t_ms
            self._event("PICK", ev.zone, ev.hand)
        if not self.objects.zones:
            return
        self.presence.update(frame, self.objects, self.points, t_ms, self.hands)
        for z in self.objects.zones:
            r = self.presence.readings.get(z.id)
            if r is None or r.present is None:
                continue
            old, self.obj_state[z.id] = self.obj_state.get(z.id), r.present
            if old is None or old == r.present:
                continue
            counts = self.put if r.present else self.taken
            counts[z.id] = counts.get(z.id, 0) + 1
            self.flash[z.id] = t_ms
            self._event("PUT BACK" if r.present else "TAKEN", z.id)

    def _event(self, kind, label, hand=""):
        line = f"{kind} {label}" + (f"  (hand {hand})" if hand else "")
        self.say(f"{self.t_ms / 1000:8.2f}s  {line}")
        self.events = (self.events + [f"{self.t_ms / 1000:7.1f}s  {line}"])[-10:]
        if self.log:
            self.log.write(self.t_ms / 1000, kind, label, hand)

    # ------------------------------------------------------------ screen
    def draw(self):
        if self.station is not None:
            img = self.station.draw(self.frame, self.t_ms, True, self.fps)
            self._hold_rings(img, self.station.detector, self.station.last_points)
            fh, fw = self.frame.shape[:2]
            if img.shape[1] > fw:              # the keys at the bottom of the side panel: only the ones that work here
                img[fh - 52:fh, fw:] = img[fh - 60, fw + 4]
                _put(img, f"{self.fps:.1f} fps   SPACE start again   Q quit", (fw + 16, fh - 20), 0.5, GREY)
            return self._with_tabs(img)
        view = self.frame.copy()
        h, w = view.shape[:2]
        in_bin = {}
        for zone, ok in self.picker.hand_zones().values():
            if zone:
                in_bin[zone] = in_bin.get(zone, False) or ok
        lit = {zid for zid, t in self.flash.items() if self.t_ms - t < FLASH_MS}
        for z in sorted(self.labels, key=is_object):
            sel = z.id == self.selected and self.pending is not z
            if is_object(z):
                state = self.obj_state.get(z.id)
                col = GREEN if state else RED if state is False else GREY
                pts = np.array(z.presence["outline"], np.int32)
                word = "there" if state else "TAKEN" if state is False else "..."
                tag = f"{z.label}  {word}"
            else:
                col = GREEN if z.id in lit else ORANGE if z.id in in_bin else WHITE
                pts = np.array(z.polygon, np.int32)
                tag = f"{z.label}  {self.picks.get(z.id, 0)} picks"
                if self.screen == "order":
                    nums = [str(i + 1) for i, (b, _) in enumerate(self.order) if b == z.id]
                    tag = f"{z.label}   step {', '.join(nums)}" if nums else z.label
                    col = GREEN if nums else WHITE
            if z.id in lit:
                over = view.copy()
                cv2.fillPoly(over, [pts], col)
                view = cv2.addWeighted(over, 0.35, view, 0.65, 0)
            cv2.polylines(view, [pts], True, YELLOW if sel else col, 4 if sel else 2, cv2.LINE_AA)
            if sel and not is_object(z):
                for c in pts:
                    cv2.circle(view, tuple(int(v) for v in c), 7, YELLOW, -1, cv2.LINE_AA)
            x0, y0 = int(pts[:, 0].min()), int(pts[:, 1].min())
            _put(view, tag, (max(x0, 4), max(y0 - 8, 20)), 0.65, YELLOW if sel else col, 2)
        if self.pending is not None and self.renaming is None:
            pts = np.array(self.pending.presence["outline"] if is_object(self.pending) else self.pending.polygon, np.int32)
            cv2.polylines(view, [pts], True, YELLOW, 3, cv2.LINE_AA)
        if self.mode == "drag":
            cv2.rectangle(view, tuple(int(v) for v in self.press), tuple(int(v) for v in self.drag_to), YELLOW, 2)
        for hand in self.hands:
            for a, b in HAND_CONNECTIONS:
                cv2.line(view, tuple(int(v) for v in hand[a]), tuple(int(v) for v in hand[b]), BLUE, 1, cv2.LINE_AA)
        for hid, p in self.points.items():
            cv2.circle(view, (int(p[0]), int(p[1])), 10, ORANGE, -1, cv2.LINE_AA)
            cv2.circle(view, (int(p[0]), int(p[1])), 10, WHITE, 2, cv2.LINE_AA)
            _put(view, hid, (int(p[0]) + 14, int(p[1]) + 6), 0.55)
        self._hold_rings(view, self.picker, self.points)
        if self.paused:
            _put(view, "PAUSED  (SPACE = play)", (w // 2 - 150, 40), 0.9, YELLOW, 2)
        panel = self._order_panel(h) if self.screen == "order" else self._panel(h)
        return self._with_tabs(np.vstack([np.hstack([view, panel]), self._bar(w + PANEL_W)]))

    def _hold_rings(self, img, detector, points):
        """Around a hand in a bin: a ring that fills up during the hold time; full and green = picked."""
        hold = detector.hold_ms
        if not hold:
            return
        for hid, p in points.items():
            st = detector.hands.get(hid)
            if st is None or st.zone is None or st.outside:
                continue
            c = (int(p[0]), int(p[1]))
            if st.picked:
                cv2.circle(img, c, 26, GREEN, 5, cv2.LINE_AA)
            else:
                cv2.ellipse(img, c, (26, 26), -90, 0, 360 * min(1.0, (self.t_ms - st.enter_ms) / hold), YELLOW, 5,
                            cv2.LINE_AA)

    def _with_tabs(self, img):
        """The three buttons under the picture. The mouse knows where they are from tab_top and tab_w."""
        width = img.shape[1]
        tabs = np.full((TAB_H, width, 3), 25, np.uint8)
        self.tab_top, self.tab_w = img.shape[0], (width - HANDS_W) / 3
        for i, s in enumerate(SCREENS):
            x0, x1 = int(i * self.tab_w) + 6, int((i + 1) * self.tab_w) - 6
            on = s == self.screen
            cv2.rectangle(tabs, (x0, 6), (x1, TAB_H - 6), (60, 140, 60) if on else (70, 70, 70), -1)
            if on:
                cv2.rectangle(tabs, (x0, 6), (x1, TAB_H - 6), WHITE, 2)
            size = cv2.getTextSize(TAB_TEXT[s], cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]
            _put(tabs, TAB_TEXT[s], ((x0 + x1 - size) // 2, TAB_H // 2 + 10), 0.8, WHITE, 2)
        one = self.s.get("one_hand")
        x0, x1 = int(3 * self.tab_w) + 6, width - 6
        cv2.rectangle(tabs, (x0, 6), (x1, TAB_H - 6), (40, 110, 170) if one else (70, 70, 70), -1)
        _put(tabs, f"H   HANDS: {1 if one else 2}", (x0 + 22, TAB_H // 2 + 10), 0.8, WHITE, 2)
        return np.vstack([img, tabs])

    def toggle_hands(self):
        """HANDS: 2 = both hands are followed.  HANDS: 1 = only the worker's hand (the biggest, nearest
        to the camera); another hand in the picture is not counted. Saved in settings.json."""
        one = not self.s.get("one_hand")
        self.s["one_hand"] = one
        if self.station is not None:
            self.station.s["one_hand"] = one
        path = os.path.join(self.config, "settings.json")
        saved = load_json(path) if os.path.exists(path) else {}
        saved["one_hand"] = one
        os.makedirs(self.config, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(saved, f, indent=2)
        self.note = ("HANDS: 1   Only one hand is followed. Other hands do not count." if one else
                     "HANDS: 2   Both hands are followed.")

    def _order_panel(self, h):
        p = np.full((h, PANEL_W, 3), 32, np.uint8)
        _put(p, "ORDER", (16, 34), 0.75, WHITE, 2)
        if not self.order:
            _put(p, "Click the first bin.", (24, 70), 0.6, GREY)
        y = 34
        for i, (b, n) in enumerate(self.order, 1):
            y += 30
            if y > h - 10:
                _put(p, "...", (24, y), 0.6, GREY)
                break
            _put(p, f"{i}.  {b[:20]}", (24, y), 0.65, WHITE)
            _put(p, f"x {n}", (PANEL_W - 70, y), 0.65, GREEN)
        return p

    def _panel(self, h):
        p = np.full((h, PANEL_W, 3), 32, np.uint8)
        y = 34
        _put(p, "BINS", (16, y), 0.7, WHITE, 2)
        _put(p, "picks", (PANEL_W - 90, y), 0.55, GREY)
        for z in [z for z in self.labels if not is_object(z)]:
            y += 28
            col = YELLOW if z.id == self.selected else WHITE
            _put(p, z.label[:22], (24, y), 0.6, col)
            _put(p, str(self.picks.get(z.id, 0)), (PANEL_W - 70, y), 0.6, col)
        y += 44
        _put(p, "OBJECTS", (16, y), 0.7, WHITE, 2)
        _put(p, "now   taken  back", (PANEL_W - 205, y), 0.5, GREY)
        for z in [z for z in self.labels if is_object(z)]:
            y += 28
            state = self.obj_state.get(z.id)
            col = YELLOW if z.id == self.selected else WHITE
            _put(p, z.label[:13], (24, y), 0.6, col)
            _put(p, "there" if state else "TAKEN" if state is False else "...", (PANEL_W - 205, y), 0.55,
                 GREEN if state else RED if state is False else GREY)
            _put(p, str(self.taken.get(z.id, 0)), (PANEL_W - 120, y), 0.6, col)
            _put(p, str(self.put.get(z.id, 0)), (PANEL_W - 55, y), 0.6, col)
        y += 44
        _put(p, "LAST EVENTS", (16, y), 0.7, WHITE, 2)
        for line in reversed(self.events):
            y += 24
            if y > h - 10:
                break
            _put(p, line[:38], (16, y), 0.48, GREY)
        return p

    def _bar(self, width):
        bar = np.full((BAR_H, width, 3), 45, np.uint8)
        if self.mode == "name":
            what = "New name" if self.renaming else ("Name of the new object" if is_object(self.pending)
                                                    else "Name of the new bin")
            _put(bar, f"{what}:  {self.text}_", (16, 40), 0.95, YELLOW, 2)
            _put(bar, self.note or "Type the name, then ENTER.   ESC = cancel", (16, 80), 0.6,
                 ORANGE if self.note else WHITE)
            return bar
        if self.screen == "order":
            _put(bar, self.note or "Click the bins in the order the worker must pick.", (16, 36), 0.65, YELLOW)
            _put(bar, "Same bin again = one more    BACKSPACE = remove the last    then press 3 START CHECK",
                 (16, 76), 0.55, GREY)
            return bar
        _put(bar, self.note or "Click on the parts in a bin = new bin    Drag = your own box    Click a box = select it",
             (16, 36), 0.65, YELLOW if self.note else WHITE)
        _put(bar, "Drag a label to move it    N rename    D delete    C counts to 0    then press 2 SET ORDER",
             (16, 76), 0.55, GREY)
        return bar


# ---------------------------------------------------------------- picture sources
class CameraSource:
    """A camera on this computer (0 = laptop camera, 1 = USB camera)."""
    is_file = False

    def __init__(self, settings, index):
        self.cam = Camera({**settings, "camera_index": index})
        self.t0 = time.monotonic()

    def read(self):
        return self.cam.read()

    def time_ms(self):
        return (time.monotonic() - self.t0) * 1000

    def release(self):
        self.cam.release()


class StreamSource:
    """An IP camera (rtsp://, http://). A helper thread keeps reading, so the picture is always the newest one
    even when the computer is slower than the camera. If the stream drops, it connects again."""
    is_file = False

    def __init__(self, url, give_up_s=60):
        self.url, self.give_up_s = url, give_up_s
        self.t0 = time.monotonic()
        self._frame, self._seq, self._read_seq = None, 0, 0
        self._lock, self._stop = threading.Lock(), False
        self._last_ok = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _open(self):
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap if cap.isOpened() else None

    def _run(self):
        cap = None
        while not self._stop:
            if cap is None:
                cap = self._open()
                if cap is None:
                    time.sleep(2)
                    continue
            ok, frame = cap.read()
            if not ok:
                cap.release()
                cap = None
                continue
            with self._lock:
                self._frame, self._seq, self._last_ok = frame, self._seq + 1, time.monotonic()
        if cap is not None:
            cap.release()

    def read(self):
        """Like Camera.read: (True, picture), (True, None) while the stream is lost, (False, None) after giving up."""
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            with self._lock:
                if self._seq != self._read_seq:
                    self._read_seq = self._seq
                    return True, self._frame
            time.sleep(0.005)
        if time.monotonic() - self._last_ok > self.give_up_s:
            return False, None
        return True, None

    def time_ms(self):
        return (time.monotonic() - self.t0) * 1000

    def release(self):
        self._stop = True


class FileSource:
    """A recorded video, played at its real speed (slower if the computer can not keep up: no picture is skipped)."""
    is_file = True

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open the video {path}")
        self.base = self.last = 0.0
        self.ended = False
        self._ref = None
        self._wall = 0.0

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            self.ended = True
            return False, None
        pos = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        self.last = self.base + pos
        now = time.monotonic()
        if self._ref is None or now - self._wall > 0.5:      # first picture, or after a pause
            self._ref = (now, pos)
        self._wall = now
        ahead = (pos - self._ref[1]) / 1000 - (now - self._ref[0])
        if ahead > 0:
            time.sleep(min(ahead, 0.2))
        return True, frame

    def time_ms(self):
        return self.last

    def restart(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.base, self.ended, self._ref = self.last + 1000, False, None   # time goes on, never back

    def release(self):
        self.cap.release()


def open_source(source, settings):
    if source is None:
        return CameraSource(settings, settings.get("camera_index", 0))
    if source.isdigit():
        return CameraSource(settings, int(source))
    if "://" in source:
        return StreamSource(source)
    if not os.path.exists(source):
        raise SystemExit(f"Video not found: {source}")
    return FileSource(source)


def shown(source):
    """The source for the screen, without a password in the link."""
    return re.sub(r"//[^@/]+@", "//***@", source) if source else "camera 0"


def items_at(frame, click, margin=None):
    """The pile of parts at a click inside a coloured bin: everything inside the bin that does not have the bin's
    colour, near the click. Returns a box (4 corners) around it with room for the hand, or None.
    Parts in the same colour as the bin, a see-through bag or a very thin layer are not found: then None."""
    margin = ITEM_MARGIN_PX if margin is None else margin
    h, w = frame.shape[:2]
    x, y = click
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    win = hsv[max(y - 100, 0):y + 100, max(x - 100, 0):x + 100].reshape(-1, 3)
    strong = win[(win[:, 1] > 80) & (win[:, 2] > 50)]
    if len(strong) < 500:
        return None                                       # no coloured bin around the click
    hist = np.convolve(np.bincount(strong[:, 0], minlength=180), np.ones(7), "same")
    hue = int(np.argmax(hist))                            # the colour of the bin
    dh = np.abs(hsv[:, :, 0].astype(int) - hue)
    dh = np.minimum(dh, 180 - dh)
    bin_px = ((dh <= 12) & (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 40)).astype(np.uint8) * 255
    inside = 255 - cv2.morphologyEx(bin_px, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cv2.floodFill(inside, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 0)   # what is left: holes in the bins
    pile = cv2.morphologyEx(inside, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(pile)
    for r in (2, 15, 30, 50):
        y0, x0 = max(y - r, 0), max(x - r, 0)
        sub = lab[y0:y + r + 1, x0:x + r + 1]
        ys, xs = np.ogrid[y0:y0 + sub.shape[0], x0:x0 + sub.shape[1]]
        ids, cnt = np.unique(sub[((xs - x) ** 2 + (ys - y) ** 2 <= r * r) & (sub > 0)], return_counts=True)
        if len(ids):
            best = ids[np.argmax(cnt)]
            break
    else:
        return None
    if not 0.002 * h * w <= stats[best, cv2.CC_STAT_AREA] <= 0.15 * h * w:
        return None                                       # a speck, or far too much
    bx, by, bw, bh = stats[best, :4]
    x0, y0 = max(bx - margin, 0), max(by - margin, 0)
    x1, y1 = min(bx + bw + margin, w - 1), min(by + bh + margin, h - 1)
    return [(float(x0), float(y0)), (float(x1), float(y0)), (float(x1), float(y1)), (float(x0), float(y1))]


def load_settings(config):
    """A new folder gets the full settings of the bin station (config/settings.json), so the main app
    (python run.py --config <folder>) can use the same folder later."""
    path = os.path.join(config, "settings.json")
    if os.path.exists(path):
        return {**DEFAULTS, **load_json(path)}
    base = load_json(os.path.join("config", "settings.json")) if os.path.exists(os.path.join("config", "settings.json")) else {}
    settings = {**DEFAULTS, **base, "device_id": os.path.basename(os.path.normpath(config)).upper()}
    os.makedirs(config, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    return settings


def main(argv=None):
    ap = argparse.ArgumentParser(description="Mark bins and objects on the live picture and count picks")
    ap.add_argument("--source", help="0 or 1 = camera, rtsp://... = IP camera, or a video file")
    ap.add_argument("--config", default="config_live", help="folder for settings.json and zones.json")
    args = ap.parse_args(argv)
    here = os.path.dirname(os.path.abspath(__file__))
    source = args.source
    if source and not source.isdigit() and "://" not in source:
        source = os.path.abspath(source)
    config = os.path.abspath(args.config)
    os.chdir(here)

    settings = load_settings(config)
    log_folder = settings.get("log_folder", "logs")
    labeler = LiveLabeler(config, settings, EventLog(log_folder), check_log=CsvLog(log_folder))
    tracker = MediaPipeHands(settings["hand_model_path"], settings["max_hands"],
                             settings["min_detection"], settings["min_tracking"])
    src = open_source(source, settings)
    print(f"Live labels: {shown(args.source)}   labels in {os.path.join(config, 'zones.json')}")
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WIN, 1500, int(1500 * (720 + BAR_H + TAB_H) / (1280 + PANEL_W)))
    cv2.setMouseCallback(WIN, labeler.on_mouse)
    try:
        while True:
            if not labeler.paused:
                if src.is_file and src.ended:
                    src.restart()
                    labeler.clear_counts()
                ok, frame = src.read()
                if not ok:
                    if not src.is_file:
                        raise SystemExit("The camera did not come back. Check the cable or the link, then start again.")
                    labeler.paused = True
                    labeler.note = "End of the video.   SPACE = play it again from the start (counts go to 0)"
                elif frame is None:
                    labeler.note = "Camera lost - trying again..."
                else:
                    if labeler.note.startswith("Camera lost"):
                        labeler.note = ""
                    labeler.step(frame, src.time_ms(), tracker)
            if labeler.frame is None:
                if cv2.waitKey(50) & 0xFF in (ord("q"), ord("Q")):
                    break
                continue
            cv2.imshow(WIN, labeler.draw())
            if labeler.on_key(cv2.waitKeyEx(1)):
                break
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        src.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
