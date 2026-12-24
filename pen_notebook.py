"""Follow a task with objects on the camera, for example: pick pen, pick notebook, write, put notebook back, put pen back.

    python pen_notebook.py

Put all objects in their places, click on each one, press SPACE.
The objects are set in ITEMS below (2, 3 or more). The steps are in config_pen_notebook/pick_lists.json.

Keys:  SPACE start   R click again   Q quit
"""
if __name__ == "__main__":       # started with another Python: use the project's own (.venv)
    import use_venv
    use_venv.ensure(__file__)
import os

import cv2
import numpy as np

from stepwatch.app import CAMERA_LOST, Camera, load_json, main as run_app
from stepwatch.presence import color_bins, new_colors
from stepwatch.zones import Zone, ZoneSet

CONFIG = "config_pen_notebook"
WIN = "StepWatch - setup"
WRITE_MS = 5000          # the write step is done this long after the step before it
PLACE_PX = {True: 45, False: 20}     # the place is this much bigger than the object (small object, big object)
# The app finds out itself whether a clicked object is small or big:
# how far a click may be off (px), smallest and largest size (share of the picture), and how full of the object's
# colours its outline must be: a piece of cloth or table that looks like an object is much emptier than a real object
SMALL = (30, 0.00012, 0.03, 0.4)
BIG = (8, 0.01, 0.6, 0.85)
# id (pick_lists.json uses it), NAME SHOWN ON SCREEN. Any object can be first or second.
# More objects: add a line here, for example ("OBJ3", "V3"), and add its steps to pick_lists.json.
ITEMS = [("OBJ1", "V1"),
         ("OBJ2", "V2")]


def click_text(i):
    return f"Click on the {ITEMS[i][1]}"


def check_steps(config: str = CONFIG):
    """Stop with a clear message when pick_lists.json names an object that ITEMS does not have."""
    known = {item[0] for item in ITEMS} | {"WRITE"}
    for m in load_json(os.path.join(config, "pick_lists.json"))["models"]:
        wrong = sorted({s["zone"] for s in m["steps"]} - known)
        if wrong:
            raise SystemExit(f"pick_lists.json uses {', '.join(wrong)}, but ITEMS in pen_notebook.py has "
                             f"{', '.join(item[0] for item in ITEMS)}. Use the same ids in both files.")


def _box(n):
    return np.ones((n, n), np.uint8)


def grow(poly, shape, px):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.array(poly, np.int32)], 255)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1)))
    return _points(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0])


def _points(contour):
    return [[int(p[0][0]), int(p[0][1])] for p in cv2.approxPolyDP(cv2.convexHull(contour), 2, True)]


def object_at(frame, click):
    """The object at (or very near) a click: outline, place around it, the colours that only the object has there,
    and whether it is small. Returns None when there is only cloth, because the colours of cloth are also found next to it."""
    H, W = frame.shape[:2]
    # 1. a small object: only the part of the picture around the click is searched (fast)
    reach, smallest, largest, full = SMALL
    x0, y0 = max(int(click[0]) - 300, 0), max(int(click[1]) - 300, 0)
    x1, y1 = min(int(click[0]) + 300, W), min(int(click[1]) + 300, H)
    found = _search(frame[y0:y1, x0:x1], (click[0] - x0, click[1] - y0), reach, smallest * H * W, largest * H * W, PLACE_PX[True], full)
    if found and any((x <= 1 and x0 > 0) or (y <= 1 and y0 > 0) or (x >= x1 - x0 - 2 and x1 < W) or (y >= y1 - y0 - 2 and y1 < H)
                     for x, y in found["outline"]):
        found = None                       # it goes on outside the searched part: a big (long) object
    if found:
        for k in ("outline", "place"):
            found[k] = [[x + x0, y + y0] for x, y in found[k]]
        return {**found, "small": True}
    # 2. a big object: the whole picture
    reach, smallest, largest, full = BIG
    found = _search(frame, click, reach, smallest * H * W, largest * H * W, PLACE_PX[False], full)
    return {**found, "small": False} if found else None


def _search(frame, click, reach, smallest, largest, place_px, full):
    H, W = frame.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2LAB)
    bins = color_bins(frame)
    tried = np.zeros((H, W), bool)
    best, best_px = None, smallest
    around = sorted(((dx, dy) for dx in range(-reach, reach + 1, 4) for dy in range(-reach, reach + 1, 4)
                     if dx * dx + dy * dy <= reach * reach), key=lambda d: d[0] ** 2 + d[1] ** 2)
    for dx, dy in around:
        x, y = int(click[0] + dx), int(click[1] + dy)
        if not (0 <= x < W and 0 <= y < H) or tried[y, x]:
            continue
        # 1. everything of about the same colour that hangs together with this point
        mask = np.zeros((H + 2, W + 2), np.uint8)
        cv2.floodFill(lab, mask, (x, y), 0, (24, 10, 10), (24, 10, 10), 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (1 << 8))
        part = mask[1:-1, 1:-1]
        tried |= part > 0
        n = int(part.sum())
        if n < 40 or n > largest:
            continue
        # 2. which of these colours are not found right next to it?
        near = cv2.dilate(part, _box(121)) > 0
        beside = near & (cv2.dilate(part, _box(11)) == 0)
        table = new_colors(bins[beside], bins[part > 0])
        if table[bins[part > 0]].mean() < 0.3:
            continue                       # cloth
        # 3. all pixels nearby with those colours: that is the object
        obj = cv2.morphologyEx((table[bins] & near).astype(np.uint8), cv2.MORPH_CLOSE, _box(25))
        _, groups = cv2.connectedComponents(obj)
        ids = groups[(part > 0) & (obj > 0)]
        if not len(ids):
            continue
        obj = (groups == np.bincount(ids).argmax()).astype(np.uint8)
        outline = _points(max(cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea))
        # 4. final colours: none that are also found in a wide strip of cloth around the object
        place = grow(outline, frame.shape, place_px)
        inside, room = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
        cv2.fillPoly(inside, [np.array(outline, np.int32)], 1)
        cv2.fillPoly(room, [np.array(place, np.int32)], 1)
        strip = (cv2.dilate(inside, _box(161)) > 0) & (cv2.dilate(inside, _box(9)) == 0)
        table = new_colors(bins[strip], bins[obj > 0])
        seen = table[bins]
        px = int((seen & (room > 0)).sum())
        # the cloth under the object looks like the strip: too many of "its" pixels there means this is cloth
        if seen[strip].mean() * int(room.sum()) > 0.15 * px or px < full * int(inside.sum()):
            continue
        if px > best_px and inside.sum() <= largest:
            best_px, best = px, {"outline": outline, "place": place, "colors": np.flatnonzero(table).tolist(), "pixels": px}
    return best


class Setup:
    """The setup, without a window (so it can be tested)."""

    def __init__(self, config: str = CONFIG):
        self.config = config
        self.zones_path = os.path.join(config, "zones.json")
        self.frame = None
        self.done = False
        self.restart()

    def restart(self):
        self.zones, self.note = [], ""

    @property
    def ready(self) -> bool:
        return len(self.zones) == len(ITEMS)

    def text(self):
        if self.ready:
            return "Ready!  Press SPACE to start", "Green line around every object? If not, press R and click again"
        return f"{len(self.zones) + 1} of {len(ITEMS)}:  {click_text(len(self.zones))}", \
            "Leave all objects where they are.   R = click again"

    def on_mouse(self, event, x, y, flags=0, param=None):
        if event != cv2.EVENT_LBUTTONDOWN or self.frame is None or self.ready or y >= self.frame.shape[0]:
            return
        zid, label = ITEMS[len(self.zones)]
        found = object_at(self.frame, (x, y))
        same = found and any(cv2.pointPolygonTest(np.array(z.presence["outline"], np.float32), (float(x), float(y)), False) >= 0
                             for z in self.zones)
        if found is None or same:
            self.note = f"That is not the {label}. Click in the middle of it."
            return
        # a large object may be moved only partly aside; a small one is checked less strictly
        back, keep = (0.5, 0.3) if found["small"] else (0.7, 0.6)
        self.zones.append(Zone(zid, label, "box", found["place"], presence={
            "min_changed": back, "min_keep": keep, "outline": found["outline"],
            "object_colors": found["colors"], "object_pixels": found["pixels"]}))
        self.note = ""

    def on_space(self):
        if not self.ready:
            self.note = "First: " + click_text(len(self.zones))
            return
        h, w = self.frame.shape[:2]
        write = Zone("WRITE", "Writing", "area", [(0, 0), (w, 0), (w, h), (0, h)], dwell_ms=WRITE_MS)
        ZoneSet(self.zones + [write], (w, h)).save(self.zones_path)
        cv2.imwrite(os.path.join(self.config, "setup_picture.jpg"), self.frame)      # to look at when something goes wrong
        self.done = True

    def draw(self):
        view = self.frame.copy()
        for z in self.zones:
            pts = np.array(z.presence["outline"], np.int32)
            cv2.polylines(view, [pts], True, (80, 220, 76), 3, cv2.LINE_AA)
            _put(view, z.label, (int(pts[:, 0].min()), max(int(pts[:, 1].min()) - 10, 24)), 0.8)
        title, hint = self.text()
        bar = np.full((110, view.shape[1], 3), 40, np.uint8)
        _put(bar, title, (16, 42), 1.0)
        _put(bar, self.note or hint, (16, 88), 0.75, (80, 170, 255) if self.note else (200, 200, 200))
        return np.vstack([view, bar])      # bar under the picture, so mouse positions stay the same


def _put(img, s, org, scale, col=(255, 255, 255)):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv2.LINE_AA)


def run_setup(camera) -> bool:
    """Returns True when all objects are marked, False when the user quits."""
    setup = Setup(CONFIG)
    try:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WIN, 1100, 713)
        cv2.setMouseCallback(WIN, setup.on_mouse)
        while not setup.done:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("The camera did not come back. Close other programs that use it, then start again.")
            if frame is not None:
                setup.frame = frame
                if setup.note == CAMERA_LOST:
                    setup.note = ""
            elif setup.frame is None:
                cv2.waitKey(100)
                continue
            else:
                setup.note = CAMERA_LOST
            cv2.imshow(WIN, setup.draw())
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                return False
            if key == ord(" "):
                setup.on_space()
            elif key in (ord("r"), ord("R")):
                setup.restart()
        return True
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    check_steps()
    cam = Camera(load_json(os.path.join(CONFIG, "settings.json")))
    try:
        if run_setup(cam):
            run_app(["--config", CONFIG], camera=cam)      # same camera connection, not closed in between
    finally:
        cam.release()
