"""Mark the boxes and the assembly area on a camera picture, and save config/zones.json.

    python zone_tool.py                       live camera (press C to freeze the picture)
    python zone_tool.py --image photo.jpg     use a saved photo
    python zone_tool.py --blank               grey canvas (for trying with --mouse)
    python zone_tool.py --make-markers        print-ready ArUco stickers into markers/

In the window:
    C        freeze / unfreeze the camera picture
    drag     with the left mouse button: draw a rectangle for one zone, then answer in the terminal
    U        undo last zone            S  save            Q  quit (asks to save)
    E        take the EMPTY pictures for the object check (clear those areas first!)
If a printed sticker lies inside a rectangle, the zone is linked to it and will follow the box when it moves.
"""
if __name__ == "__main__":       # started with another Python: use the project's own (.venv)
    import use_venv
    use_venv.ensure(__file__)
import argparse
import json
import os
import sys

import cv2
import numpy as np

from stepwatch.presence import PresenceChecker
from stepwatch.zones import MarkerDetector, Zone, ZoneSet, make_relative, ARUCO_DICT

WIN = "Zone tool"


def make_markers(folder="markers", n=12, px=400):
    os.makedirs(folder, exist_ok=True)
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    for i in range(n):
        if hasattr(cv2.aruco, "generateImageMarker"):
            img = cv2.aruco.generateImageMarker(d, i, px)
        else:
            img = cv2.aruco.drawMarker(d, i, px)
        img = cv2.copyMakeBorder(img, 60, 120, 60, 60, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(img, f"Sticker {i}", (60, img.shape[0] - 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
        cv2.imwrite(os.path.join(folder, f"sticker_{i:02d}.png"), img)
    print(f"Saved {n} stickers in {folder}/. Print them about 4-5 cm wide, white border kept.")


def ask(prompt, default=None):
    v = input(f"{prompt}{f' [{default}]' if default is not None else ''}: ").strip()
    return v or default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config")
    ap.add_argument("--image")
    ap.add_argument("--blank", action="store_true")
    ap.add_argument("--make-markers", action="store_true")
    args = ap.parse_args()

    if args.make_markers:
        make_markers()
        return

    with open(os.path.join(args.config, "settings.json"), encoding="utf-8") as f:
        settings = json.load(f)
    out_path = os.path.join(args.config, "zones.json")

    cap = None
    if args.image:
        frozen = cv2.imread(args.image)
        if frozen is None:
            sys.exit(f"Cannot read {args.image}")
    elif args.blank:
        frozen = np.full((settings.get("height", 720), settings.get("width", 1280), 3), 60, np.uint8)
    else:
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(settings.get("camera_index", 0), backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.get("width", 1280))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.get("height", 720))
        if not cap.isOpened():
            sys.exit("Could not open the camera")
        frozen = None

    zones = []
    if os.path.exists(out_path) and ask("Load existing zones.json? (y/n)", "y").lower().startswith("y"):
        zones = ZoneSet.load(out_path).zones
        print(f"Loaded {len(zones)} zones")

    try:
        markers = MarkerDetector()
    except RuntimeError:
        markers = None

    drag = {"start": None, "end": None, "done": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            drag["start"], drag["end"] = (x, y), (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drag["start"]:
            drag["end"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and drag["start"]:
            drag["done"] = (drag["start"], (x, y))
            drag["start"] = None

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WIN, on_mouse)
    print(__doc__)
    live = frozen is None
    frame = frozen
    while True:
        if live:
            ok, frame = cap.read()
            if not ok:
                sys.exit("Camera stopped")
        view = frame.copy()
        found = markers.detect(frame) if markers else {}
        for mid, c in found.items():
            cv2.polylines(view, [c.reshape(4, 2).astype(np.int32)], True, (255, 0, 255), 2)
            cx, cy = c.reshape(4, 2).mean(axis=0)
            cv2.putText(view, f"#{mid}", (int(cx) - 12, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        for z in zones:
            col = (80, 175, 76) if z.type == "box" else (240, 170, 40)
            pts = np.array(z.polygon, dtype=np.int32)
            cv2.polylines(view, [pts], True, col, 2)
            cv2.putText(view, f"{z.id} {('#' + str(z.marker_id)) if z.marker_id is not None else ''}",
                        tuple(pts[0] + [4, 20]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        if drag["start"]:
            cv2.rectangle(view, drag["start"], drag["end"], (0, 255, 255), 2)
        msg = "LIVE - press C to freeze" if live else "Drag to add a zone | U undo | S save | Q quit"
        cv2.putText(view, msg, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(view, msg, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow(WIN, view)
        key = cv2.waitKey(15) & 0xFF

        if drag["done"]:
            (x1, y1), (x2, y2) = drag["done"]
            drag["done"] = None
            if live:
                print("Freeze the picture first (C).")
            elif abs(x2 - x1) > 10 and abs(y2 - y1) > 10:
                x1, x2 = sorted((x1, x2))
                y1, y2 = sorted((y1, y2))
                poly = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                zid = ask("Zone id (e.g. BOX_1, ASSEMBLY)", f"BOX_{len(zones) + 1}").upper().replace(" ", "_")
                if any(z.id == zid for z in zones):
                    print(f"{zid} already exists - zone not added")
                    continue
                label = ask("Label shown on screen", zid.replace("_", " ").title())
                typ = ask("Type: box or area", "area" if "ASSEM" in zid else "box").lower()
                z = Zone(zid, label, typ if typ in ("box", "area") else "box", poly)
                if z.type == "area":
                    z.dwell_ms = int(ask("Hand must stay how many ms to count as assembly", "2000"))
                elif ask("Check if the object is there / not there? (y/n)", "n").lower().startswith("y"):
                    z.presence = {"min_changed": 0.06, "pixel_diff": 30}
                    print("  Remember: press E later with this area EMPTY to take its empty picture.")
                inside = [mid for mid, c in found.items()
                          if cv2.pointPolygonTest(np.array(poly, np.float32),
                                                  tuple(map(float, c.reshape(4, 2).mean(axis=0))), False) >= 0]
                if len(inside) == 1:
                    z.marker_id = inside[0]
                    z.marker_rel = make_relative(poly, found[inside[0]])
                    print(f"Linked to sticker #{inside[0]} - this zone will follow the box.")
                elif len(inside) > 1:
                    print(f"More than one sticker inside {inside}; zone stays fixed. Draw a tighter box.")
                zones.append(z)
                print(f"Added {z.id} ({z.type})")
        if key == ord("c") and cap is not None:
            live = not live
        elif key == ord("e"):
            checked = [z for z in zones if z.presence is not None]
            if not checked:
                print("No zone has the object check turned on.")
            elif live:
                print("Freeze the picture first (C), with the checked areas EMPTY.")
            else:
                pc = PresenceChecker(os.path.join(args.config, "empty_pictures"))
                done = pc.capture(frame, ZoneSet(zones))
                print(f"Empty pictures saved for: {', '.join(done)}")
        elif key == ord("u") and zones:
            print(f"Removed {zones.pop().id}")
        elif key == ord("s"):
            h, w = frame.shape[:2]
            ZoneSet(zones, (w, h)).save(out_path)
            print(f"Saved {len(zones)} zones to {out_path}")
        elif key in (ord("q"), 27):
            if zones and ask("Save before quitting? (y/n)", "y").lower().startswith("y"):
                h, w = frame.shape[:2]
                ZoneSet(zones, (w, h)).save(out_path)
                print(f"Saved {len(zones)} zones to {out_path}")
            break
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
