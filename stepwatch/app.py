"""Live step tracker.

Camera frame -> hands -> PICK / ASSEMBLE events -> verifier -> screen (step list, green/red) + beep + logs.

Keys in the window:
    SPACE  start / end cycle          M  next model (product)
    R      restart current cycle      Z  show / hide zones
    E      take EMPTY pictures for the object check (clear those areas first!)
    1-9    (only with --blank) put / take away the fake object in checked zone 1-9
    Q/ESC  quit
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

from .hand_tracker import HAND_CONNECTIONS, HandIdAssigner, MediaPipeHands, MouseHand, one_hand, tracking_point
from .outputs import CsvLog, Mqtt, beep
from .pick_detector import Event, PickDetector
from .presence import PresenceChecker
from .verifier import ACTIVE, DONE, FIXED, MISSED, PENDING, SHORT, Verifier, steps_from_config
from .zones import ZoneSet

PANEL_W = 380
WIN = "DigiMach StepWatch"

# BGR colours
GREEN, RED, AMBER, GREY, WHITE, BLUE, DARK = (80, 175, 76), (60, 60, 220), (40, 170, 240), (150, 150, 150), \
    (255, 255, 255), (220, 150, 40), (40, 40, 40)
STATUS_COL = {PENDING: GREY, ACTIVE: BLUE, DONE: GREEN, FIXED: AMBER, SHORT: RED, MISSED: RED}


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Station:
    """All logic for one station, without any window. Can be driven by a camera, a video or a test."""

    def __init__(self, settings: dict, zones: ZoneSet, pick_lists: dict, logger=None, mqtt=None,
                 empty_pictures_folder: str = "config/empty_pictures", load_empty_pictures: bool = True):
        self.s = settings
        self.zones = zones
        self.models: List[dict] = pick_lists["models"]
        if not self.models:
            raise ValueError("pick_lists.json has no models")
        missing = {st["zone"] for m in self.models for st in m["steps"]} - set(zones.by_id)
        if missing:
            raise ValueError(f"Pick lists use zones that are not in zones.json: {sorted(missing)}")
        self.model_idx = 0
        self.detector = PickDetector(settings.get("min_dwell_ms", 200), settings.get("exit_frames", 4),
                                     settings.get("zone_padding_px", 10), settings.get("pick_hold_ms"))
        self.ids = HandIdAssigner()
        self.log = logger
        self.mqtt = mqtt
        self.banner: Optional[tuple] = None      # (text, colour, until_ms)
        self.locked = False                      # stopped at a mistake ("stop_on_error"): nothing counts until SPACE
        self.held = False                        # "resume_after_error": stopped, and SPACE goes on at the same step
        self.waiting: list = []                  # (event, check by ms): events waiting for the other hand's pick
        self._one_last = None                    # "one_hand": where the hand that is followed was last seen
        self.print_xy = settings.get("print_coordinates", False)       # hand coordinates, events and results in the terminal
        self._hand_was_seen = False
        self.flash: Dict[str, float] = {}        # zone id -> red until ms
        self.last_result = None
        self._auto_end_at: Optional[float] = None
        self.last_points: Dict[str, tuple] = {}
        self.last_hands: List = []
        self.pending: List[dict] = []            # object checks waiting for the hand to leave
        # "object_events": steps are counted when the object itself is gone / back, not when a hand reaches in
        self.by_object = bool(settings.get("object_events", False))
        self.obj_state: Dict[str, bool] = {}     # zone id -> object is there (last settled reading)
        self.obj_queue: List[dict] = []          # changes waiting until the other places are in plain view too
        self.early: Dict[str, str] = {}          # changes that came too early in the order
        self.work_ms = 0.0                       # how long the current "assemble" step has been going on
        self._last_ms: Optional[float] = None
        self._all_back_at: Optional[float] = None
        self.presence: Optional[PresenceChecker] = None
        self.missing_empty: List[str] = []
        if any(z.presence is not None for z in zones.zones):
            self.presence = PresenceChecker(empty_pictures_folder, settings.get("presence_stable_frames", 8),
                                            settings.get("presence_hand_margin_px", 40),
                                            stable_ms=settings.get("presence_stable_ms", 0))
            if load_empty_pictures:
                self.missing_empty = self.presence.load(zones)
            else:
                self.missing_empty = [z.id for z in zones.zones if z.presence is not None]
            if self.missing_empty:
                self.show("No EMPTY picture for: " + ", ".join(self.missing_empty) + ". Clear them and press E",
                          AMBER, 0, 8)
        self._make_verifier()

    # --------------------------------------------------------------- models
    @property
    def model_name(self) -> str:
        return self.models[self.model_idx]["model"]

    def _make_verifier(self):
        m = self.models[self.model_idx]
        self.verifier = Verifier(m["model"], steps_from_config(m["steps"], self.zones.labels()), self.zones.labels())

    def set_model(self, idx: int, t_ms: float):
        if self.verifier.active:
            self.end_cycle(t_ms)
        self.model_idx = idx % len(self.models)
        self._make_verifier()
        self.show(f"Model: {self.model_name}", BLUE, t_ms, 1.5)

    # --------------------------------------------------------------- cycles
    def start_cycle(self, t_ms: float, reset_detector: bool = True):
        if reset_detector:
            self.detector.reset()
        self.verifier.start_cycle(t_ms)
        self._auto_end_at = None
        self.pending.clear()
        self.early.clear()
        self.work_ms = 0.0
        self._all_back_at = None
        self.banner = None
        self.locked = self.held = False
        self.waiting.clear()

    def end_cycle(self, t_ms: float, close: bool = True):
        if not self.verifier.active:
            return None
        if self.pending and self.log:
            for p in self.pending:
                self.log.note(self.model_name, f"Step {p['step'] + 1}: object check not finished at cycle end")
        self.pending.clear()
        n_before = len(self.verifier.alerts)
        res = self.verifier.end_cycle(t_ms, close)
        self.last_result = res
        self._auto_end_at = None
        for a in self.verifier.alerts[n_before:]:      # steps found missing at cycle end
            if self.log:
                self.log.alert(res.model, a)
            if self.mqtt:
                self.mqtt.alert(res.model, a)
        if self.log:
            self.log.cycle(res)
        if self.mqtt:
            self.mqtt.cycle(res)
        self.say(t_ms, f"RESULT {self.result_text(res.result)}  ({(res.end_ms - res.start_ms) / 1000:.1f} s)")
        col = GREEN if res.result == "OK" else (AMBER if res.result == "NG_FIXED" else RED)
        self.show(self.result_text(res.result), col, t_ms, 2.5)
        if res.result == "NG":
            beep(900, 400)
        return res

    # ------------------------------------------------------- terminal log
    def say(self, t_ms: float, text: str):
        if self.print_xy:
            print(f"{t_ms / 1000:8.2f}s  {text}", flush=True)

    def print_zones(self):
        """Where every box, area or object is (pixels: x from the left, y from the top). Once, at the start."""
        point = {"palm": "middle of the palm", "index_tip": "tip of the index finger"}.get(self.s.get("track_point", "palm"), "palm")
        print(f"Coordinates in pixels: x from the left, y from the top. Hand point = {point}.", flush=True)
        for z in self.zones.zones:
            pts = np.array((z.presence or {}).get("outline", z.polygon), dtype=float)
            (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
            print(f"ZONE {z.id} ({z.label}): x {x0:.0f} to {x1:.0f}, y {y0:.0f} to {y1:.0f}, "
                  f"centre ({(x0 + x1) / 2:.0f}, {(y0 + y1) / 2:.0f})", flush=True)

    def _print_hands(self, hands, pts, t_ms: float, shape):
        if not hands:
            if self._hand_was_seen:
                self.say(t_ms, "no hand")
            self._hand_was_seen = False
            return
        self._hand_was_seen = True
        h, w = shape[:2]
        boxes = [z for z in self.zones.zones           # an area that is the whole picture tells nothing
                 if not (z.type == "area" and cv2.contourArea(np.array(z.polygon, np.float32)) > 0.9 * w * h)]
        parts, all_points = [], []
        for hid, p in self.last_points.items():
            inside = next((z.label for z in boxes if z.contains(p, self.detector.padding_px)), "-")
            parts.append(f"hand {hid} ({p[0]:.0f}, {p[1]:.0f}) in {inside}")
            if self.s.get("print_all_points"):
                lm = hands[next(i for i, q in enumerate(pts) if q is p)]
                all_points.append(f"          hand {hid} all 21 points: " + " ".join(f"{i}:({x:.0f},{y:.0f})" for i, (x, y) in enumerate(lm)))
        self.say(t_ms, "   ".join(parts))
        for line in all_points:
            print(line, flush=True)

    # ------------------------------------------------------------ messages
    def result_text(self, result: str) -> str:
        """Screen text for a cycle result. "result_words" in settings.json can replace OK / NG / NG_FIXED."""
        return self.s.get("result_words", {}).get(result, f"Cycle {result}")

    def show(self, text, colour, t_ms, seconds=None):
        secs = seconds if seconds is not None else self.s.get("warning_seconds", 3)
        self.banner = (text, colour, t_ms + secs * 1000)

    def _resume_mode(self) -> bool:
        return bool(self.s.get("stop_on_error") and self.s.get("resume_after_error") and not self.by_object)

    def _handle_alerts(self, alerts, t_ms, before=None):
        """before: the step list as it was before this event (resume mode), to go back to after a mistake."""
        for a in alerts:
            self.say(t_ms, ("WARNING " if a.is_error else "") + a.message)
            if self.log:
                self.log.alert(self.model_name, a)
            if self.mqtt:
                self.mqtt.alert(self.model_name, a)
            if a.is_error:
                self.show("WARNING: " + a.message, RED, t_ms)
                if a.zone:
                    self.flash[a.zone] = t_ms + 1500
                beep()
            elif a.code == "FIXED":
                self.show(a.message, AMBER, t_ms, 2)
        first = next((a for a in alerts if a.is_error), None)
        if first and self.verifier.active and self.s.get("stop_on_error", False):
            if before is not None:
                self.hold(first, before, t_ms)
            else:
                self.stop(first, t_ms)

    def hold(self, alert, before, t_ms: float):
        """A mistake: the wrong pick does not count, and the task waits at the same step. After SPACE it goes on
        from there (picks already done stay done). The mistake is kept, so the result is CORRECTED, not ALL CORRECT."""
        self.verifier = before
        self.verifier.alerts.append(alert)
        self.locked = self.held = True
        self.show(f"{self.result_text('NG')}: {alert.message}.   Put it back, then press SPACE", RED, t_ms, 10 ** 7)

    def stop(self, alert, t_ms: float):
        """A mistake ends the task at once as NOT CORRECT. Nothing counts until SPACE is pressed."""
        res = self.end_cycle(t_ms, close=False)
        self.locked = True
        self.show(f"{self.result_text(res.result)}: {alert.message}", RED, t_ms, 10 ** 7)     # stays until SPACE

    def unlock(self, t_ms: float):
        """After a stop: ready for the next task. With objects, it starts when the first object is taken."""
        self.locked = False
        self.banner = None
        if self.held:                   # go on at the step where the mistake happened
            self.held = False
            for a in self.verifier.alerts:
                if a.is_error:
                    a.fixed = True
            self.detector.reset()
            return
        self._make_verifier()           # a clean step list: the stopped task is already saved in the log
        if not self.by_object:
            self.start_cycle(t_ms)

    # ------------------------------------------------------- object check
    def capture_empty(self, frame, t_ms: float, save: bool = True):
        if not self.presence:
            self.show("No zone has the object check turned on", AMBER, t_ms, 3)
            return []
        done = self.presence.capture(frame, self.zones, save)
        self.missing_empty = [z for z in self.missing_empty if z not in done]
        self.show("Empty pictures taken: " + ", ".join(done), GREEN, t_ms, 3)
        return done

    def _queue_object_check(self, ev):
        i = self.verifier.last_pick_step
        if i is None or not self.presence:
            return
        st = self.verifier.steps[i]
        if not st.expect:
            return
        if st.zone in self.missing_empty:
            self.show(f"Cannot check object in {self.zones.by_id[st.zone].label}: no empty picture (press E)",
                      AMBER, ev.t_ms, 3)
            return
        # t_enter: any steady reading that starts after the hand entered is a reading after it left,
        # because readings are paused while the hand is in or near the zone.
        self.pending.append({"step": i, "zone": st.zone, "expect": st.expect, "t": ev.t_enter_ms,
                             "deadline": ev.t_ms + self.s.get("object_check_timeout_ms", 3000)})

    def _run_object_checks(self, t_ms: float):
        for p in list(self.pending):
            seen = self.presence.reading_after(p["zone"], p["t"])
            if seen is not None:
                ok = (not seen) if p["expect"] == "taken" else seen
                self.pending.remove(p)
                self._handle_alerts(self.verifier.object_check(p["step"], ok, t_ms), t_ms)
            elif t_ms > p["deadline"]:
                self.pending.remove(p)
                msg = f"Step {p['step'] + 1}: could not check object (hand stayed near the area)"
                self.show(msg, AMBER, t_ms, 2)
                if self.log:
                    self.log.note(self.model_name, msg)

    # ------------------------------------------------- steps from the objects
    def _on_change(self, ch: dict, t_ms: float):
        zone, change = ch["zone"], ch["change"]
        if self.log:
            self.log.event(self.model_name, Event(change.upper(), zone, "", ch["since"], t_ms))
        self.say(t_ms, f"{change.upper()} {self.zones.by_id[zone].label}")
        if self.locked:
            return
        if not self.verifier.active:
            if change != "taken":
                return
            self.start_cycle(ch["since"], reset_detector=False)
        self.early.pop(zone, None)
        alerts = self.verifier.on_pick(zone, t_ms, change)
        i = self.verifier.last_pick_step
        if i is not None:
            self.verifier.obj_ok[i] = True
        elif any(a.code == "OUT_OF_ORDER" for a in alerts):
            self.early[zone] = change
        if change == "placed" or i is None:
            self.work_ms = 0.0
        self._handle_alerts(alerts, t_ms)

    def _follow_objects(self, t_ms: float):
        for z in self.zones.zones:
            r = self.presence.readings.get(z.id) if z.presence is not None else None
            if r is None or r.present is None or r.present == self.obj_state.get(z.id):
                continue
            if z.id in self.obj_state:
                self.obj_queue = [q for q in self.obj_queue if q["zone"] != z.id]
                self.obj_queue.append({"zone": z.id, "change": "placed" if r.present else "taken",
                                       "since": r.since_ms, "old_seen": r.old_seen_ms, "t": t_ms})
            self.obj_state[z.id] = r.present

        # Two things can change behind one arm: wait until every place is in view. If the camera could not see which
        # came first, assume the right order. If it did see it, keep the order it saw.
        wait = self.s.get("object_wait_ms", 2500)
        clear = all(self.presence.settled(z) for z in self.obj_state)
        while self.obj_queue and (clear or t_ms - self.obj_queue[0]["t"] >= wait):
            want = [(s.zone, s.expect) for s in self.verifier.expected_steps()]
            first = min(self.obj_queue, key=lambda q: q["since"])
            ch = next((q for q in self.obj_queue if (q["zone"], q["change"]) in want and q["old_seen"] <= first["since"]),
                      first)
            self.obj_queue.remove(ch)
            self._on_change(ch, t_ms)

        if not self.verifier.active:
            return
        # everything is back but a step was skipped or done in the wrong order: the task is over, show the result
        if all(self.obj_state.values()) and not self.obj_queue and any(a.is_error for a in self.verifier.alerts):
            if self._all_back_at is None:
                self._all_back_at = t_ms
            elif t_ms - self._all_back_at > 4000:
                self.end_cycle(t_ms)
                return
        else:
            self._all_back_at = None
        dt = min(t_ms - self._last_ms, 500) if self._last_ms is not None else 0
        for s in self.verifier.expected_steps():
            if s.type == "assemble":      # the objects are in use: time counts, the hand need not be seen
                self.work_ms += dt
                if self.work_ms >= self.zones.by_id[s.zone].dwell_ms:
                    self._handle_alerts(self.verifier.on_assemble(s.zone, t_ms), t_ms)
                    self.work_ms = 0.0
            elif self.early.get(s.zone) == s.expect:       # was already done, only too early
                del self.early[s.zone]
                self._handle_alerts(self.verifier.on_pick(s.zone, t_ms, s.expect), t_ms)

    def next_text(self) -> str:
        v = self.verifier
        if self.locked:
            if self.held:
                return f"STOPPED.  Put it back and press SPACE.   Then: {v.expected_text()}"
            return "STOPPED.  Put everything back, then press SPACE" if self.by_object else "STOPPED.  Press SPACE to start again"
        if self.by_object and (not v.active or (v.w == 0 and not any(v.counts))):
            gone = [self.zones.by_id[z].label for z, there in self.obj_state.items() if not there]
            if gone:
                return f"First put the {' and the '.join(gone)} in place"
        steps = v.expected_steps() if v.active else []
        if self.by_object and steps and steps[0].type == "assemble":
            need = self.zones.by_id[steps[0].zone].dwell_ms / 1000
            return f"{steps[0].label}   ({self.work_ms / 1000:.0f} of {need:.0f} seconds)"
        return v.expected_text()

    # ---------------------------------------------------------------- frame
    def process(self, frame, tracker, t_ms: float):
        lost = self.zones.update_from_markers(frame, t_ms, self.s.get("marker_lost_ms", 3000))
        for z in lost:
            self.show(f"WARNING: {z.label} not visible - check camera / box", RED, t_ms)
            beep(600, 300)

        hands = tracker.detect(frame, t_ms)
        pts = [tracking_point(h, self.s.get("track_point", "palm")) for h in hands]
        if self.s.get("one_hand") and len(hands) > 1:
            i = one_hand(hands, pts, self._one_last)
            hands, pts = [hands[i]], [pts[i]]
        self._one_last = pts[0] if pts else self._one_last
        self.last_hands = hands
        self.last_points = self.ids.assign(pts)
        if self.print_xy:
            self._print_hands(hands, pts, t_ms, frame.shape)
        if self.presence:
            self.presence.update(frame, self.zones, self.last_points, t_ms, hands if self.by_object else None)
        if self.by_object:
            events = []
            self._follow_objects(t_ms)
            self._last_ms = t_ms
        else:
            events = self.detector.update(self.last_points, self.zones, t_ms)

        for ev in events:
            self.say(t_ms, f"{ev.type} {self.zones.by_id[ev.zone].label}  (hand {ev.hand})")
            if self.log:
                self.log.event(self.model_name, ev)
            if self.mqtt:
                self.mqtt.event(self.model_name, ev)
            if self.locked:
                continue
            if not self.verifier.active:
                if ev.type == "PICK" and self.s.get("auto_start_on_first_pick", True):
                    self.start_cycle(ev.t_enter_ms, reset_detector=False)
                else:
                    continue
            self.waiting.append((ev, t_ms + self.s.get("two_hand_wait_ms", 1500)))
        self._check_waiting(t_ms)

        if self.pending:
            self._run_object_checks(t_ms)

        if self.verifier.is_complete and not self.pending and self.s.get("auto_end_when_complete", True):
            if self._auto_end_at is None:
                self._auto_end_at = t_ms + self.s.get("auto_end_delay_ms", 1500)
            elif t_ms >= self._auto_end_at:
                self.end_cycle(t_ms)
        return events

    def _check_waiting(self, t_ms: float):
        """Events are checked in step order when two hands work at the same time: a pick from a later bin waits
        while the other hand is still in the bin of the step that is due (up to two_hand_wait_ms)."""
        while self.waiting:
            if self.locked or not self.verifier.active:
                self.waiting.clear()
                return
            due = set(self.verifier.expected_zones())
            nxt = next((w for w in self.waiting if w[0].zone in due), None)
            if nxt is None:
                nxt = next((w for w in self.waiting if t_ms >= w[1] or not self._other_hand_coming(w[0], due)),
                           None)
            if nxt is None:
                return
            self.waiting.remove(nxt)
            self._apply(nxt[0], t_ms)

    def _other_hand_coming(self, ev, due) -> bool:
        """Another hand is in a bin that is due now, and its pick there is still to come."""
        d = self.detector
        return any(h != ev.hand and st.zone in due and not (d.hold_ms and st.picked) for h, st in d.hands.items())

    def _apply(self, ev, t_ms: float):
        before = copy.deepcopy(self.verifier) if self._resume_mode() else None
        if ev.type == "PICK":
            self._handle_alerts(self.verifier.on_pick(ev.zone, ev.t_ms), t_ms, before)
            self._queue_object_check(ev)
        else:
            self._handle_alerts(self.verifier.on_assemble(ev.zone, ev.t_ms), t_ms, before)

    # ----------------------------------------------------------------- draw
    def draw(self, frame, t_ms: float, show_zones=True, fps=0.0):
        h, w = frame.shape[:2]
        view = frame.copy()
        expected = set(self.verifier.expected_zones()) if self.verifier.active else set()
        hand_in = {zid for zid, ok in self.detector.hand_zones().values() if zid}

        if show_zones:
            overlay = view.copy()
            for z in self.zones.zones:
                pts = np.array((z.presence or {}).get("outline", z.polygon), dtype=np.int32)
                if len(pts) < 3 or (z.type == "area" and cv2.contourArea(pts) > 0.9 * w * h):
                    continue        # an area that is the whole picture needs no outline
                if not z.visible:
                    col = GREY
                elif self.flash.get(z.id, 0) > t_ms:
                    col = RED
                elif z.id in expected:
                    col = GREEN
                else:
                    col = WHITE
                if z.id in hand_in or self.flash.get(z.id, 0) > t_ms or z.id in expected:
                    cv2.fillPoly(overlay, [pts], col)
                cv2.polylines(view, [pts], True, col, 3 if z.id in expected else 1, cv2.LINE_AA)
                cx, cy = z.center()
                _text(view, z.label + ("" if z.visible else " (not seen)"), (int(cx) - 50, int(cy)), 0.55, col, 2)
                if self.presence and z.presence is not None:
                    r = self.presence.readings.get(z.id)
                    if z.id in self.missing_empty:
                        tag, tcol = "no empty picture", AMBER
                    elif r is None or r.present is None:
                        tag, tcol = "object: ?", GREY
                    elif r.blocked:
                        tag, tcol = "object: (hand)", GREY
                    else:
                        tag, tcol = ("HAS OBJECT" if r.present else "EMPTY"), (GREEN if r.present else WHITE)
                    if self.by_object:
                        there = self.obj_state.get(z.id)
                        tag, tcol = {None: ("...", GREY), True: ("here", GREEN), False: ("taken", AMBER)}[there]
                    elif r is not None and not r.blocked and z.id not in self.missing_empty:
                        tag += f"  {r.ratio * 100:.0f}%"
                    _text(view, tag, (int(cx) - 50, int(cy) + 24), 0.5, tcol, 1)
            cv2.addWeighted(overlay, 0.25, view, 0.75, 0, view)

        for hand in self.last_hands:
            if len(set(hand)) > 1:
                for a, b in HAND_CONNECTIONS:
                    cv2.line(view, tuple(map(int, hand[a])), tuple(map(int, hand[b])), (200, 200, 200), 1, cv2.LINE_AA)
        for hid, p in self.last_points.items():
            cv2.circle(view, (int(p[0]), int(p[1])), 10, (0, 120, 255), -1, cv2.LINE_AA)
            cv2.circle(view, (int(p[0]), int(p[1])), 10, WHITE, 2, cv2.LINE_AA)

        if self.banner and self.banner[2] > t_ms:
            text, col, _ = self.banner
            cv2.rectangle(view, (0, 0), (w, 56), col, -1)
            _text(view, text, (14, 37), 0.8, WHITE, 2)

        panel = np.full((h, PANEL_W, 3), 30, np.uint8)
        y = 34
        _text(panel, self.model_name, (16, y), 0.75, WHITE, 2, False)
        y += 28
        v = self.verifier
        state = f"Cycle running  {(t_ms - v.start_ms) / 1000:4.1f}s" if v.active else "STOPPED - press SPACE" if self.locked else (
            "Waiting for you to start" if self.by_object else "Waiting - pick or SPACE to start")
        _text(panel, state, (16, y), 0.5, GREEN if v.active else RED if self.locked else GREY, 1, False)
        y += 18
        cv2.line(panel, (16, y), (PANEL_W - 16, y), (70, 70, 70), 1)
        y += 26
        for i, st in enumerate(v.steps):
            status = v.status[i]
            col = STATUS_COL.get(status, GREY)
            if not v.active and status in (PENDING, ACTIVE):
                col = GREY
            if v.obj_ok[i] is False:
                col = RED
            box_h = 40
            if v.active and status == ACTIVE:
                cv2.rectangle(panel, (10, y - 24), (PANEL_W - 10, y - 24 + box_h), (70, 55, 25), -1)
            cv2.circle(panel, (28, y - 5), 9, col, -1, cv2.LINE_AA)
            if st.label != self.zones.by_id[st.zone].label:      # own wording, e.g. "Take pen"
                what = f"{st.number}. {st.label}"
            else:
                what = f"{st.number}. " + ("Pick " + st.label if st.type == "pick" else "Assemble (" + st.label + ")")
            if st.group:
                what += "  *any order"
            _text(panel, what[:34], (46, y), 0.52, WHITE, 1, False)
            sub = f"{v.counts[i]}/{st.count}" if st.type == "pick" else ""
            if v.over[i]:
                sub += f"  +{v.over[i]} extra"
            if st.expect:
                ok = v.obj_ok[i]
                checking = any(p["step"] == i for p in self.pending)
                sub += "  obj " + ("checking" if checking else {True: "OK", False: "WRONG", None: "-"}[ok])
            if self.by_object:
                word = {PENDING: "", ACTIVE: "now" if v.active else "", DONE: "done", FIXED: "done late", MISSED: "MISSED"}
                sub = ""
                status = word.get(status, status)
            _text(panel, f"{status:<8} {sub}", (46, y + 15), 0.42, col, 1, False)
            y += box_h + 6
        y += 6
        cv2.line(panel, (16, y), (PANEL_W - 16, y), (70, 70, 70), 1)
        y += 24
        errs = [a for a in v.alerts if a.is_error]
        _text(panel, f"Warnings this cycle: {len(errs)}", (16, y), 0.5, RED if errs else GREY, 1, False)
        for a in errs[-3:]:
            y += 20
            _text(panel, ("(fixed) " if a.fixed else "") + a.message[:44], (16, y), 0.4, AMBER if a.fixed else RED, 1, False)
        if self.last_result:
            r = self.last_result
            col = GREEN if r.result == "OK" else (AMBER if r.result == "NG_FIXED" else RED)
            _text(panel, f"Last: {self.result_text(r.result)}  ({(r.end_ms - r.start_ms) / 1000:.1f}s)", (16, h - 60), 0.55, col, 2, False)
        keys = (("", "SPACE = start again    Q = quit") if self.by_object else
                ("SPACE start/end  M model", "R restart  Z zones  E empty pics  Q quit"))
        _text(panel, f"{fps:4.1f} fps   {keys[0]}", (16, h - 30), 0.42, GREY, 1, False)
        _text(panel, keys[1], (16, h - 12), 0.42, GREY, 1, False)
        screen = np.hstack([view, panel])
        if self.s.get("show_next_step"):      # under the picture, so it hides nothing
            bar = np.full((64, screen.shape[1], 3), 40, np.uint8)
            _text(bar, self.next_text() if self.locked else "NEXT:  " + self.next_text(), (16, 42), 1.0, RED if self.locked else GREEN, 2)
            screen = np.vstack([screen, bar])
        return screen


def _text(img, s, org, scale, col, thick, outline=True):
    if outline:   # dark edge so text stays readable on top of the camera picture
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def open_source(settings, video: Optional[str]):
    if video:
        cap = cv2.VideoCapture(video)
    else:
        idx = settings.get("camera_index", 0)
        backend = cv2.CAP_DSHOW if os.name == "nt" and settings.get("use_directshow", True) else cv2.CAP_ANY
        cap = cv2.VideoCapture(idx, backend)
        if settings.get("camera_mjpg"):    # most webcams give 30 pictures a second at 1280 x 720 only in this format
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.get("width", 1280))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.get("height", 720))
        if settings.get("camera_mjpg") and cap.isOpened() and not cap.read()[0]:
            cap.release()                  # this camera does not like it: open it the normal way
            return open_source({**settings, "camera_mjpg": False}, None)
        if settings.get("lock_exposure"):
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)   # manual mode on most UVC drivers
            cap.set(cv2.CAP_PROP_EXPOSURE, settings.get("exposure", -6))
        if settings.get("lock_focus"):
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {'video ' + video if video else 'camera ' + str(settings.get('camera_index', 0))}")
    return cap


class Camera:
    """The live camera. A failed picture does not stop the program: it waits and opens the camera again."""

    def __init__(self, settings: dict, give_up_s: float = 20):
        self.settings, self.give_up_s = settings, give_up_s
        self.cap = open_source(settings, None)
        self.lost_since: Optional[float] = None
        self._next_try = 0.0

    def read(self):
        """Returns (True, picture), (True, None) while the camera is lost, or (False, None) after giving up."""
        ok, frame = self.cap.read() if self.cap is not None else (False, None)
        if ok and frame is not None:
            self.lost_since = None
            return True, frame
        now = time.monotonic()
        if self.lost_since is None:
            self.lost_since, self._next_try = now, now + 1      # often only one bad picture: first just read again
        if now - self.lost_since > self.give_up_s:
            return False, None
        if now >= self._next_try:
            self.release()
            try:
                self.cap = open_source(self.settings, None)
            except SystemExit:
                self.cap = None
            self._next_try = time.monotonic() + 2
        return True, None

    def get(self, prop):
        return self.cap.get(prop) if self.cap is not None else 0

    def release(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = None


CAMERA_LOST = "Camera lost - trying again. Is another program using it?"


def main(argv=None, camera: Optional[Camera] = None):
    ap = argparse.ArgumentParser(description="DigiMach StepWatch - live step tracking with warnings")
    ap.add_argument("--config", default="config", help="folder with settings.json, zones.json, pick_lists.json")
    ap.add_argument("--video", help="use a recorded video instead of the camera")
    ap.add_argument("--mouse", action="store_true", help="use the mouse as the hand (hold left button)")
    ap.add_argument("--blank", action="store_true", help="with --mouse: no camera, draw zones on a grey canvas")
    ap.add_argument("--record", help="save the camera feed to this .mp4 file (for testing later)")
    ap.add_argument("--model", help="start with this model name")
    args = ap.parse_args(argv)

    settings = load_json(os.path.join(args.config, "settings.json"))
    zones = ZoneSet.load(os.path.join(args.config, "zones.json"))
    pick_lists = load_json(os.path.join(args.config, "pick_lists.json"))
    log = CsvLog(settings.get("log_folder", "logs"))
    mqtt = Mqtt(settings.get("mqtt", {}), settings.get("device_id", "STATION"))
    station = Station(settings, zones, pick_lists, log, mqtt,
                      empty_pictures_folder=os.path.join(args.config, "empty_pictures"),
                      load_empty_pictures=not args.blank)
    if station.print_xy:
        station.print_zones()
    if args.model:
        names = [m["model"] for m in station.models]
        if args.model not in names:
            raise SystemExit(f"Unknown model {args.model!r}. Known: {names}")
        station.set_model(names.index(args.model), 0)

    if args.mouse:
        tracker = MouseHand()
    else:
        tracker = MediaPipeHands(settings.get("hand_model_path", "models/hand_landmarker.task"),
                                 settings.get("max_hands", 2), settings.get("min_detection", 0.5),
                                 settings.get("min_tracking", 0.5))

    cap = None
    if args.blank:
        if not args.mouse:
            raise SystemExit("--blank only works together with --mouse")
        bw, bh = zones.image_size or (settings.get("width", 1280), settings.get("height", 720))
        blank = np.full((bh, bw, 3), 60, np.uint8)
        # practice mode: fake objects in the checked zones, toggled with keys 1-9
        fake_zones = [z for z in zones.zones if z.presence is not None]
        fake_on = {z.id: True for z in fake_zones}
        if fake_zones:
            station.capture_empty(blank, 0, save=False)
            station.show("Practice: keys 1-9 put / take away objects in " +
                         ", ".join(f"{n + 1}={z.label}" for n, z in enumerate(fake_zones)), BLUE, 0, 8)
    else:
        cap = open_source(settings, args.video) if args.video else (camera or Camera(settings))

    writer = None
    screen = None
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    if args.mouse:
        cv2.setMouseCallback(WIN, tracker.on_mouse)

    t0 = time.monotonic()
    show_zones, fps, last = True, 0.0, time.monotonic()
    if not station.by_object:
        print(__doc__)
    try:
        while True:
            if cap is None:
                frame = blank.copy()
                for z in fake_zones:
                    if fake_on[z.id]:
                        x, y, w, h = cv2.boundingRect(np.array(z.polygon, dtype=np.int32))
                        cv2.rectangle(frame, (x + w // 4, y + h // 4), (x + 3 * w // 4, y + 3 * h // 4),
                                      (60, 200, 230), -1)
                ok = True
            else:
                ok, frame = cap.read()
            if ok and frame is None:          # camera lost for the moment: keep the window alive
                wait_pic = np.full((400, 1100, 3), 40, np.uint8) if screen is None else screen.copy()
                cv2.rectangle(wait_pic, (0, 0), (wait_pic.shape[1], 56), RED, -1)
                _text(wait_pic, CAMERA_LOST, (14, 37), 0.8, WHITE, 2)
                cv2.imshow(WIN, wait_pic)
                if cv2.waitKey(100) & 0xFF in (ord("q"), 27):
                    break
                continue
            if not ok:
                print("End of video." if args.video else
                      "The camera did not come back. Close other programs that use it, then start again.")
                if station.verifier.active:
                    station.end_cycle((time.monotonic() - t0) * 1000)
                break
            if args.video:
                t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            else:
                t_ms = (time.monotonic() - t0) * 1000

            if args.record and writer is None:
                fh, fw = frame.shape[:2]
                writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 30, (fw, fh))
            if writer is not None:
                writer.write(frame)

            station.process(frame, tracker, t_ms)
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            screen = station.draw(frame, t_ms, show_zones, fps)
            cv2.imshow(WIN, screen)

            key = cv2.waitKey(1) & 0xFF
            if ord("A") <= key <= ord("Z"):       # Caps Lock on
                key += 32
            if station.by_object and key in (ord("e"), ord("m")):
                continue
            if key in (ord("q"), 27):
                if station.verifier.active:
                    station.end_cycle(t_ms)
                break
            if key == ord(" "):
                if station.locked:
                    station.unlock(t_ms)
                elif station.verifier.active and not station.by_object:
                    station.end_cycle(t_ms)
                else:
                    station.start_cycle(t_ms)
            elif key == ord("r"):
                station.start_cycle(t_ms)
            elif key == ord("m"):
                station.set_model(station.model_idx + 1, t_ms)
            elif key == ord("z"):
                show_zones = not show_zones
            elif key == ord("e"):
                station.capture_empty(frame, t_ms, save=not args.blank)
            elif args.blank and ord("1") <= key <= ord("9"):
                n = key - ord("1")
                if n < len(fake_zones):
                    zid = fake_zones[n].id
                    fake_on[zid] = not fake_on[zid]
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        tracker.close()
        mqtt.close()
        cv2.destroyAllWindows()
        print(f"Results are saved in {log.cycles_path}" if station.by_object else
              f"Logs: {log.events_path}, {log.cycles_path}")


if __name__ == "__main__":
    main()
