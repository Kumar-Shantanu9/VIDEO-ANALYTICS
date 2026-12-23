"""Step verifier: checks pick / assembly events against the pick list of the current model.

Pure logic: no camera, no clock, no screen. Same input -> same output, so it is easy to test
and can later be ported 1:1 to the Go Activity Engine.

Rules
- Steps run in order. Consecutive steps that share the same "group" value may be done in any order.
- Each pick step names a zone (box) and a count. One pick = one reach into the box.
- An "assemble" step is done when the hand stays in its area long enough (the detector decides that).
- Mistakes: WRONG_BOX, COUNT_OVER, COUNT_SHORT, OUT_OF_ORDER, MISSED_STEP.
- A short step can be fixed later in the same cycle (FIXED); the cycle is then NG_FIXED, not OK.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

PENDING, ACTIVE, DONE, SHORT, MISSED, FIXED = "PENDING", "ACTIVE", "DONE", "SHORT", "MISSED", "FIXED"

ERROR_CODES = {"WRONG_BOX", "COUNT_OVER", "COUNT_SHORT", "OUT_OF_ORDER", "MISSED_STEP",
               "NOT_TAKEN", "NOT_PLACED"}
EXPECT_VALUES = (None, "taken", "placed")


@dataclass
class Step:
    index: int                 # 0-based position in the list
    type: str                  # "pick" or "assemble"
    zone: str
    count: int = 1
    group: Optional[str] = None
    label: str = ""
    expect: Optional[str] = None   # "taken": object must be gone after the reach; "placed": must be there
    extra_ok: bool = False         # more reaches than `count` are fine (two hands, or a second try)

    @property
    def number(self) -> int:
        return self.index + 1


@dataclass
class Alert:
    code: str
    message: str
    t_ms: float
    step: Optional[int] = None     # 1-based step number
    zone: Optional[str] = None
    fixed: bool = False

    @property
    def is_error(self) -> bool:
        return self.code in ERROR_CODES

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CycleResult:
    model: str
    result: str                    # OK, NG, NG_FIXED
    start_ms: float
    end_ms: float
    errors: List[dict] = field(default_factory=list)
    steps: List[dict] = field(default_factory=list)


def steps_from_config(raw_steps: List[dict], zone_labels: Dict[str, str]) -> List[Step]:
    steps = []
    for i, s in enumerate(raw_steps):
        typ = s.get("type", "pick").lower()
        if typ not in ("pick", "assemble"):
            raise ValueError(f"Step {i + 1}: type must be 'pick' or 'assemble', got {typ!r}")
        zone = s["zone"]
        count = int(s.get("count", 1)) if typ == "pick" else 1
        if count < 1:
            raise ValueError(f"Step {i + 1}: count must be at least 1")
        expect = s.get("expect")
        name = zone_labels.get(zone, zone)
        label = s.get("label") or {"taken": f"Pick {name}", "placed": f"Put {name} back"}.get(expect, name)
        if expect not in EXPECT_VALUES:
            raise ValueError(f"Step {i + 1}: expect must be 'taken' or 'placed', got {expect!r}")
        if expect and typ != "pick":
            raise ValueError(f"Step {i + 1}: 'expect' only works on pick steps")
        steps.append(Step(i, typ, zone, count, s.get("group"), label, expect, bool(s.get("extra_ok", False))))
    return steps


class Verifier:
    def __init__(self, model: str, steps: List[Step], zone_labels: Optional[Dict[str, str]] = None):
        if not steps:
            raise ValueError(f"Model {model!r} has no steps")
        self.model = model
        self.steps = steps
        self.zone_labels = dict(zone_labels or {})
        self.windows: List[List[int]] = []
        for s in steps:
            prev = self.windows[-1][-1] if self.windows else None
            if prev is not None and s.group is not None and steps[prev].group == s.group:
                self.windows[-1].append(s.index)
            else:
                self.windows.append([s.index])
        self.active = False
        self.undo_ms = 2500          # a change that is reversed this soon is taken back (see on_pick)
        self._reset_state()

    # ------------------------------------------------------------------ state
    def _reset_state(self):
        self.w = 0
        self.counts = [0] * len(self.steps)
        self.over = [0] * len(self.steps)
        self.status = [PENDING] * len(self.steps)
        self.alerts: List[Alert] = []
        self.start_ms = 0.0
        self.done_ms = 0.0
        self.last_pick_step: Optional[int] = None   # index of the step the last pick was counted on
        self.obj_ok: List[Optional[bool]] = [None] * len(self.steps)   # object check result per step
        self._mark_window_active()

    def _mark_window_active(self):
        if self.w < len(self.windows):
            for i in self.windows[self.w]:
                if self.status[i] == PENDING:
                    self.status[i] = ACTIVE

    def start_cycle(self, t_ms: float):
        self._reset_state()
        self.active = True
        self.start_ms = t_ms

    # ---------------------------------------------------------------- helpers
    def _complete(self, i: int) -> bool:
        s = self.steps[i]
        if s.type == "pick":
            return self.counts[i] >= s.count
        return self.status[i] in (DONE, FIXED)

    def _window_complete(self, w: int) -> bool:
        return all(self._complete(i) for i in self.windows[w])

    @property
    def is_complete(self) -> bool:
        return self.active and self.w == len(self.windows) - 1 and self._window_complete(self.w)

    def expected_steps(self) -> List[Step]:
        if self.w >= len(self.windows):
            return []
        if self._window_complete(self.w):
            if self.w + 1 < len(self.windows):
                return [self.steps[i] for i in self.windows[self.w + 1]]
            return []
        return [self.steps[i] for i in self.windows[self.w] if not self._complete(i)]

    def expected_zones(self) -> List[str]:
        """Zones the operator should go to now (used for highlighting)."""
        return [s.zone for s in self.expected_steps()]

    def expected_text(self) -> str:
        """What the operator should do now, in the words of the steps themselves."""
        return " or ".join(dict.fromkeys(s.label for s in self.expected_steps())) or "nothing (all steps done)"

    def _alert(self, code, message, t_ms, step=None, zone=None) -> Alert:
        a = Alert(code, message, t_ms, step, zone)
        self.alerts.append(a)
        return a

    def _close_window(self, w: int, t_ms: float) -> List[Alert]:
        out = []
        for i in self.windows[w]:
            if self._complete(i):
                continue
            s = self.steps[i]
            if s.type == "pick" and self.counts[i] > 0:
                self.status[i] = SHORT
                out.append(self._alert("COUNT_SHORT",
                                       f"Step {s.number}: {s.label} needs {s.count}, got {self.counts[i]}",
                                       t_ms, s.number, s.zone))
            else:
                self.status[i] = MISSED
                own_words = s.label != self.zone_labels.get(s.zone, s.zone)
                what = "assembly" if s.type == "assemble" and not own_words else s.label
                out.append(self._alert("MISSED_STEP", f"Step {s.number} missed: {what}", t_ms, s.number, s.zone))
        return out

    def _advance_to(self, w_new: int, t_ms: float) -> List[Alert]:
        out = []
        while self.w < w_new:
            out += self._close_window(self.w, t_ms)
            self.w += 1
        self._mark_window_active()
        return out

    def _window_has(self, w: int, typ: str, zone: str, change: Optional[str] = None) -> bool:
        return 0 <= w < len(self.windows) and any(
            self.steps[i].type == typ and self.steps[i].zone == zone
            and (change is None or self.steps[i].expect in (None, change)) for i in self.windows[w])

    # ----------------------------------------------------------------- events
    def on_pick(self, zone: str, t_ms: float, change: Optional[str] = None) -> List[Alert]:
        """change: "taken" or "placed" when the camera saw the object itself go or come back (not just a hand)."""
        self.last_pick_step = None
        if not self.active:
            return []
        out: List[Alert] = []
        W = self.windows[self.w]
        cand = [i for i in W if self.steps[i].type == "pick" and self.steps[i].zone == zone
                and (change is None or self.steps[i].expect in (None, change))]
        open_c = [i for i in cand if self.counts[i] < self.steps[i].count]

        # 0. the object went back to where it was right after this step: undo the step, that is no mistake
        if change is not None and len(W) == 1:
            s, i = self.steps[W[0]], W[0]
            ahead = any(self._window_has(k, "pick", zone, change) for k in range(self.w + 1, min(self.w + 3, len(self.windows))))
            if (s.type == "pick" and s.zone == zone and s.expect not in (None, change) and self._complete(i)
                    and (not ahead or t_ms - self.done_ms < self.undo_ms)):
                self.counts[i], self.status[i], self.obj_ok[i] = 0, ACTIVE, None
                return out

        # 1. pick belongs to the current step(s)
        if open_c:
            i = open_c[0]
            self.counts[i] += 1
            self.status[i] = DONE if self._complete(i) else ACTIVE
            self.last_pick_step = i
            self.done_ms = t_ms
            return out

        # 2. pick belongs to the next pick step(s): move on and report anything left unfinished.
        #    Assembly-only steps in between may be skipped over (they are reported as MISSED_STEP).
        #    If the box is the one just finished, an extra reach is more likely than a skipped assembly.
        k = self.w + 1
        while not cand and k < len(self.windows) and not self._window_has(k, "pick", zone, change) and all(
                self.steps[i].type == "assemble" for i in self.windows[k]):
            k += 1
        if self._window_has(k, "pick", zone, change):
            out += self._advance_to(k, t_ms)
            return out + self.on_pick(zone, t_ms, change)

        # 3. extra pick from a box whose step is already full
        if cand:
            i = cand[0]
            s = self.steps[i]
            if s.extra_ok:
                self.last_pick_step = i      # check the object again after this reach
                return out
            self.over[i] += 1
            out.append(self._alert("COUNT_OVER",
                                   f"Step {s.number}: extra pick from {s.label} (needs {s.count})",
                                   t_ms, s.number, zone))
            return out

        # 4. late correction of an earlier short step
        for i, s in enumerate(self.steps):
            if self.status[i] == SHORT and s.type == "pick" and s.zone == zone:
                self.counts[i] += 1
                self.last_pick_step = i
                if self._complete(i):
                    self.status[i] = FIXED
                    for a in self.alerts:
                        if a.code == "COUNT_SHORT" and a.step == s.number:
                            a.fixed = True
                    out.append(self._alert("FIXED", f"Step {s.number} corrected: {s.label}", t_ms, s.number, zone))
                return out

        label = self._zone_label(zone)
        if change is not None:
            for i, s in enumerate(self.steps):      # a missed step is done after all, but too late
                if self.status[i] == MISSED and s.zone == zone and s.expect == change:
                    self.counts[i], self.status[i], self.last_pick_step = s.count, FIXED, i
                    return [self._alert("FIXED", f"Step {s.number} done late: {s.label}", t_ms, s.number, zone)]
            what = "taken" if change == "taken" else "put back"
            return [self._alert("OUT_OF_ORDER", f"{label} {what} at the wrong time. Next: {self.expected_text()}",
                                t_ms, None, zone)]
        # 5. box of a later step: wrong order
        if any(self._window_has(w, "pick", zone) for w in range(self.w + 2, len(self.windows))):
            out.append(self._alert("OUT_OF_ORDER", f"Wrong order: {label}. Next: {self.expected_text()}",
                                   t_ms, None, zone))
            return out

        # 6. box not needed now
        out.append(self._alert("WRONG_BOX", f"Wrong box: {label}. Next: {self.expected_text()}", t_ms, None, zone))
        return out

    def on_assemble(self, zone: str, t_ms: float) -> List[Alert]:
        """Hand stayed in an assembly area long enough."""
        if not self.active:
            return []
        for i in self.windows[self.w]:
            s = self.steps[i]
            if s.type == "assemble" and s.zone == zone and not self._complete(i):
                self.status[i] = DONE
                return []
        if self._window_has(self.w + 1, "assemble", zone):
            out = self._advance_to(self.w + 1, t_ms)
            return out + self.on_assemble(zone, t_ms)
        return []  # resting hands in the assembly area at other times is fine

    def object_check(self, step_index: int, ok: bool, t_ms: float) -> List[Alert]:
        """Result of the object check (done later by the camera) for a step that was counted."""
        s = self.steps[step_index]
        if ok and self.active and s.extra_ok and self.obj_ok[step_index] is False:   # second try worked
            self.obj_ok[step_index] = True
            for a in self.alerts:
                if a.code in ("NOT_TAKEN", "NOT_PLACED") and a.step == s.number:
                    a.fixed = True
            return [self._alert("FIXED", f"Step {s.number} corrected: {s.label}", t_ms, s.number, s.zone)]
        self.obj_ok[step_index] = ok if self.obj_ok[step_index] is not False else False
        if ok or not self.active:
            return []
        if s.expect == "taken":
            return [self._alert("NOT_TAKEN", f"Step {s.number} {s.label}: object still there - not taken",
                                t_ms, s.number, s.zone)]
        return [self._alert("NOT_PLACED", f"Step {s.number} {s.label}: object not there - not put back",
                            t_ms, s.number, s.zone)]

    def end_cycle(self, t_ms: float, close: bool = True) -> CycleResult:
        """close=False: the task was stopped at a mistake, so steps not reached yet are not reported as missed."""
        if self.active and close:
            self._advance_to(len(self.windows) - 1, t_ms)
            self._close_window(self.w, t_ms)
        self.active = False
        errors = [a for a in self.alerts if a.is_error]
        if not errors:
            result = "OK"
        elif all(a.fixed for a in errors):
            result = "NG_FIXED"
        else:
            result = "NG"
        steps = [{"step": s.number, "type": s.type, "zone": s.zone, "need": s.count,
                  "got": self.counts[i], "extra": self.over[i], "status": self.status[i],
                  "expect": s.expect, "object_ok": self.obj_ok[i]}
                 for i, s in enumerate(self.steps)]
        return CycleResult(self.model, result, self.start_ms, t_ms, [a.to_dict() for a in errors], steps)

    def _zone_label(self, zone: str) -> str:
        if zone in self.zone_labels:
            return self.zone_labels[zone]
        for s in self.steps:
            if s.zone == zone:
                return s.label
        return self.zone_labels.get(zone, zone)
