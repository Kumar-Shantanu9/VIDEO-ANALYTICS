"""Turns hand positions (one point per hand, every frame) into PICK and ASSEMBLE events.

For each hand:
    OUTSIDE --point enters a zone--> ENTERING (remember enter time)
    ENTERING --still inside after min_dwell_ms--> INSIDE (confirmed)
    ENTERING --leaves before min_dwell_ms--> OUTSIDE          (hand only passed over the box: no pick)
    INSIDE --outside for exit_frames frames in a row--> emit PICK(box) and go OUTSIDE
    INSIDE an "area" zone for its dwell_ms --> emit ASSEMBLE(area) once per visit

exit_frames stops one missed detection from splitting one reach into two picks.
A hand that disappears (not detected) counts as "outside".
Two hands in the same box at the same time are one pick: a hand's PICK is dropped when another hand
already gave a PICK in that box and was still in the box while this hand was there.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .zones import ZoneSet

Point = Tuple[float, float]


@dataclass
class Event:
    type: str            # "PICK" or "ASSEMBLE"
    zone: str
    hand: str
    t_enter_ms: float
    t_ms: float          # time the event happened (exit for PICK, dwell reached for ASSEMBLE)


@dataclass
class _HandState:
    zone: Optional[str] = None
    enter_ms: float = 0.0
    confirmed: bool = False
    outside: int = 0
    area_fired: bool = False
    picked: bool = False       # hold mode: this visit already gave its PICK


class PickDetector:
    def __init__(self, min_dwell_ms: float = 200, exit_frames: int = 4, padding_px: float = 10,
                 hold_ms: float = None):
        """hold_ms: when set, a PICK happens as soon as a hand has stayed this long in a box (once per visit),
        not when the hand leaves. A shorter visit is no pick."""
        self.min_dwell_ms = min_dwell_ms
        self.hold_ms = hold_ms
        self.exit_frames = max(1, int(exit_frames))
        self.padding_px = padding_px
        self.hands: Dict[str, _HandState] = {}
        # box -> [hand, still inside, time it left] of the last PICK there (two hands at once = one pick)
        self._last_pick: Dict[str, list] = {}

    def reset(self):
        self.hands.clear()
        self._last_pick.clear()

    def _pick(self, events, zone, hid, st, t_ms):
        last = self._last_pick.get(zone)
        if last and last[0] != hid and (last[1] or st.enter_ms <= last[2]):
            return                              # the other hand is (was) in this box too: same pick
        self._last_pick[zone] = [hid, True, t_ms]
        events.append(Event("PICK", zone, hid, st.enter_ms, t_ms))

    def _left(self, zone, hid, t_ms):
        last = self._last_pick.get(zone)
        if last and last[0] == hid and last[1]:
            last[1], last[2] = False, t_ms

    def update(self, points: Dict[str, Optional[Point]], zones: ZoneSet, t_ms: float) -> List[Event]:
        events: List[Event] = []
        for hid in set(self.hands) | set(points):
            st = self.hands.setdefault(hid, _HandState())
            z = zones.zone_at(points.get(hid), self.padding_px)
            zid = z.id if z else None

            if st.zone is None:
                if zid:
                    self._enter(st, zid, t_ms)
                continue

            if zid == st.zone:
                st.outside = 0
                if not st.confirmed and t_ms - st.enter_ms >= self.min_dwell_ms:
                    st.confirmed = True
                cur = zones.by_id.get(st.zone)
                if (cur and cur.type == "area" and st.confirmed and not st.area_fired
                        and t_ms - st.enter_ms >= cur.dwell_ms):
                    st.area_fired = True
                    events.append(Event("ASSEMBLE", st.zone, hid, st.enter_ms, t_ms))
                if (self.hold_ms and cur and cur.type == "box" and not st.picked
                        and t_ms - st.enter_ms >= self.hold_ms):
                    st.picked = True
                    self._pick(events, st.zone, hid, st, t_ms)
                continue

            cur = zones.by_id.get(st.zone)
            if (cur and z and cur.type == "area" and z.type == "box"
                    and cur.contains(points[hid], self.padding_px)):
                self._left(st.zone, hid, t_ms)
                self._enter(st, zid, t_ms)      # box inside an area: the reach starts at once
                continue

            st.outside += 1
            if st.outside >= self.exit_frames:
                if st.confirmed and cur and cur.type == "box" and not self.hold_ms:
                    self._pick(events, st.zone, hid, st, t_ms)
                self._left(st.zone, hid, t_ms)
                st.zone, st.confirmed, st.outside, st.area_fired, st.picked = None, False, 0, False, False
                if zid:
                    self._enter(st, zid, t_ms)

        # forget hands that are gone and idle
        for hid in [h for h, s in self.hands.items() if s.zone is None and h not in points]:
            del self.hands[hid]
        return events

    @staticmethod
    def _enter(st: _HandState, zid: str, t_ms: float):
        st.zone, st.enter_ms, st.confirmed, st.outside, st.area_fired, st.picked = zid, t_ms, False, 0, False, False

    def hand_zones(self) -> Dict[str, Tuple[Optional[str], bool]]:
        """For the screen: which zone each hand is in, and whether it is confirmed."""
        return {h: (s.zone, s.confirmed) for h, s in self.hands.items()}
