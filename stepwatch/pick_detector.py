"""Turns hand positions (one point per hand, every frame) into PICK and ASSEMBLE events.

For each hand:
    OUTSIDE --point enters a zone--> ENTERING (remember enter time)
    ENTERING --still inside after min_dwell_ms--> INSIDE (confirmed)
    ENTERING --leaves before min_dwell_ms--> OUTSIDE          (hand only passed over the box: no pick)
    INSIDE --outside for exit_frames frames in a row--> emit PICK(box) and go OUTSIDE
    INSIDE an "area" zone for its dwell_ms --> emit ASSEMBLE(area) once per visit

exit_frames stops one missed detection from splitting one reach into two picks.
A hand that disappears (not detected) counts as "outside".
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


class PickDetector:
    def __init__(self, min_dwell_ms: float = 200, exit_frames: int = 4, padding_px: float = 10):
        self.min_dwell_ms = min_dwell_ms
        self.exit_frames = max(1, int(exit_frames))
        self.padding_px = padding_px
        self.hands: Dict[str, _HandState] = {}

    def reset(self):
        self.hands.clear()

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
                continue

            cur = zones.by_id.get(st.zone)
            if (cur and z and cur.type == "area" and z.type == "box"
                    and cur.contains(points[hid], self.padding_px)):
                self._enter(st, zid, t_ms)      # box inside an area: the reach starts at once
                continue

            st.outside += 1
            if st.outside >= self.exit_frames:
                if st.confirmed and cur and cur.type == "box":
                    events.append(Event("PICK", st.zone, hid, st.enter_ms, t_ms))
                st.zone, st.confirmed, st.outside, st.area_fired = None, False, 0, False
                if zid:
                    self._enter(st, zid, t_ms)

        # forget hands that are gone and idle
        for hid in [h for h, s in self.hands.items() if s.zone is None and h not in points]:
            del self.hands[hid]
        return events

    @staticmethod
    def _enter(st: _HandState, zid: str, t_ms: float):
        st.zone, st.enter_ms, st.confirmed, st.outside, st.area_fired = zid, t_ms, False, 0, False

    def hand_zones(self) -> Dict[str, Tuple[Optional[str], bool]]:
        """For the screen: which zone each hand is in, and whether it is confirmed."""
        return {h: (s.zone, s.confirmed) for h, s in self.hands.items()}
