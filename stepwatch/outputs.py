"""Where results go: CSV log files, optional MQTT, and the beep."""
from __future__ import annotations

import csv
import json
import os
import sys
import threading
import time
import uuid
from datetime import datetime
from typing import Optional

EVENT_SCHEMA_VERSION = 1


def now_iso() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


class CsvLog:
    def __init__(self, folder: str = "logs"):
        os.makedirs(folder, exist_ok=True)
        day = datetime.now().strftime("%Y%m%d")
        self.events_path = os.path.join(folder, f"events_{day}.csv")
        self.cycles_path = os.path.join(folder, f"cycles_{day}.csv")
        self._ensure(self.events_path, ["time", "kind", "model", "code_or_type", "zone", "hand", "step", "message"])
        self._ensure(self.cycles_path, ["time", "model", "result", "duration_s", "errors"])

    @staticmethod
    def _ensure(path, header):
        if not os.path.exists(path):
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(header)

    def _row(self, path, row):
        with open(path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

    def event(self, model, ev):
        self._row(self.events_path, [now_iso(), "event", model, ev.type, ev.zone, ev.hand, "",
                                     f"{ev.t_ms - ev.t_enter_ms:.0f} ms in zone"])

    def alert(self, model, a):
        self._row(self.events_path, [now_iso(), "alert", model, a.code, a.zone or "", "", a.step or "", a.message])

    def note(self, model, message):
        self._row(self.events_path, [now_iso(), "note", model, "", "", "", "", message])

    def cycle(self, res):
        errs = "; ".join(f"{e['code']}{' (fixed)' if e['fixed'] else ''}: {e['message']}" for e in res.errors)
        self._row(self.cycles_path, [now_iso(), res.model, res.result, f"{(res.end_ms - res.start_ms) / 1000:.1f}", errs])


class Mqtt:
    """Optional. Sends the versioned JSON messages to an MQTT broker (needs: pip install paho-mqtt)."""

    def __init__(self, cfg: dict, device_id: str):
        self.device_id = device_id
        self.client = None
        if not cfg.get("enabled"):
            return
        try:
            import paho.mqtt.client as mqtt
        except ImportError:
            print("[mqtt] paho-mqtt not installed; MQTT disabled. pip install paho-mqtt")
            return
        try:
            self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2) if hasattr(mqtt, "CallbackAPIVersion") \
                else mqtt.Client()
            if cfg.get("username"):
                self.client.username_pw_set(cfg["username"], cfg.get("password"))
            self.client.connect(cfg.get("host", "localhost"), int(cfg.get("port", 1883)), 30)
            self.client.loop_start()
            print(f"[mqtt] connected to {cfg.get('host')}:{cfg.get('port')}")
        except Exception as e:  # keep running without MQTT
            print(f"[mqtt] could not connect ({e}); MQTT disabled")
            self.client = None

    def _send(self, topic, payload):
        if self.client:
            self.client.publish(topic, json.dumps(payload), qos=1)

    def event(self, model, ev):
        self._send(f"{self.device_id}/vision/v1/events", {
            "v": EVENT_SCHEMA_VERSION, "eventId": str(uuid.uuid4()), "deviceId": self.device_id,
            "type": ev.type, "zone": ev.zone, "hand": ev.hand, "model": model,
            "tEnterMs": round(ev.t_enter_ms), "tMs": round(ev.t_ms), "time": now_iso()})

    def alert(self, model, a):
        self._send(f"{self.device_id}/vision/v1/alerts", {
            "v": EVENT_SCHEMA_VERSION, "eventId": str(uuid.uuid4()), "deviceId": self.device_id,
            "model": model, "code": a.code, "step": a.step, "zone": a.zone, "message": a.message,
            "time": now_iso()})

    def cycle(self, res):
        self._send(f"{self.device_id}/activity", {
            "v": EVENT_SCHEMA_VERSION, "eventId": str(uuid.uuid4()), "deviceId": self.device_id,
            "type": "CYCLE_RESULT", "model": res.model, "result": res.result,
            "durationMs": round(res.end_ms - res.start_ms), "errors": res.errors, "steps": res.steps,
            "time": now_iso()})

    def close(self):
        if self.client:
            self.client.loop_stop()
            self.client.disconnect()


_last_beep = 0.0


def beep(freq: int = 1200, ms: int = 300):
    """Non-blocking beep. At most one every 0.5 s."""
    global _last_beep
    if time.time() - _last_beep < 0.5:
        return
    _last_beep = time.time()

    def _run():
        if sys.platform.startswith("win"):
            import winsound
            winsound.Beep(freq, ms)
        else:
            sys.stdout.write("\a")
            sys.stdout.flush()
    threading.Thread(target=_run, daemon=True).start()
