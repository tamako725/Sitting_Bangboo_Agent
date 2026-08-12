from __future__ import annotations

import time

from .adapters.remote_vision import RemoteVisionInput
from .ipc import drain_latest, put_latest
from .state_io import ChangeAwareWriter


def _line_view(value: dict | None, ttl: float, now: float) -> dict:
    if not value:
        return {"available": False, "stale": True, "age_seconds": None, "data": None}
    meta = value.get("meta", {})
    captured = meta.get("monotonic_at")
    age = max(0.0, now - float(captured)) if captured is not None else float("inf")
    status = meta.get("status")
    stale = age > ttl or status in {
        "remote_unavailable", "remote_invalid", "remote_stale",
    }
    return {"available": status == "ok" and not stale,
            "stale": stale, "age_seconds": round(age, 3), "data": value}


def coordinator_worker(config: dict, camera_queue, audio_queue, physical_queue,
                       decision_queue, stop_event) -> None:
    """Collect B/C/D only. This module neither imports rules nor writes decisions."""
    runtime = config["paths"]["runtime"]
    writer = ChangeAwareWriter(f"{runtime}/perception_snapshot.json",
                               config["coordinator"]["snapshot_heartbeat_seconds"])
    remote_input = (
        RemoteVisionInput(config["remote_vision_input"])
        if config.get("remote_vision_input", {}).get("enabled", False)
        else None
    )
    latest = {"camera": None, "audio": None, "physical": None}
    period = 1.0 / float(config["coordinator"]["publish_fps"])
    sequence = 0
    next_file_write = 0.0
    while not stop_event.is_set():
        started = time.monotonic()
        latest["camera"] = (
            remote_input.read(started)
            if remote_input is not None
            else drain_latest(camera_queue, latest["camera"])
        )
        latest["audio"] = drain_latest(audio_queue, latest["audio"])
        latest["physical"] = drain_latest(physical_queue, latest["physical"])
        lines = {
            "B": _line_view(latest["camera"], config["coordinator"]["camera_ttl_seconds"], started),
            "C": _line_view(latest["audio"], config["coordinator"]["audio_ttl_seconds"], started),
            "D": _line_view(latest["physical"], config["coordinator"]["physical_ttl_seconds"], started),
        }
        sequence += 1
        snapshot = {
            "schema_version": 1, "sequence": sequence, "captured_at": time.time(),
            "monotonic_at": started, "lines": lines,
            "health": {name: {key: line[key] for key in ("available", "stale", "age_seconds")}
                       for name, line in lines.items()},
        }
        if started >= next_file_write:
            writer.write(snapshot, started)
            next_file_write = started + 0.2
        put_latest(decision_queue, snapshot)
        stop_event.wait(max(0.0, period - (time.monotonic() - started)))
