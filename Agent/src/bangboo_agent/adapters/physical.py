from __future__ import annotations

import time

from ..ipc import put_latest


def neutral_state(status: str = "disabled") -> dict:
    return {
        "touch_state": {"touch_detected": False, "touch_type": "none",
                        "touch_area": "none", "duration_ms": 0},
        "physical_state": {"being_moved": False, "shake_detected": False,
                           "body_posture": "unknown", "fall_detected": False,
                           "physical_state": "neutral", "shake_trigger_count": 0,
                           "shake_intensity_active": 0.0},
        "safety_state": {"is_triggered": False},
        "meta": {"line": "D", "status": status, "error": None,
                 "captured_at": time.time(), "monotonic_at": time.monotonic()},
    }


def physical_worker(config: dict, output_queue, stop_event) -> None:
    if config["enabled"] or config["backend"] != "disabled":
        raise RuntimeError("D line is reserved but disabled; add a new adapter before enabling it")
    period = 1.0 / float(config["publish_fps"])
    while not stop_event.is_set():
        put_latest(output_queue, neutral_state())
        stop_event.wait(period)

