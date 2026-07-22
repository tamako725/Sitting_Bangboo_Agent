from __future__ import annotations

import json
import math
import time

from ..ipc import put_latest


TOUCH_AREAS = (
    "head_front", "cheek_left", "cheek_right", "head_top", "head_back",
    "belly", "butt_left", "butt_right", "hand_left", "hand_right",
)
FORCE_TOUCH_AREAS = {"head_top", "head_back", "belly"}
SIMULATION_BACKEND = "ros2_simulation"


def neutral_state(status: str = "disabled", error: str | None = None) -> dict:
    return {
        "touch_state": {"touch_detected": False, "touch_type": "none",
                        "touch_area": "none", "duration_ms": 0,
                        "force": 0.0, "force_supported": False},
        "physical_state": {"being_moved": False, "shake_detected": False,
                           "body_posture": "unknown", "fall_detected": False,
                           "physical_state": "neutral", "shake_trigger_count": 0,
                           "shake_intensity_active": 0.0,
                           "imu_six_axis": [0.0] * 6},
        "safety_state": {"is_triggered": False},
        "meta": {"line": "D", "status": status, "error": error,
                 "captured_at": time.time(), "monotonic_at": time.monotonic()},
    }


def simulation_payload_to_state(payload: dict, *, captured_at: float | None = None,
                                monotonic_at: float | None = None) -> dict:
    """Validate a web-simulation packet and convert it to the stable D-line contract."""
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("simulation physical packet needs schema_version=1")
    touch = payload.get("touch")
    if not isinstance(touch, dict) or not isinstance(touch.get("detected"), bool):
        raise ValueError("touch.detected must be a boolean")
    detected = touch["detected"]
    area = touch.get("area", "none")
    if detected and area not in TOUCH_AREAS:
        raise ValueError(f"touch.area must be one of {TOUCH_AREAS}")
    if not detected:
        area = "none"
    duration_ms = int(touch.get("duration_ms", 0))
    if duration_ms < 0:
        raise ValueError("touch.duration_ms cannot be negative")
    force = float(touch.get("force", 0.0))
    if not math.isfinite(force) or force < 0.0 or force > 1.0:
        raise ValueError("touch.force must be between 0 and 1")
    force_supported = detected and area in FORCE_TOUCH_AREAS
    if force and not force_supported:
        raise ValueError("touch.force is only available for head_top, head_back and belly")
    imu = payload.get("imu", [0.0] * 6)
    if not isinstance(imu, list) or len(imu) != 6:
        raise ValueError("imu must contain six numbers")
    imu = [float(value) for value in imu]
    if not all(math.isfinite(value) for value in imu):
        raise ValueError("imu contains a non-finite value")
    if any(abs(value) > 1e-9 for value in imu):
        raise ValueError("web simulation IMU must remain at 0 0 0 0 0 0")

    state = neutral_state("ok")
    state["touch_state"] = {
        "touch_detected": detected,
        "touch_type": str(touch.get("type", "stroke")) if detected else "none",
        "touch_area": area,
        "duration_ms": duration_ms if detected else 0,
        "force": force if force_supported else 0.0,
        "force_supported": force_supported,
    }
    state["physical_state"]["body_posture"] = "static"
    state["physical_state"]["imu_six_axis"] = imu
    state["meta"].update({
        "source": "web_simulation",
        "sequence": int(payload.get("sequence", 0)),
        "captured_at": time.time() if captured_at is None else captured_at,
        "monotonic_at": time.monotonic() if monotonic_at is None else monotonic_at,
    })
    return state


class Ros2SimulationInput:
    def __init__(self, config: dict):
        import rclpy
        from rclpy.node import Node
        from rclpy.signals import SignalHandlerOptions
        from std_msgs.msg import String

        self.rclpy = rclpy
        self.latest: dict | None = None
        self.error: str | None = "waiting for web simulation input"
        rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        self.node = Node("bangboo_agent_simulated_physical_input")
        self.node.create_subscription(String, config["simulation_topic"], self._receive, 10)

    def _receive(self, message) -> None:
        try:
            self.latest = simulation_payload_to_state(json.loads(message.data))
            self.error = None
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            self.latest = None
            self.error = f"{type(error).__name__}: {error}"

    def spin(self) -> None:
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def close(self) -> None:
        self.node.destroy_node()
        if self.rclpy.ok(context=self.node.context):
            self.rclpy.shutdown(context=self.node.context)


def physical_worker(config: dict, output_queue, stop_event) -> None:
    backend = config["backend"]
    if backend == "disabled":
        if config["enabled"]:
            raise RuntimeError("disabled D line cannot be enabled")
        period = 1.0 / float(config["publish_fps"])
        while not stop_event.is_set():
            put_latest(output_queue, neutral_state())
            stop_event.wait(period)
        return
    if backend != SIMULATION_BACKEND or not config["enabled"]:
        raise RuntimeError(f"unsupported D-line configuration: enabled={config['enabled']} backend={backend}")

    period = 1.0 / float(config["publish_fps"])
    ttl = float(config["input_ttl_seconds"])
    source = Ros2SimulationInput(config)
    try:
        while not stop_event.is_set():
            started = time.monotonic()
            source.spin()
            state = source.latest
            age = started - float(state.get("meta", {}).get("monotonic_at", started)) if state else None
            if state is None or age is None or age > ttl:
                detail = source.error or f"simulation input stale for {age:.3f}s"
                put_latest(output_queue, neutral_state("reconnecting", detail))
            else:
                put_latest(output_queue, state)
            stop_event.wait(max(0.0, period - (time.monotonic() - started)))
    finally:
        source.close()
