from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping

from ..ipc import put_latest


TOUCH_AREAS = (
    "cheek_left", "cheek_right", "head_left", "head_right", "head_top",
    "head_back_left", "head_back_right",
    "belly", "butt_left", "butt_right", "hand_left", "hand_right",
)
FORCE_TOUCH_AREAS = {"belly"}
SIMULATION_BACKEND = "ros2_simulation"
GPIO_BACKEND = "raspberry_pi_gpio"
COMBINED_BACKEND = "raspberry_pi_gpio_and_ros2_simulation"
DEFAULT_GPIO_AREAS = {
    5: "head_back_left", 6: "cheek_left", 12: "cheek_right",
    13: "cheek_left", 16: "head_back_right", 27: "cheek_right",
}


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
        raise ValueError("touch.force is only available for belly")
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


class GpioTouchInterpreter:
    """Debounce samples and keep the first active area selected until release."""

    def __init__(self, areas: Mapping[int, str], *, debounce_seconds: float = 0.04,
                 hold_seconds: float = 0.8):
        if not areas:
            raise ValueError("gpio_areas cannot be empty")
        if debounce_seconds < 0 or hold_seconds < 0:
            raise ValueError("GPIO debounce and hold times cannot be negative")
        unknown = set(areas.values()) - set(TOUCH_AREAS)
        if unknown:
            raise ValueError(f"unknown GPIO touch areas: {sorted(unknown)}")
        self.areas = dict(areas)
        self.debounce_seconds = debounce_seconds
        self.hold_seconds = hold_seconds
        self._raw = {pin: False for pin in areas}
        self._stable = dict(self._raw)
        self._changed_at = {pin: 0.0 for pin in areas}
        self._pressed_at: dict[int, float] = {}
        self._selected_pin: int | None = None

    def update(self, samples: Mapping[int, bool], now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        for pin in self.areas:
            raw = bool(samples.get(pin, False))
            if raw != self._raw[pin]:
                self._raw[pin] = raw
                self._changed_at[pin] = now
            if raw != self._stable[pin] and now - self._changed_at[pin] >= self.debounce_seconds:
                self._stable[pin] = raw
                if raw:
                    self._pressed_at[pin] = now
                else:
                    self._pressed_at.pop(pin, None)

        active = [pin for pin, pressed in self._stable.items() if pressed]
        if self._selected_pin not in active:
            self._selected_pin = min(active, key=lambda pin: self._pressed_at.get(pin, now)) if active else None

        state = neutral_state("ok")
        state["physical_state"]["body_posture"] = "static"
        state["meta"].update({"source": "raspberry_pi_gpio", "monotonic_at": now})
        pin = self._selected_pin
        if pin is not None:
            duration = max(0.0, now - self._pressed_at.get(pin, now))
            state["touch_state"].update({
                "touch_detected": True,
                "touch_type": "hold" if duration >= self.hold_seconds else "stroke",
                "touch_area": self.areas[pin],
                "duration_ms": int(round(duration * 1000)),
            })
            state["meta"].update({"gpio_bcm": pin, "active_gpio_bcm": active})
        return state


def gpio_areas_from_config(config: dict) -> dict[int, str]:
    configured = config.get("gpio_areas")
    if configured is None:
        return dict(DEFAULT_GPIO_AREAS)
    if not isinstance(configured, dict):
        raise ValueError("physical_input.gpio_areas must be a TOML table")
    areas = {int(pin): str(area) for pin, area in configured.items()}
    if len(areas) != len(configured) or any(pin < 0 for pin in areas):
        raise ValueError("physical_input.gpio_areas contains an invalid BCM pin")
    return areas


def combine_touch_states(gpio_state: dict, simulation_state: dict | None) -> dict:
    """Prefer a real GPIO touch, otherwise accept a fresh web-simulation touch."""
    gpio_touch = gpio_state.get("touch_state") or {}
    simulation_touch = (
        simulation_state.get("touch_state") if simulation_state is not None else {}
    ) or {}
    selected = (
        gpio_state
        if gpio_touch.get("touch_detected") or not simulation_touch.get("touch_detected")
        else simulation_state
    )
    result = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in selected.items()
    }
    result.setdefault("meta", {}).update({
        "source": (
            "raspberry_pi_gpio"
            if selected is gpio_state
            else "web_simulation"
        ),
        "input_mode": "gpio_and_web_simulation",
        "gpio_touch_detected": bool(gpio_touch.get("touch_detected")),
        "simulation_touch_detected": bool(
            simulation_touch.get("touch_detected")
        ),
    })
    return result


class RaspberryPiGpioInput:
    def __init__(self, config: dict):
        try:
            from gpiozero import DigitalInputDevice
        except ImportError as error:
            raise RuntimeError(
                "raspberry_pi_gpio backend needs gpiozero; install python3-gpiozero"
            ) from error
        self.areas = gpio_areas_from_config(config)
        active_low = bool(config.get("gpio_active_low", True))
        pull_up = bool(config.get("gpio_pull_up", active_low))
        if pull_up != active_low:
            raise ValueError("gpio_pull_up must match gpio_active_low")
        self.devices = {
            pin: DigitalInputDevice(pin, pull_up=pull_up, bounce_time=None)
            for pin in self.areas
        }
        self.interpreter = GpioTouchInterpreter(
            self.areas,
            debounce_seconds=float(config.get("gpio_debounce_seconds", 0.04)),
            hold_seconds=float(config.get("gpio_hold_seconds", 0.8)),
        )

    def read(self, now: float | None = None) -> dict:
        return self.interpreter.update(
            {pin: device.is_active for pin, device in self.devices.items()}, now
        )

    def close(self) -> None:
        for device in self.devices.values():
            device.close()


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
    if backend == GPIO_BACKEND and config["enabled"]:
        period = 1.0 / float(config["publish_fps"])
        source = RaspberryPiGpioInput(config)
        try:
            while not stop_event.is_set():
                started = time.monotonic()
                put_latest(output_queue, source.read(started))
                stop_event.wait(max(0.0, period - (time.monotonic() - started)))
        finally:
            source.close()
        return
    if backend == COMBINED_BACKEND and config["enabled"]:
        period = 1.0 / float(config["publish_fps"])
        ttl = float(config["input_ttl_seconds"])
        gpio_source = RaspberryPiGpioInput(config)
        simulation_source = Ros2SimulationInput(config)
        try:
            while not stop_event.is_set():
                started = time.monotonic()
                simulation_source.spin()
                simulation_state = simulation_source.latest
                age = (
                    started - float(
                        simulation_state.get("meta", {}).get(
                            "monotonic_at", started
                        )
                    )
                    if simulation_state is not None
                    else None
                )
                if age is None or age > ttl:
                    simulation_state = None
                put_latest(
                    output_queue,
                    combine_touch_states(gpio_source.read(started), simulation_state),
                )
                stop_event.wait(max(0.0, period - (time.monotonic() - started)))
        finally:
            simulation_source.close()
            gpio_source.close()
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
