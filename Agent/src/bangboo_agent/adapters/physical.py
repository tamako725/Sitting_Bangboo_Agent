from __future__ import annotations

import json
import math
import time
from collections import deque
from collections.abc import Mapping

from ..ipc import drain_latest, put_latest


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


class NeckTrackingErrorDetector:
    """Detect repeated external pitch shaking from a fixed rolling window."""

    ERROR_AXIS = "pitch"

    def __init__(self, config: Mapping[str, object] | None = None):
        config = config or {}
        self.enabled = bool(config.get("enabled", False))
        self.enter_degrees = float(config.get("enter_degrees", 4.0))
        self.exit_degrees = float(config.get("exit_degrees", 3.0))
        self.window_seconds = float(config.get("window_seconds", 1.0))
        self.activation_seconds = float(config.get("activation_seconds", 0.4))
        self.minimum_direction_reversals = int(
            config.get("minimum_direction_reversals", 2)
        )
        self.reversal_excursion_degrees = float(
            config.get("reversal_excursion_degrees", 1.0)
        )
        self.feedback_ttl_seconds = float(
            config.get("feedback_ttl_seconds", 0.2)
        )
        if not math.isfinite(self.enter_degrees) or self.enter_degrees <= 0.0:
            raise ValueError("neck tracking error enter_degrees must be positive")
        if (
            not math.isfinite(self.exit_degrees)
            or self.exit_degrees < 0.0
            or self.exit_degrees >= self.enter_degrees
        ):
            raise ValueError(
                "neck tracking error exit_degrees must be non-negative and below enter_degrees"
            )
        if (
            not math.isfinite(self.feedback_ttl_seconds)
            or self.feedback_ttl_seconds <= 0.0
        ):
            raise ValueError("neck tracking error feedback_ttl_seconds must be positive")
        if not math.isfinite(self.activation_seconds) or self.activation_seconds <= 0.0:
            raise ValueError("neck tracking error activation_seconds must be positive")
        if not math.isfinite(self.window_seconds) or self.window_seconds <= 0.0:
            raise ValueError("neck tracking error window_seconds must be positive")
        if self.minimum_direction_reversals < 1:
            raise ValueError(
                "neck tracking error minimum_direction_reversals must be positive"
            )
        if (
            not math.isfinite(self.reversal_excursion_degrees)
            or self.reversal_excursion_degrees <= 0.0
        ):
            raise ValueError(
                "neck tracking error reversal_excursion_degrees must be positive"
            )
        self.active = False
        self.trigger_count = 0
        self._condition_since: float | None = None
        self._sampling_started_at: float | None = None
        self._error_samples: deque[tuple[float, float]] = deque()

    def _reset_detection(self) -> None:
        self.active = False
        self._condition_since = None
        self._sampling_started_at = None
        self._error_samples.clear()

    def _append_error_sample(self, now: float, error_degrees: float) -> None:
        if self._sampling_started_at is None:
            self._sampling_started_at = now
        self._error_samples.append((now, error_degrees))
        cutoff = now - self.window_seconds
        # Retain one sample immediately before the rolling-window boundary so
        # its value can cover the first partial interval in the time average.
        while (
            len(self._error_samples) >= 2
            and self._error_samples[1][0] <= cutoff
        ):
            self._error_samples.popleft()

    def _window_metrics(self, now: float) -> tuple[float, float, int]:
        if not self._error_samples or self._sampling_started_at is None:
            return 0.0, 0.0, 0
        coverage = min(
            self.window_seconds,
            max(0.0, now - self._sampling_started_at),
        )
        if coverage <= 0.0:
            return abs(self._error_samples[-1][1]), 0.0, 0
        window_start = now - coverage

        samples = tuple(self._error_samples)
        previous_value = samples[0][1]
        previous_time = window_start
        total = 0.0
        window_values = [previous_value]
        for sample_time, sample_value in samples:
            if sample_time <= window_start:
                previous_value = sample_value
                window_values[0] = sample_value
                continue
            segment_end = min(sample_time, now)
            if segment_end > previous_time:
                total += abs(previous_value) * (segment_end - previous_time)
                previous_time = segment_end
            previous_value = sample_value
            window_values.append(sample_value)
            if sample_time >= now:
                break
        if now > previous_time:
            total += abs(previous_value) * (now - previous_time)
        return total / coverage, coverage, self._direction_reversals(window_values)

    def _direction_reversals(self, values: list[float]) -> int:
        """Count meaningful pitch-error trend reversals without noise chatter."""
        if len(values) < 3:
            return 0
        excursion = self.reversal_excursion_degrees
        anchor = extreme = values[0]
        direction = 0
        reversals = 0
        for value in values[1:]:
            if direction == 0:
                if value - anchor >= excursion:
                    direction = 1
                    extreme = value
                elif anchor - value >= excursion:
                    direction = -1
                    extreme = value
            elif direction > 0:
                if value > extreme:
                    extreme = value
                elif extreme - value >= excursion:
                    reversals += 1
                    direction = -1
                    extreme = value
            else:
                if value < extreme:
                    extreme = value
                elif value - extreme >= excursion:
                    reversals += 1
                    direction = 1
                    extreme = value
        return reversals

    def update(
        self,
        target_position: Mapping[str, object] | None,
        actual_position: Mapping[str, object] | None,
        *,
        actual_monotonic_at: float | None,
        motor_state_normal: bool | None = None,
        now: float | None = None,
    ) -> dict:
        now = time.monotonic() if now is None else float(now)
        unavailable = {
            "valid": False,
            "active": False,
            "shake_intensity_active": 0.0,
            "shake_trigger_count": self.trigger_count,
            "motor_state_normal": bool(motor_state_normal),
            "status": "disabled" if not self.enabled else "feedback_unavailable",
            "monotonic_at": now,
        }
        if not self.enabled or target_position is None or actual_position is None:
            self._reset_detection()
            return unavailable
        if motor_state_normal is False:
            self._reset_detection()
            return {**unavailable, "status": "motor_state_abnormal"}
        try:
            target_pitch = float(target_position[self.ERROR_AXIS])
            actual_pitch = float(actual_position[self.ERROR_AXIS])
            feedback_at = float(actual_monotonic_at)
        except (KeyError, TypeError, ValueError, OverflowError):
            self._reset_detection()
            return {**unavailable, "status": "invalid_feedback"}
        values = (target_pitch, actual_pitch, feedback_at, now)
        if not all(math.isfinite(value) for value in values):
            self._reset_detection()
            return {**unavailable, "status": "invalid_feedback"}
        feedback_age = max(0.0, now - feedback_at)
        if feedback_age > self.feedback_ttl_seconds:
            self._reset_detection()
            return {
                **unavailable,
                "status": "feedback_stale",
                "feedback_age_seconds": round(feedback_age, 6),
            }

        pitch_error_degrees = math.degrees(actual_pitch - target_pitch)
        absolute_pitch_error_degrees = abs(pitch_error_degrees)
        was_active = self.active
        self._append_error_sample(now, pitch_error_degrees)
        (
            average_pitch_error_degrees,
            average_window_coverage_seconds,
            direction_reversal_count,
        ) = self._window_metrics(now)
        window_ready = (
            average_window_coverage_seconds >= self.window_seconds - 1e-9
        )
        reversal_condition_met = (
            direction_reversal_count >= self.minimum_direction_reversals
        )
        entry_condition_met = (
            window_ready
            and average_pitch_error_degrees >= self.enter_degrees
            and reversal_condition_met
        )

        if self.active:
            if (
                not window_ready
                or average_pitch_error_degrees < self.exit_degrees
                or not reversal_condition_met
            ):
                self.active = False
                self._condition_since = None
        elif entry_condition_met:
            if self._condition_since is None:
                self._condition_since = now
            if (
                now - self._condition_since
                >= self.activation_seconds - 1e-9
            ):
                self.active = True
        else:
            self._condition_since = None
        if self.active and not was_active:
            self.trigger_count += 1
        activation_elapsed = (
            max(0.0, now - self._condition_since)
            if self._condition_since is not None else 0.0
        )
        status = (
            "intense_shaking" if self.active
            else "pending_intense_shaking" if entry_condition_met
            else "tracking"
        )
        return {
            "valid": True,
            "active": self.active,
            "shake_intensity_active": 1.0 if self.active else 0.0,
            "shake_trigger_count": self.trigger_count,
            "status": status,
            "target_position_degrees": {
                self.ERROR_AXIS: round(math.degrees(target_pitch), 6)
            },
            "actual_position_degrees": {
                self.ERROR_AXIS: round(math.degrees(actual_pitch), 6)
            },
            "error_degrees": {
                self.ERROR_AXIS: round(pitch_error_degrees, 6)
            },
            "absolute_pitch_error_degrees": round(
                absolute_pitch_error_degrees, 6
            ),
            "average_pitch_error_degrees": round(
                average_pitch_error_degrees, 6
            ),
            "average_window_coverage_seconds": round(
                average_window_coverage_seconds, 6
            ),
            "window_ready": window_ready,
            "direction_reversal_count": direction_reversal_count,
            "reversal_condition_met": reversal_condition_met,
            "entry_condition_met": entry_condition_met,
            "motor_state_normal": True if motor_state_normal is None else bool(
                motor_state_normal
            ),
            "error_axis": self.ERROR_AXIS,
            "enter_degrees": self.enter_degrees,
            "exit_degrees": self.exit_degrees,
            "window_seconds": self.window_seconds,
            "activation_seconds": self.activation_seconds,
            "minimum_direction_reversals": self.minimum_direction_reversals,
            "reversal_excursion_degrees": self.reversal_excursion_degrees,
            "activation_elapsed_seconds": round(activation_elapsed, 6),
            "feedback_age_seconds": round(feedback_age, 6),
            "feedback_monotonic_at": feedback_at,
            "monotonic_at": now,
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
                           "neck_tracking_error": {
                               "valid": False, "active": False,
                               "status": "feedback_unavailable",
                           },
                           "imu_six_axis": [0.0] * 6},
        "safety_state": {"is_triggered": False},
        "meta": {"line": "D", "status": status, "error": error,
                 "captured_at": time.time(), "monotonic_at": time.monotonic()},
    }


def merge_neck_tracking_feedback(
    state: dict,
    feedback: dict | None,
    *,
    now: float | None = None,
    ttl_seconds: float = 0.2,
) -> dict:
    """Overlay fresh neck tracking-error evidence onto the stable D-line state."""
    now = time.monotonic() if now is None else float(now)
    result = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in state.items()
    }
    physical = result.setdefault("physical_state", {})
    diagnostic = dict(feedback or {})
    try:
        age = max(0.0, now - float(diagnostic.get("monotonic_at")))
    except (TypeError, ValueError, OverflowError):
        age = float("inf")
    fresh = bool(diagnostic.get("valid")) and age <= float(ttl_seconds)
    if not fresh:
        status = diagnostic.get("status", "feedback_unavailable")
        if diagnostic.get("valid") and age > float(ttl_seconds):
            status = "feedback_stale"
        diagnostic.update({
            "valid": False,
            "active": False,
            "shake_intensity_active": 0.0,
            "status": status,
        })
    active = bool(diagnostic.get("active")) if fresh else False
    physical.update({
        "shake_detected": active,
        "shake_intensity_active": 1.0 if active else 0.0,
        "shake_trigger_count": int(diagnostic.get("shake_trigger_count", 0)),
        "neck_tracking_error": diagnostic,
    })
    meta = result.setdefault("meta", {})
    meta["neck_tracking_error_available"] = fresh
    if fresh:
        original_source = meta.get("source")
        meta.update({
            "status": "ok",
            "source": (
                "body_head_tracking"
                if original_source in (None, "disabled")
                else f"{original_source}+body_head_tracking"
            ),
            "monotonic_at": now,
            "captured_at": time.time(),
        })
    return result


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


def physical_worker(config: dict, output_queue, neck_feedback_queue, stop_event) -> None:
    backend = config["backend"]
    neck_config = config.get("neck_tracking_error", {})
    neck_enabled = bool(neck_config.get("enabled", False))
    neck_ttl = float(neck_config.get("feedback_ttl_seconds", 0.2))
    publish_fps = float(config["publish_fps"])
    if neck_enabled:
        publish_fps = max(
            publish_fps, float(neck_config.get("publish_fps", 20.0))
        )
    latest_neck_feedback = None

    def with_neck_feedback(state: dict, now: float) -> dict:
        nonlocal latest_neck_feedback
        latest_neck_feedback = drain_latest(
            neck_feedback_queue, latest_neck_feedback
        )
        return merge_neck_tracking_feedback(
            state, latest_neck_feedback, now=now, ttl_seconds=neck_ttl
        )

    if backend == "disabled":
        if config["enabled"]:
            raise RuntimeError("disabled D line cannot be enabled")
        period = 1.0 / publish_fps
        while not stop_event.is_set():
            started = time.monotonic()
            put_latest(output_queue, with_neck_feedback(neutral_state(), started))
            stop_event.wait(period)
        return
    if backend == GPIO_BACKEND and config["enabled"]:
        period = 1.0 / publish_fps
        source = RaspberryPiGpioInput(config)
        try:
            while not stop_event.is_set():
                started = time.monotonic()
                put_latest(
                    output_queue, with_neck_feedback(source.read(started), started)
                )
                stop_event.wait(max(0.0, period - (time.monotonic() - started)))
        finally:
            source.close()
        return
    if backend == COMBINED_BACKEND and config["enabled"]:
        period = 1.0 / publish_fps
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
                state = combine_touch_states(
                    gpio_source.read(started), simulation_state
                )
                put_latest(output_queue, with_neck_feedback(state, started))
                stop_event.wait(max(0.0, period - (time.monotonic() - started)))
        finally:
            simulation_source.close()
            gpio_source.close()
        return
    if backend != SIMULATION_BACKEND or not config["enabled"]:
        raise RuntimeError(f"unsupported D-line configuration: enabled={config['enabled']} backend={backend}")

    period = 1.0 / publish_fps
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
                state = neutral_state("reconnecting", detail)
            put_latest(output_queue, with_neck_feedback(state, started))
            stop_event.wait(max(0.0, period - (time.monotonic() - started)))
    finally:
        source.close()
