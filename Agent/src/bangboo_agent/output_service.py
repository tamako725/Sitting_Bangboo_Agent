from __future__ import annotations

from collections import deque
import json
import math
import os
from pathlib import Path
import queue
import threading
import time

import numpy as np

from .adapters.physical import NeckTrackingErrorDetector
from .face_attention import EyeGazeController, FaceAttentionController
from .face_alignment_diagnostics import BufferedFaceAlignmentRecorder
from .head_pose_history import ActualHeadPoseHistory
from .ipc import drain_latest, put_latest
from .motion import (
    ACTION_PATTERN,
    IDLE_MOTION_CODE,
    RANGE_PATTERN,
    ActionLibrary,
    HeadAngularVelocityLimiter,
    JOINT_NAMES,
    MotionPlayer,
    authored_head_angular_speed_statistics,
    display_frame,
    validate_lottie_catalog,
)
from .realtime import (
    apply_current_thread_schedule,
    current_thread_schedule,
    realtime_section,
    set_current_thread_name,
)
from .state_io import ChangeAwareWriter, read_json
from .touch_interaction import TouchInteractionController


YAW_COMMAND_LIMIT_RADIANS = math.radians(20.0)
BODY_LIMITS = {
    "yaw": (-YAW_COMMAND_LIMIT_RADIANS, YAW_COMMAND_LIMIT_RADIANS),
    "roll": (-0.54, 0.54),
    "pitch": (-0.40, 0.50),
}
# Calibrated HLS3606 logical angles. Agent motion values are relative to the
# measured neutral pose and are clamped to the configured operational range.
EAR_NEUTRALS = {
    "left_roll": 0.09, "left_pitch": -3.31,
    "right_roll": 2.20, "right_pitch": -5.80,
}
EAR_LIMITS = {
    "left_roll": (-13.23, 17.50), "left_pitch": (-45.00, 29.02),
    "right_roll": (-13.00, 11.00), "right_pitch": (-44.91, 29.22),
}
AUDIO_TIMING_RELATIVE_PATH = Path("网页仿真") / "audio-timing.json"
AUDIO_RETRIGGER_COOLDOWN_SECONDS = 5.0


def load_audio_timing(action_root: str | Path) -> dict[str, dict]:
    """Load and validate the action-frame audio rules shared with the web reviewer."""
    path = Path(action_root).resolve() / AUDIO_TIMING_RELATIVE_PATH
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    rules = value.get("rules") if isinstance(value, dict) else None
    if not isinstance(rules, dict):
        raise ValueError(f"{path}: rules must be an object")
    normalized = {}
    for code, rule in rules.items():
        if not isinstance(code, str) or not ACTION_PATTERN.fullmatch(code):
            raise ValueError(f"{path}: invalid action code {code!r}")
        if not isinstance(rule, dict):
            raise ValueError(f"{path}: {code} rule must be an object")
        enabled = rule.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"{path}: {code}.enabled must be boolean")
        timing_specified = "start_frame" in rule
        start_frame = rule.get("start_frame", 0)
        if type(start_frame) is not int or start_frame < 0:
            raise ValueError(f"{path}: {code}.start_frame must be a non-negative integer")
        if not enabled and timing_specified:
            raise ValueError(f"{path}: {code} cannot disable audio and define start_frame")
        trigger_action = rule.get("trigger_action")
        if trigger_action is not None:
            if not isinstance(trigger_action, str) or not ACTION_PATTERN.fullmatch(trigger_action):
                raise ValueError(f"{path}: {code}.trigger_action must be an action code")
            if not timing_specified:
                raise ValueError(
                    f"{path}: {code}.trigger_action requires start_frame")
        normalized_rule = {
            "enabled": enabled,
            "start_frame": start_frame,
            "timing_specified": timing_specified,
        }
        if trigger_action is not None:
            normalized_rule["trigger_action"] = trigger_action
        normalized[code] = normalized_rule
    return normalized


def action_frame(sample: dict) -> int:
    """Convert a MotionPlayer clip-local frame into the document's action frame."""
    local_frame = max(0, int(sample.get("frame", 0) or 0))
    motion_path = sample.get("motion_path")
    if not motion_path:
        return local_frame
    match = RANGE_PATTERN.search(Path(str(motion_path)).stem)
    return (int(match.group(1)) if match else 0) + local_frame


class ActionAudioTrigger:
    """Issue speaker commands while preventing rapid replays of the same audio."""

    def __init__(
        self,
        rules: dict[str, dict],
        retrigger_cooldown_seconds: float = AUDIO_RETRIGGER_COOLDOWN_SECONDS,
    ):
        self.rules = rules
        self.retrigger_cooldown_seconds = max(0.0, float(retrigger_cooldown_seconds))
        self._initialized = False
        self._action_key = None
        self._handled = False
        self._triggered = False
        self._suppressed = False
        self._last_triggered_by_audio: dict[str, float] = {}

    def update(
        self,
        sample: dict,
        audio: Path | None,
        *,
        now: float | None = None,
    ) -> tuple[str | None, dict]:
        now = time.monotonic() if now is None else float(now)
        code = sample.get("code")
        audio_code = sample.get("audio_code") or code
        action_key = (code, sample.get("variant"), audio_code)
        changed = not self._initialized or action_key != self._action_key
        if changed:
            self._initialized = True
            self._action_key = action_key
            self._handled = False
            self._triggered = False
            self._suppressed = False

        rule = self.rules.get(audio_code, {})
        trigger_action = rule.get("trigger_action", audio_code)
        document_enabled = bool(rule.get("enabled", True))
        trigger_action_active = code == trigger_action
        start_frame = int(rule.get("start_frame", 0))
        current_frame = action_frame(sample)
        command = None
        if (audio is not None and document_enabled and trigger_action_active
                and not self._handled and current_frame >= start_frame):
            self._handled = True
            audio_key = str(audio.resolve())
            last_triggered_at = self._last_triggered_by_audio.get(audio_key)
            if (last_triggered_at is None
                    or now - last_triggered_at >= self.retrigger_cooldown_seconds):
                command = f"play {audio}"
                self._triggered = True
                self._last_triggered_by_audio[audio_key] = now
            else:
                self._suppressed = True
        elif changed:
            command = "stop"

        if audio is None or not document_enabled:
            status = "silent"
        elif self._triggered:
            status = "triggered"
        elif self._suppressed:
            status = "cooldown"
        else:
            status = "waiting"
        return command, {
            "status": status,
            "action_frame": current_frame,
            "start_frame": start_frame,
            "timing_specified": bool(rule.get("timing_specified", False)),
            "document_enabled": document_enabled,
            "triggered": self._triggered,
        }


def _clamp(value: float, limits: tuple[float, float]) -> float:
    return min(max(float(value), limits[0]), limits[1])


def physical_targets(
    joints: np.ndarray,
    ear_transition_seconds: float,
    joint_velocity: np.ndarray | None = None,
    joint_acceleration: np.ndarray | None = None,
) -> dict:
    raw = dict(zip(JOINT_NAMES, map(float, joints)))
    body = {
        "yaw": _clamp(-raw["yaw_link"], BODY_LIMITS["yaw"]),
        "roll": _clamp(-raw["roll_link"], BODY_LIMITS["roll"]),
        "pitch": _clamp(-raw["pitch_link"], BODY_LIMITS["pitch"]),
    }
    ear_offsets = {
        "left_roll": math.degrees(raw["leftear_roll_link"]),
        "left_pitch": -math.degrees(raw["leftear_pitch_link"]),
        "right_roll": math.degrees(raw["rightear_roll_link"]),
        "right_pitch": math.degrees(raw["rightear_pitch_link"]),
    }
    ears = {
        name: _clamp(EAR_NEUTRALS[name] + ear_offsets[name], EAR_LIMITS[name])
        for name in ("left_roll", "left_pitch", "right_roll", "right_pitch")
    }
    velocity = np.zeros(len(JOINT_NAMES), dtype=np.float64) if joint_velocity is None \
        else np.asarray(joint_velocity, dtype=np.float64)
    if velocity.shape != (len(JOINT_NAMES),) or not np.isfinite(velocity).all():
        raise ValueError("joint velocity must contain seven finite values")
    ear_velocities = {
        "left_roll": math.degrees(velocity[JOINT_NAMES.index("leftear_roll_link")]),
        "left_pitch": -math.degrees(velocity[JOINT_NAMES.index("leftear_pitch_link")]),
        "right_roll": math.degrees(velocity[JOINT_NAMES.index("rightear_roll_link")]),
        "right_pitch": math.degrees(velocity[JOINT_NAMES.index("rightear_pitch_link")]),
    }
    acceleration = np.zeros(len(JOINT_NAMES), dtype=np.float64) \
        if joint_acceleration is None else np.asarray(joint_acceleration, dtype=np.float64)
    if acceleration.shape != (len(JOINT_NAMES),) or not np.isfinite(acceleration).all():
        raise ValueError("joint acceleration must contain seven finite values")
    ear_accelerations = {
        "left_roll": math.degrees(acceleration[JOINT_NAMES.index("leftear_roll_link")]),
        "left_pitch": -math.degrees(acceleration[JOINT_NAMES.index("leftear_pitch_link")]),
        "right_roll": math.degrees(acceleration[JOINT_NAMES.index("rightear_roll_link")]),
        "right_pitch": math.degrees(acceleration[JOINT_NAMES.index("rightear_pitch_link")]),
    }
    body_payload = f"{body['yaw']:.6f} {body['roll']:.6f} {body['pitch']:.6f}"
    ear_payload = " ".join(f"{ears[name]:.3f}" for name in
                           ("left_roll", "left_pitch", "right_roll", "right_pitch"))
    ear_payload += f" {ear_transition_seconds:.2f}"
    return {"raw_joints_rad": raw, "body": body, "ear_offsets": ear_offsets, "ears": ears,
            "ear_velocities_deg_s": ear_velocities,
            "ear_accelerations_deg_s2": ear_accelerations,
            "body_payload": body_payload, "ear_payload": ear_payload}


def ear_payload(ears: dict[str, float], transition_seconds: float) -> str:
    value = " ".join(
        f"{float(ears[name]):.3f}"
        for name in ("left_roll", "left_pitch", "right_roll", "right_pitch")
    )
    return f"{value} {float(transition_seconds):.2f}"


class EarTrajectoryLowPass:
    """Generate one kinematically consistent, bounded ear trajectory.

    Runtime overlays can change the derivative of an otherwise safe BVH pose.
    Treat the mixed q/v/a as one moving target and advance the published state
    with a constant-jerk segment on every update.  Position, velocity and
    acceleration therefore share the same trajectory instead of velocity being
    replaced in one step when an action is interrupted.
    """

    axes = ("left_roll", "left_pitch", "right_roll", "right_pitch")
    def __init__(
        self,
        time_constant_seconds: float,
        max_velocity_deg_s: float | None = None,
        max_acceleration_deg_s2: float | None = None,
        max_step_seconds: float = 0.02,
    ):
        self.time_constant_seconds = max(0.0, float(time_constant_seconds))
        self.max_velocity_deg_s = (
            math.inf if max_velocity_deg_s is None
            else abs(float(max_velocity_deg_s))
        )
        self.max_acceleration_deg_s2 = (
            math.inf if max_acceleration_deg_s2 is None
            else abs(float(max_acceleration_deg_s2))
        )
        if not math.isfinite(self.max_velocity_deg_s) and max_velocity_deg_s is not None:
            raise ValueError("ear velocity limit must be finite")
        if (not math.isfinite(self.max_acceleration_deg_s2)
                and max_acceleration_deg_s2 is not None):
            raise ValueError("ear acceleration limit must be finite")
        self.max_step_seconds = max(1e-4, float(max_step_seconds))
        self._position: dict[str, float] | None = None
        self._velocity: dict[str, float] | None = None
        self._acceleration: dict[str, float] | None = None
        self._updated_at: float | None = None

    def update(
        self,
        positions: dict[str, float],
        velocities: dict[str, float],
        accelerations: dict[str, float],
        now: float,
        *,
        bypass: bool = False,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        incoming = (
            {axis: float(positions[axis]) for axis in self.axes},
            {axis: float(velocities.get(axis, 0.0)) for axis in self.axes},
            {axis: float(accelerations.get(axis, 0.0)) for axis in self.axes},
        )
        if not all(math.isfinite(value) for values in incoming for value in values.values()):
            raise ValueError("ear trajectory filter input must be finite")
        for axis in self.axes:
            incoming[1][axis] = _clamp(
                incoming[1][axis],
                (-self.max_velocity_deg_s, self.max_velocity_deg_s),
            )
            incoming[2][axis] = _clamp(
                incoming[2][axis],
                (-self.max_acceleration_deg_s2, self.max_acceleration_deg_s2),
            )
        if bypass:
            self._position, self._velocity, self._acceleration = (
                dict(values) for values in incoming
            )
            self._updated_at = float(now)
            return tuple(dict(values) for values in incoming)
        if self._position is None or self._updated_at is None:
            self._position = dict(incoming[0])
            self._velocity = {axis: 0.0 for axis in self.axes}
            self._acceleration = {axis: 0.0 for axis in self.axes}
            self._updated_at = float(now)
            return self.snapshot()

        # A scheduler stall must not authorize several animation periods of
        # catch-up in one motor command. Advance at most one publication
        # period and converge over subsequent 50 Hz commands instead.
        dt = min(
            max(float(now) - self._updated_at, 0.0),
            self.max_step_seconds,
        )
        if dt <= 0.0:
            return self.snapshot()
        correction_tau = max(self.time_constant_seconds, dt)
        # Three equal real poles give a non-oscillatory third-order tracker.
        # A 0.6 response factor leaves enough room for authored target changes
        # without turning their frame-to-frame curvature into current spikes.
        # The acceleration pole is integrated as a constant-jerk segment, so
        # the q/v/a state remains continuous between consecutive publications.
        response_rate = 0.6 / correction_tau
        acceleration_tau = max(1.0 / (3.0 * response_rate), 1e-6)
        acceleration_alpha = 1.0 - math.exp(-dt / acceleration_tau)
        for axis in self.axes:
            old_position = self._position[axis]
            old_velocity = self._velocity[axis]
            old_acceleration = self._acceleration[axis]
            position_error = incoming[0][axis] - old_position
            target_velocity = _clamp(
                incoming[1][axis],
                (-self.max_velocity_deg_s, self.max_velocity_deg_s),
            )
            desired_acceleration = (
                response_rate * (target_velocity - old_velocity)
                + response_rate * response_rate * position_error / 3.0
            )
            desired_acceleration = _clamp(
                desired_acceleration,
                (-self.max_acceleration_deg_s2, self.max_acceleration_deg_s2),
            )
            acceleration = old_acceleration + acceleration_alpha * (
                desired_acceleration - old_acceleration
            )
            acceleration = _clamp(
                acceleration,
                (-self.max_acceleration_deg_s2, self.max_acceleration_deg_s2),
            )
            # Integrate one constant-jerk segment.  These equations make q, v
            # and a describe the same path; changing action targets cannot
            # replace velocity independently of the displayed position.
            velocity = old_velocity + 0.5 * (
                old_acceleration + acceleration
            ) * dt
            if math.isfinite(self.max_velocity_deg_s):
                limited_velocity = _clamp(
                    velocity,
                    (-self.max_velocity_deg_s, self.max_velocity_deg_s),
                )
                if limited_velocity != velocity:
                    acceleration = _clamp(
                        2.0 * (limited_velocity - old_velocity) / dt
                        - old_acceleration,
                        (-self.max_acceleration_deg_s2,
                         self.max_acceleration_deg_s2),
                    )
                    velocity = old_velocity + 0.5 * (
                        old_acceleration + acceleration
                    ) * dt
            jerk = (acceleration - old_acceleration) / dt
            position = (
                old_position + old_velocity * dt
                + 0.5 * old_acceleration * dt * dt
                + jerk * dt * dt * dt / 6.0
            )
            self._position[axis] = position
            self._velocity[axis] = velocity
            self._acceleration[axis] = acceleration
        self._updated_at = float(now)
        return self.snapshot()

    def snapshot(self) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        if self._position is None or self._velocity is None or self._acceleration is None:
            raise RuntimeError("ear trajectory filter has not received a sample")
        return dict(self._position), dict(self._velocity), dict(self._acceleration)


class EarFinalContinuityGuard:
    """Validate and locally rebuild the q/v/a state actually sent at 50 Hz."""

    axes = ("left_roll", "left_pitch", "right_roll", "right_pitch")

    def __init__(
        self,
        reconstruction_seconds: float,
        position_residual_deg: float,
        velocity_residual_deg_s: float,
        acceleration_step_deg_s2: float,
        reconstruction_max_acceleration_deg_s2: float = 6000.0,
        reconstruction_max_jerk_deg_s3: float = 150000.0,
        reconstruction_velocity_envelope_deg_s: float = 200.0,
        max_step_seconds: float = 0.02,
        max_position_step_deg: float = 6.0,
    ):
        self.reconstruction_seconds = max(0.04, float(reconstruction_seconds))
        self.position_residual_deg = max(0.0, float(position_residual_deg))
        self.velocity_residual_deg_s = max(0.0, float(velocity_residual_deg_s))
        self.acceleration_step_deg_s2 = max(0.0, float(acceleration_step_deg_s2))
        self.reconstruction_max_acceleration_deg_s2 = max(
            1.0, abs(float(reconstruction_max_acceleration_deg_s2))
        )
        self.reconstruction_max_jerk_deg_s3 = max(
            1.0, abs(float(reconstruction_max_jerk_deg_s3))
        )
        self.reconstruction_velocity_envelope_deg_s = max(
            1.0, abs(float(reconstruction_velocity_envelope_deg_s))
        )
        self.max_step_seconds = max(1e-4, float(max_step_seconds))
        self.max_position_step_deg = max(
            0.1, abs(float(max_position_step_deg))
        )
        self._position: dict[str, float] | None = None
        self._velocity: dict[str, float] | None = None
        self._acceleration: dict[str, float] | None = None
        self._updated_at: float | None = None
        self._trajectory_time: float | None = None
        self._segments: dict[str, dict[str, float]] = {}
        self._repair_count = 0
        self._repaired_samples = 0
        self._repaired_axis_samples = {axis: 0 for axis in self.axes}
        self._bypass_count = 0
        self._axis_trigger_counts = {axis: 0 for axis in self.axes}
        self._last_trigger_axes: list[str] = []
        self._last_residuals = self._empty_residuals()
        self._maximum_residuals = self._empty_residuals()
        self._maximum_output_step_deg = {axis: 0.0 for axis in self.axes}
        self._time_step_clamp_count = 0

    def _empty_residuals(self) -> dict[str, dict[str, float]]:
        return {
            name: {axis: 0.0 for axis in self.axes}
            for name in ("position_deg", "velocity_deg_s", "acceleration_deg_s2")
        }

    def _values(
        self,
        positions: dict[str, float],
        velocities: dict[str, float],
        accelerations: dict[str, float],
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        values = (
            {axis: float(positions[axis]) for axis in self.axes},
            {axis: float(velocities.get(axis, 0.0)) for axis in self.axes},
            {axis: float(accelerations.get(axis, 0.0)) for axis in self.axes},
        )
        if not all(
            math.isfinite(value) for group in values for value in group.values()
        ):
            raise ValueError("final ear q/v/a must contain finite values")
        return values

    def _residuals(
        self,
        incoming: tuple[dict[str, float], dict[str, float], dict[str, float]],
        dt: float,
    ) -> dict[str, dict[str, float]]:
        assert self._position is not None
        assert self._velocity is not None
        assert self._acceleration is not None
        q1, v1, a1 = incoming
        result = self._empty_residuals()
        for axis in self.axes:
            q0 = self._position[axis]
            v0 = self._velocity[axis]
            a0 = self._acceleration[axis]
            jerk = (a1[axis] - a0) / dt
            expected_position = (
                q0 + v0 * dt + 0.5 * a0 * dt * dt
                + jerk * dt * dt * dt / 6.0
            )
            expected_velocity = v0 + 0.5 * (a0 + a1[axis]) * dt
            result["position_deg"][axis] = abs(q1[axis] - expected_position)
            result["velocity_deg_s"][axis] = abs(v1[axis] - expected_velocity)
            result["acceleration_deg_s2"][axis] = abs(a1[axis] - a0)
        return result

    def _violates(
        self,
        residuals: dict[str, dict[str, float]],
        incoming: tuple[dict[str, float], dict[str, float], dict[str, float]],
        axis: str,
    ) -> bool:
        assert self._position is not None
        return (
            residuals["position_deg"][axis] > self.position_residual_deg
            or residuals["velocity_deg_s"][axis] > self.velocity_residual_deg_s
            or residuals["acceleration_deg_s2"][axis]
            > self.acceleration_step_deg_s2
            or abs(incoming[0][axis] - self._position[axis])
            > self.max_position_step_deg
        )

    @staticmethod
    def _quintic_coefficients(
        q0: float, v0: float, a0: float,
        q1: float, v1: float, a1: float,
        duration: float,
    ) -> tuple[float, float, float, float, float, float]:
        c0, c1, c2 = q0, v0, 0.5 * a0
        position_delta = q1 - (c0 + c1 * duration + c2 * duration * duration)
        velocity_delta = v1 - (c1 + 2.0 * c2 * duration)
        acceleration_delta = a1 - 2.0 * c2
        c3 = (
            10.0 * position_delta / duration ** 3
            - 4.0 * velocity_delta / duration ** 2
            + 0.5 * acceleration_delta / duration
        )
        c4 = (
            -15.0 * position_delta / duration ** 4
            + 7.0 * velocity_delta / duration ** 3
            - acceleration_delta / duration ** 2
        )
        c5 = (
            6.0 * position_delta / duration ** 5
            - 3.0 * velocity_delta / duration ** 4
            + 0.5 * acceleration_delta / duration ** 3
        )
        return c0, c1, c2, c3, c4, c5

    @staticmethod
    def _quintic_sample(
        coefficients: tuple[float, float, float, float, float, float],
        elapsed: float,
    ) -> tuple[float, float, float, float]:
        c0, c1, c2, c3, c4, c5 = coefficients
        t = elapsed
        position = c0 + c1 * t + c2 * t ** 2 + c3 * t ** 3 + c4 * t ** 4 + c5 * t ** 5
        velocity = c1 + 2.0 * c2 * t + 3.0 * c3 * t ** 2 + 4.0 * c4 * t ** 3 + 5.0 * c5 * t ** 4
        acceleration = 2.0 * c2 + 6.0 * c3 * t + 12.0 * c4 * t ** 2 + 20.0 * c5 * t ** 3
        jerk = 6.0 * c3 + 24.0 * c4 * t + 60.0 * c5 * t ** 2
        return position, velocity, acceleration, jerk

    def _start_segment(
        self,
        axis: str,
        incoming: tuple[dict[str, float], dict[str, float], dict[str, float]],
        now: float,
        dt: float,
        repair_until: float | None = None,
    ) -> None:
        assert self._position is not None
        assert self._velocity is not None
        assert self._acceleration is not None
        target_q, target_v, target_a = incoming
        duration = max(self.reconstruction_seconds, 2.0 * dt)
        maximum_duration = max(0.40, 4.0 * duration)
        endpoint_q = target_q[axis]
        requested_endpoint_v = target_v[axis]
        endpoint_a = target_a[axis]
        local_position_limits = (
            min(self._position[axis], endpoint_q) - 2.0,
            max(self._position[axis], endpoint_q) + 2.0,
        )
        velocity_bound = max(
            self.reconstruction_velocity_envelope_deg_s,
            abs(self._velocity[axis]),
            abs(requested_endpoint_v),
        )
        acceleration_bound = max(
            self.reconstruction_max_acceleration_deg_s2,
            abs(self._acceleration[axis]),
            abs(endpoint_a),
        )
        while True:
            # A boundary velocity much larger than the local displacement can
            # force even a long quintic to overshoot and reverse again. Keep
            # its direction, but cap it to what this repair distance can carry.
            endpoint_velocity_bound = (
                2.0 * abs(endpoint_q - self._position[axis]) / duration
            )
            endpoint_v = _clamp(
                requested_endpoint_v,
                (
                    -min(endpoint_velocity_bound, velocity_bound),
                    min(endpoint_velocity_bound, velocity_bound),
                ),
            )
            coefficients = self._quintic_coefficients(
                self._position[axis], self._velocity[axis], self._acceleration[axis],
                endpoint_q, endpoint_v, endpoint_a, duration,
            )
            acceptable = True
            first_step_q = self._quintic_sample(
                coefficients, min(dt, duration)
            )[0]
            if (
                abs(first_step_q - self._position[axis])
                > self.max_position_step_deg * 1.001
            ):
                acceptable = False
            for index in range(101):
                q, v, a, jerk = self._quintic_sample(
                    coefficients, duration * index / 100.0
                )
                if (
                    not local_position_limits[0] <= q <= local_position_limits[1]
                    or abs(v) > velocity_bound * 1.001
                    or abs(a) > acceleration_bound * 1.001
                    or abs(jerk) > self.reconstruction_max_jerk_deg_s3 * 1.001
                ):
                    acceptable = False
                    break
            if acceptable or duration >= maximum_duration - 1e-9:
                break
            duration = min(maximum_duration, duration * 1.20)
        self._segments[axis] = {
            "started_at": now - dt,
            "duration": duration,
            "repair_until": (
                now - dt + duration if repair_until is None else repair_until
            ),
            **{f"c{index}": value for index, value in enumerate(coefficients)},
        }

    def _reconstruct_axis(self, axis: str, now: float) -> tuple[float, float, float]:
        segment = self._segments[axis]
        elapsed = min(max(0.0, now - segment["started_at"]), segment["duration"])
        new_q, new_v, new_a, _ = self._quintic_sample(
            tuple(segment[f"c{index}"] for index in range(6)),
            elapsed,
        )
        if now >= segment["repair_until"] - 1e-9:
            del self._segments[axis]
        return new_q, new_v, new_a

    def update(
        self,
        positions: dict[str, float],
        velocities: dict[str, float],
        accelerations: dict[str, float],
        now: float,
        *,
        bypass: bool = False,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        incoming = self._values(positions, velocities, accelerations)
        now = float(now)
        if bypass or self._position is None or self._updated_at is None:
            self._position, self._velocity, self._acceleration = (
                dict(group) for group in incoming
            )
            self._updated_at = now
            self._trajectory_time = now
            self._segments.clear()
            if bypass:
                self._bypass_count += 1
            return self.snapshot()

        actual_dt = max(now - self._updated_at, 1e-4)
        dt = min(actual_dt, self.max_step_seconds)
        if actual_dt > self.max_step_seconds * 1.001:
            self._time_step_clamp_count += 1
        assert self._trajectory_time is not None
        trajectory_now = self._trajectory_time + dt
        residuals = self._residuals(incoming, dt)
        self._last_residuals = residuals
        for name, values in residuals.items():
            for axis, value in values.items():
                self._maximum_residuals[name][axis] = max(
                    self._maximum_residuals[name][axis], value
                )

        triggered = [
            axis for axis in self.axes
            if axis not in self._segments
            and self._violates(residuals, incoming, axis)
        ]
        if triggered:
            self._repair_count += 1
            self._last_trigger_axes = list(triggered)
            for axis in triggered:
                self._axis_trigger_counts[axis] += 1
                self._start_segment(axis, incoming, trajectory_now, dt)

        for axis in tuple(self._segments):
            if axis not in triggered:
                repair_until = self._segments[axis]["repair_until"]
                self._start_segment(
                    axis, incoming, trajectory_now, dt,
                    repair_until=repair_until,
                )

        output = tuple(dict(group) for group in incoming)
        repaired_this_sample = False
        for axis in tuple(self._segments):
            q, v, a = self._reconstruct_axis(axis, trajectory_now)
            output[0][axis], output[1][axis], output[2][axis] = q, v, a
            self._repaired_axis_samples[axis] += 1
            repaired_this_sample = True
        if repaired_this_sample:
            self._repaired_samples += 1

        previous_position = self._position
        self._position, self._velocity, self._acceleration = (
            dict(group) for group in output
        )
        for axis in self.axes:
            self._maximum_output_step_deg[axis] = max(
                self._maximum_output_step_deg[axis],
                abs(self._position[axis] - previous_position[axis]),
            )
        self._updated_at = now
        self._trajectory_time = trajectory_now
        return self.snapshot()

    def snapshot(self) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        if self._position is None or self._velocity is None or self._acceleration is None:
            raise RuntimeError("final ear continuity guard has not received a sample")
        return dict(self._position), dict(self._velocity), dict(self._acceleration)

    def diagnostics(self) -> dict:
        return {
            "repair_active": bool(self._segments),
            "active_axes": sorted(self._segments),
            "repair_count": self._repair_count,
            "repaired_samples": self._repaired_samples,
            "repaired_axis_samples": dict(self._repaired_axis_samples),
            "bypass_count": self._bypass_count,
            "last_trigger_axes": list(self._last_trigger_axes),
            "axis_trigger_counts": dict(self._axis_trigger_counts),
            "last_residuals": {
                name: dict(values) for name, values in self._last_residuals.items()
            },
            "maximum_residuals": {
                name: dict(values) for name, values in self._maximum_residuals.items()
            },
            "reconstruction_max_acceleration_deg_s2": (
                self.reconstruction_max_acceleration_deg_s2
            ),
            "reconstruction_max_jerk_deg_s3": self.reconstruction_max_jerk_deg_s3,
            "reconstruction_velocity_envelope_deg_s": (
                self.reconstruction_velocity_envelope_deg_s
            ),
            "max_step_seconds": self.max_step_seconds,
            "max_position_step_deg": self.max_position_step_deg,
            "maximum_output_step_deg": dict(self._maximum_output_step_deg),
            "time_step_clamp_count": self._time_step_clamp_count,
        }

def ear_stream_payload(
    ears: dict[str, float], velocities: dict[str, float],
    accelerations: dict[str, float], raw_ears: dict[str, float],
    sequence: int, steady_timestamp_ns: int,
    action: str | None = None, phase: str | None = None, frame: int = 0,
) -> str:
    axes = ("left_roll", "left_pitch", "right_roll", "right_pitch")
    positions = " ".join(f"{float(ears[name]):.3f}" for name in axes)
    speeds = " ".join(f"{float(velocities.get(name, 0.0)):.3f}" for name in axes)
    acceleration_values = " ".join(
        f"{float(accelerations.get(name, 0.0)):.3f}" for name in axes
    )
    raw_positions = " ".join(f"{float(raw_ears.get(name, ears[name])):.3f}" for name in axes)
    safe_action = action if action and ACTION_PATTERN.fullmatch(action) else "NONE"
    safe_phase = str(phase or "none").replace(" ", "_")
    return (
        f"stream {int(sequence)} {int(steady_timestamp_ns)} "
        f"{safe_action} {safe_phase} {int(frame)} {positions} {speeds} "
        f"{acceleration_values} {raw_positions}"
    )


class _AsyncSnapshotSink:
    """Keep JSON serialization and fsync/rename work outside the real-time loop."""

    def __init__(self, path: Path, minimum_interval: float):
        self._items: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._writer = ChangeAwareWriter(path, minimum_interval)
        self._thread = threading.Thread(
            target=self._run, name="ear-snapshot-writer", daemon=True
        )
        self._thread.start()

    def submit(self, value: dict, now: float) -> None:
        try:
            self._items.put_nowait((value, now))
        except queue.Full:
            try:
                self._items.get_nowait()
            except queue.Empty:
                pass
            try:
                self._items.put_nowait((value, now))
            except queue.Full:
                pass

    def _run(self) -> None:
        while not self._stop.is_set() or not self._items.empty():
            try:
                value, now = self._items.get(timeout=0.2)
            except queue.Empty:
                continue
            self._writer.write(value, now)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


class _AsyncJsonReader:
    """Poll a process snapshot away from the motor publishing deadline."""

    def __init__(self, path: Path, period: float):
        self._path = path
        self._period = max(0.01, float(period))
        self._lock = threading.Lock()
        self._value: dict = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name=f"snapshot-reader-{path.stem}", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            value = read_json(self._path, {}) or {}
            with self._lock:
                self._value = value
            self._stop.wait(self._period)

    def latest(self) -> dict:
        with self._lock:
            return dict(self._value)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


def _percentile(values: deque[float], percentage: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentage
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


class EarSendIntervalMonitor:
    """Collect rolling timing evidence for the independent ear stream."""

    def __init__(self, expected_period: float, window_size: int = 1200):
        self.expected_period = max(0.001, float(expected_period))
        self.intervals: deque[float] = deque(maxlen=max(2, int(window_size)))
        self.send_count = 0
        self.delayed_interval_count = 0
        self.missed_deadlines = 0
        self.last_send_at: float | None = None
        self.maximum_interval = 0.0

    def record(self, now: float, missed_deadlines: int = 0) -> None:
        now = float(now)
        if self.last_send_at is not None:
            interval = max(0.0, now - self.last_send_at)
            self.intervals.append(interval)
            self.maximum_interval = max(self.maximum_interval, interval)
            if interval > self.expected_period * 1.5:
                self.delayed_interval_count += 1
        self.last_send_at = now
        self.send_count += 1
        self.missed_deadlines += max(0, int(missed_deadlines))

    def snapshot(self) -> dict:
        latest = self.intervals[-1] if self.intervals else None

        def milliseconds(value: float | None) -> float | None:
            return round(value * 1000.0, 3) if value is not None else None

        return {
            "expected_interval_ms": milliseconds(self.expected_period),
            "send_count": self.send_count,
            "sample_count": len(self.intervals),
            "last_interval_ms": milliseconds(latest),
            "p50_interval_ms": milliseconds(_percentile(self.intervals, 0.50)),
            "p95_interval_ms": milliseconds(_percentile(self.intervals, 0.95)),
            "p99_interval_ms": milliseconds(_percentile(self.intervals, 0.99)),
            "max_interval_ms": milliseconds(
                self.maximum_interval if self.intervals else None
            ),
            "delayed_interval_count": self.delayed_interval_count,
            "missed_deadlines": self.missed_deadlines,
        }


def display_command(display: dict | None) -> str | None:
    if not display:
        return None
    if display.get("type") == "image":
        return f"image {display['path']}"
    if display.get("type") == "lottie":
        return f"lottie {display['path']} {int(display['frame'])}"
    raise ValueError(f"unsupported display type: {display.get('type')!r}")


def display_snapshot(display: dict | None) -> dict | None:
    if not display:
        return None
    value = dict(display)
    value["path"] = str(value["path"])
    return value


def gaze_command(gaze: dict | None) -> str:
    """Encode independent per-eye offsets as face-canvas pixel coordinates."""
    gaze = gaze or {}

    def fixed(name: str) -> str:
        value = float(gaze.get(name, 0.0))
        if not math.isfinite(value):
            value = 0.0
        if abs(value) < 0.0005:
            value = 0.0
        return f"{value:.3f}"

    return "gaze " + " ".join(
        fixed(name) for name in ("left_x", "left_y", "right_x", "right_y")
    )


class Ros2Publisher:
    def __init__(self, config: dict, face_tracking_config: dict | None = None):
        import rclpy
        from bangboo_body.msg import BodyHeadPose
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from rclpy.signals import SignalHandlerOptions
        from std_msgs.msg import String

        self.rclpy, self.String = rclpy, String
        tracking = face_tracking_config or {}
        self.actual_pose_enabled = bool(
            tracking.get("actual_pose_feedback_enabled", True)
        )
        self.actual_pose_topic = str(
            tracking.get("actual_pose_topic", "/body_control/actual_head_pose")
        )
        self.actual_pose_clock_tolerance_seconds = max(
            0.01, float(tracking.get("actual_pose_clock_tolerance_seconds", 1.0))
        )
        self.actual_pose_history = ActualHeadPoseHistory(
            history_seconds=float(
                tracking.get("actual_pose_history_seconds", 5.0)
            ),
            max_interpolation_gap_seconds=float(
                tracking.get("actual_pose_max_interpolation_gap_seconds", 0.05)
            ),
        )
        self.actual_pose_received = 0
        self.actual_pose_invalid = 0
        self.actual_pose_clock_mismatch = 0
        self._latest_actual_pose: dict | None = None
        # The supervisor owns SIGINT/SIGTERM.  If rclpy installs handlers in
        # this child, Ctrl+C invalidates the context before the shared stop
        # event reaches the publishing loop.
        rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        self.node = Node("bangboo_agent_physical_output")
        self.publishers = {
            "body": self.node.create_publisher(String, config["body_topic"], 10),
            "body_control": self.node.create_publisher(
                String, config.get("body_control_topic", "/body_control/test_command"), 10),
            "display": self.node.create_publisher(String, config["display_topic"], 2),
            "gaze": self.node.create_publisher(String, config["gaze_topic"], 2),
            "speaker": self.node.create_publisher(String, config["speaker_topic"], 2),
        }
        self.actual_pose_subscription = (
            self.node.create_subscription(
                BodyHeadPose,
                self.actual_pose_topic,
                self._on_actual_head_pose,
                qos_profile_sensor_data,
            )
            if self.actual_pose_enabled
            else None
        )

    def _on_actual_head_pose(self, message) -> None:
        self.actual_pose_received += 1
        if not bool(message.valid):
            self.actual_pose_invalid += 1
            return
        monotonic_at = int(message.monotonic_ns) / 1_000_000_000.0
        if abs(time.monotonic() - monotonic_at) > self.actual_pose_clock_tolerance_seconds:
            self.actual_pose_clock_mismatch += 1
            return
        try:
            accepted = self.actual_pose_history.append(
                monotonic_at,
                float(message.pitch),
                float(message.roll),
                float(message.yaw),
                sequence=int(message.sequence),
            )
            if accepted:
                self._latest_actual_pose = {
                    "pitch": float(message.pitch),
                    "roll": float(message.roll),
                    "yaw": float(message.yaw),
                    "pitch_velocity": float(getattr(message, "pitch_velocity", 0.0)),
                    "roll_velocity": float(getattr(message, "roll_velocity", 0.0)),
                    "yaw_velocity": float(getattr(message, "yaw_velocity", 0.0)),
                    "target_pitch": float(getattr(message, "target_pitch", 0.0)),
                    "target_roll": float(getattr(message, "target_roll", 0.0)),
                    "target_yaw": float(getattr(message, "target_yaw", 0.0)),
                    "tracking_target_valid": bool(
                        getattr(message, "tracking_target_valid", False)
                    ),
                    # BodyHeadPose.valid is produced only when all three DM axes
                    # are active, online, enabled and returning finite feedback.
                    "motor_state_normal": bool(message.valid),
                    "monotonic_at": monotonic_at,
                    "sequence": int(message.sequence),
                }
        except (TypeError, ValueError, OverflowError):
            self.actual_pose_invalid += 1

    def latest_actual_head_pose(self) -> dict | None:
        return dict(self._latest_actual_pose) if self._latest_actual_pose else None

    def actual_head_pose_at(self, captured_at: float) -> dict:
        if not self.actual_pose_enabled:
            return {"status": "actual_feedback_disabled", "pose": None}
        return self.actual_pose_history.lookup(captured_at)

    def actual_head_pose_snapshot(self, monotonic_now: float) -> dict:
        return {
            "enabled": self.actual_pose_enabled,
            "topic": self.actual_pose_topic,
            "received_messages": self.actual_pose_received,
            "invalid_messages": self.actual_pose_invalid,
            "clock_mismatch_messages": self.actual_pose_clock_mismatch,
            **self.actual_pose_history.snapshot(monotonic_now),
        }

    def send(self, channel: str, value: str) -> bool:
        if not self.rclpy.ok(context=self.node.context):
            return False
        message = self.String(); message.data = value
        self.publishers[channel].publish(message)
        return True

    def spin(self) -> None:
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def close(self) -> None:
        self.node.destroy_node()
        if self.rclpy.ok(context=self.node.context):
            self.rclpy.shutdown(context=self.node.context)


class Ros2EarPublisher:
    def __init__(self, config: dict):
        import rclpy
        from rclpy.node import Node
        from rclpy.signals import SignalHandlerOptions
        from std_msgs.msg import String

        self.rclpy, self.String = rclpy, String
        rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        self.node = Node("bangboo_agent_ear_output")
        self.publisher = self.node.create_publisher(String, config["ear_topic"], 10)

    def send(self, value: str) -> bool:
        if not self.rclpy.ok(context=self.node.context):
            return False
        message = self.String()
        message.data = value
        self.publisher.publish(message)
        return True

    def spin(self) -> None:
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def close(self) -> None:
        self.node.destroy_node()
        if self.rclpy.ok(context=self.node.context):
            self.rclpy.shutdown(context=self.node.context)


def ear_output_worker(config: dict, target_queue, stop_event) -> None:
    """Publish the latest pre-planned q/v state on an absolute real-time clock."""
    output_config = config["output"]
    publisher = Ros2EarPublisher(output_config) if output_config["enabled"] else None
    runtime = Path(config["paths"]["runtime"])
    snapshot_sink = _AsyncSnapshotSink(runtime / "ear_output_snapshot.json", 1.0)
    realtime = realtime_section(config)
    scheduling = current_thread_schedule()
    if realtime:
        scheduling = apply_current_thread_schedule(
            "ear-output",
            cpu=int(realtime["ear_output_cpu"]),
            policy=str(realtime["ear_output_policy"]),
            priority=int(realtime["ear_output_priority"]),
            strict=bool(realtime.get("strict", True)),
        )
    period = 1.0 / max(1.0, float(output_config["ear_publish_fps"]))
    transition_seconds = float(output_config["ear_transition_seconds"])
    continuity_guard = EarFinalContinuityGuard(
        float(output_config.get("ear_final_reconstruction_seconds", 0.10)),
        float(output_config.get("ear_final_position_residual_deg", 5.0)),
        float(output_config.get("ear_final_velocity_residual_deg_s", 150.0)),
        float(output_config.get("ear_final_acceleration_step_deg_s2", 6000.0)),
        float(output_config.get(
            "ear_final_reconstruction_max_acceleration_deg_s2", 6000.0
        )),
        float(output_config.get(
            "ear_final_reconstruction_max_jerk_deg_s3", 150000.0
        )),
        float(output_config.get(
            "ear_final_reconstruction_velocity_envelope_deg_s", 200.0
        )),
        float(output_config.get("ear_final_max_step_seconds", period)),
        float(output_config.get("ear_final_max_position_step_deg", 6.0)),
    )
    continuity_guard_enabled = bool(
        output_config.get("ear_final_continuity_guard_enabled", True)
    )
    monitor = EarSendIntervalMonitor(period)
    desired = None
    target_updates = 0
    target_generated_at = None
    next_publish = time.monotonic()
    next_snapshot = 0.0
    last_payload = None
    sequence = 0
    try:
        while not stop_event.is_set():
            now = time.monotonic()
            latest = drain_latest(target_queue)
            if latest is not None:
                desired = dict(latest)
                target_generated_at = float(latest.get("generated_at", now))
                target_updates += 1

            if desired is None:
                next_publish = now + period
                stop_event.wait(period)
                continue
            if now < next_publish:
                stop_event.wait(next_publish - now)
                continue

            missed = max(0, int((now - next_publish) // period))
            next_publish += (missed + 1) * period
            sequence += 1
            steady_timestamp_ns = time.monotonic_ns()
            published_ears = desired["ears"]
            published_velocities = desired.get("velocities", {})
            published_accelerations = desired.get("accelerations", {})
            if continuity_guard_enabled:
                (
                    published_ears,
                    published_velocities,
                    published_accelerations,
                ) = continuity_guard.update(
                    published_ears,
                    published_velocities,
                    published_accelerations,
                    now,
                    bypass=desired.get("action") in {
                        "COMMAND_STOP", "SAFETY_OVERRIDE",
                    },
                )
            last_payload = ear_stream_payload(
                published_ears, published_velocities,
                published_accelerations, desired.get("raw_ears", desired["ears"]),
                sequence, steady_timestamp_ns,
                desired.get("action"), desired.get("phase"),
                int(desired.get("frame", 0) or 0),
            )
            if publisher:
                publisher.send(last_payload)
                publisher.spin()
            monitor.record(time.monotonic(), missed)

            if now >= next_snapshot:
                target_age = (
                    max(0.0, now - target_generated_at)
                    if target_generated_at is not None else None
                )
                snapshot_sink.submit({
                    "schema_version": 4,
                    "instance_id": config.get("_instance", {}).get("instance_id"),
                    "hardware_enabled": bool(publisher),
                    "topic": output_config["ear_topic"],
                    "transition_seconds": transition_seconds,
                    "protocol": "stream_qva_raw_v2",
                    "sequence": sequence,
                    "steady_timestamp_ns": steady_timestamp_ns,
                    "target_updates": target_updates,
                    "target_update_age_seconds": (
                        round(target_age, 4) if target_age is not None else None
                    ),
                    "desired_ears": desired["ears"],
                    "desired_velocities_deg_s": desired.get("velocities", {}),
                    "desired_accelerations_deg_s2": desired.get("accelerations", {}),
                    "published_ears": published_ears,
                    "published_velocities_deg_s": published_velocities,
                    "published_accelerations_deg_s2": published_accelerations,
                    "final_continuity_guard": {
                        "enabled": continuity_guard_enabled,
                        **continuity_guard.diagnostics(),
                    },
                    "raw_continuous_ears": desired.get("raw_ears", desired["ears"]),
                    "action": desired.get("action"),
                    "phase": desired.get("phase"),
                    "frame": desired.get("frame"),
                    "payload": last_payload,
                    "timing": monitor.snapshot(),
                    "scheduling": scheduling,
                    "updated_at": time.time(),
                    "monotonic_at": now,
                }, now)
                next_snapshot = now + 0.5
    finally:
        snapshot_sink.close()
        if publisher:
            publisher.close()


def _preload_action_assets(library: ActionLibrary, code: str) -> int:
    """Load and shape every runtime asset needed to play one action."""
    assets = library.actions.get(code)
    if assets is None:
        return 0
    for source_id in library.catalog_source_ids(code):
        library.catalog_source(source_id)
    for path in assets.motions:
        library.motion(path)
    if assets.emote_mapping and not assets.emote_catalog:
        library.mapping(assets.emote_mapping)
    if assets.emote_lottie:
        library.lottie(assets.emote_lottie)
    return len(assets.motions)


class _ActionLibraryPreheater:
    """Warm non-idle actions after physical output has entered its live loop."""

    IMMEDIATE_CODES = frozenset({
        IDLE_MOTION_CODE, "COMMAND_STOP", "SAFETY_OVERRIDE",
    })

    def __init__(
        self,
        library: ActionLibrary,
        player: MotionPlayer,
        stop_event,
        *,
        on_complete=None,
        initial_delay_seconds: float = 0.25,
        realtime: dict | None = None,
    ):
        self.library = library
        self.player = player
        self.stop_event = stop_event
        self.on_complete = on_complete
        self.initial_delay_seconds = max(0.0, float(initial_delay_seconds))
        self.realtime = dict(realtime or {})
        self._normal = deque(
            code for code in sorted(library.actions) if code != IDLE_MOTION_CODE
        )
        self._priority: deque[str] = deque()
        self._priority_queued: set[str] = set()
        self._ready = {IDLE_MOTION_CODE}
        self._errors: dict[str, str] = {}
        self._active: str | None = None
        self._started_at: float | None = None
        self._finished_at: float | None = None
        self._lock = threading.Lock()
        self._local_stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="action-preheater",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._local_stop.set()
        self._thread.join(timeout=0.2)

    def is_ready(self, code: str | None) -> bool:
        if code in self.IMMEDIATE_CODES or code not in self.library.actions:
            return True
        with self._lock:
            return code in self._ready

    def prioritize(self, code: str | None) -> None:
        if code in self.IMMEDIATE_CODES or code not in self.library.actions:
            return
        with self._lock:
            if (code in self._ready or code in self._errors
                    or code == self._active or code in self._priority_queued):
                return
            self._priority.append(code)
            self._priority_queued.add(code)

    def snapshot(self) -> dict:
        with self._lock:
            total = len(self.library.actions)
            ready = len(self._ready)
            return {
                "status": (
                    "complete" if self._finished_at is not None
                    else "warming" if self._started_at is not None
                    else "pending"
                ),
                "ready_actions": ready,
                "total_actions": total,
                "active_action": self._active,
                "errors": dict(self._errors),
                "elapsed_seconds": round(
                    max(0.0, (self._finished_at or time.monotonic()) - self._started_at),
                    3,
                ) if self._started_at is not None else 0.0,
            }

    def _stopping(self) -> bool:
        return self._local_stop.is_set() or self.stop_event.is_set()

    def _next_code(self) -> str | None:
        with self._lock:
            while self._priority:
                code = self._priority.popleft()
                self._priority_queued.discard(code)
                if code not in self._ready and code not in self._errors:
                    self._active = code
                    return code
            while self._normal:
                code = self._normal.popleft()
                if code not in self._ready and code not in self._errors:
                    self._active = code
                    return code
            self._active = None
            return None

    def _run(self) -> None:
        set_current_thread_name("action-preheat")
        if self.realtime:
            apply_current_thread_schedule(
                "action-preheat",
                cpu=int(self.realtime["preheat_cpu"]),
                policy="other",
                priority=0,
                nice=int(self.realtime.get("preheat_nice", 10)),
                strict=bool(self.realtime.get("strict", True)),
            )
        if self._local_stop.wait(self.initial_delay_seconds) or self.stop_event.is_set():
            return
        began = time.monotonic()
        with self._lock:
            self._started_at = began
        print(
            f"[physical-output] background action preheat started "
            f"remaining={max(0, len(self.library.actions) - 1)}",
            flush=True,
        )
        while not self._stopping():
            code = self._next_code()
            if code is None:
                break
            action_started = time.monotonic()
            try:
                motion_count = _preload_action_assets(self.library, code)
                self.player.idle_overlay.preload_action(code)
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                with self._lock:
                    self._errors[code] = message
                    self._active = None
                print(
                    f"[physical-output] background action preheat failed "
                    f"action={code}: {message}",
                    flush=True,
                )
                continue
            with self._lock:
                self._ready.add(code)
                self._active = None
            print(
                f"[physical-output] background action ready action={code} "
                f"motions={motion_count} seconds={time.monotonic() - action_started:.3f}",
                flush=True,
            )
        if self._stopping():
            return
        try:
            catalog_errors = validate_lottie_catalog(self.library)
            if catalog_errors:
                message = "; ".join(catalog_errors)
                with self._lock:
                    self._errors["lottie_catalog"] = message
                print(
                    f"[physical-output] background Lottie catalog validation failed: "
                    f"{message}",
                    flush=True,
                )
            statistics = authored_head_angular_speed_statistics(self.library)
            if self.on_complete is not None:
                self.on_complete(statistics)
        except Exception as error:
            print(
                f"[physical-output] background authored-motion statistics failed: "
                f"{type(error).__name__}: {error}",
                flush=True,
            )
        finished = time.monotonic()
        with self._lock:
            self._finished_at = finished
        print(
            f"[physical-output] background action preheat complete "
            f"ready={len(self._ready)}/{len(self.library.actions)} "
            f"seconds={finished - began:.3f}",
            flush=True,
        )


def build_motion_player(library: ActionLibrary, output_config: dict) -> MotionPlayer:
    """Build the production MotionPlayer shared by runtime and isolated tests."""
    return MotionPlayer(
        library, float(output_config["motion_blend_seconds"]),
        idle_overlay_enabled=bool(output_config.get("idle_overlay_enabled", False)),
        idle_mix_ratio=float(output_config.get("idle_overlay_mix_ratio", 0.5)),
        stationary_speed_threshold_degrees=float(
            output_config.get("stationary_speed_threshold_degrees", 5.0)),
        stationary_exit_speed_threshold_degrees=float(
            output_config.get("stationary_exit_speed_threshold_degrees", 8.0)),
        stationary_min_seconds=float(output_config.get("stationary_min_seconds", 0.5)),
        stationary_blend_seconds=float(output_config.get("stationary_blend_seconds", 0.2)),
        idle_loop_seam_seconds=float(output_config.get("idle_loop_seam_seconds", 0.2)),
        motion_amplitude_scale=float(output_config.get("motion_amplitude_scale", 1.0)),
        idle_dm_motion_amplitude_scale=output_config.get(
            "idle_dm_motion_amplitude_scale"
        ),
        ear_motion_amplitude_scale=output_config.get("ear_motion_amplitude_scale"),
        environment_motion_variation_enabled=bool(
            output_config.get("environment_motion_variation_enabled", False)
        ),
        environment_yaw_scale_min=float(
            output_config.get("environment_yaw_scale_min", 0.85)
        ),
        environment_yaw_scale_max=float(
            output_config.get("environment_yaw_scale_max", 1.15)
        ),
        environment_yaw_limit_degrees=float(
            output_config.get("environment_yaw_limit_degrees", 30.0)
        ),
        ear_trajectory_enabled=bool(
            output_config.get("ear_trajectory_enabled", False)
        ),
        ear_bridge_min_seconds=float(
            output_config.get("ear_bridge_min_seconds", 0.12)
        ),
        ear_bridge_max_seconds=float(
            output_config.get("ear_bridge_max_seconds", 0.8)
        ),
        ear_exit_phase_search_seconds=float(
            output_config.get("ear_exit_phase_search_seconds", 0.15)
        ),
        ear_velocity_limit_enabled=bool(
            output_config.get("ear_velocity_limit_enabled", False)
        ),
        ear_acceleration_limit_enabled=bool(
            output_config.get("ear_acceleration_limit_enabled", False)
        ),
        ear_jerk_limit_enabled=bool(
            output_config.get("ear_jerk_limit_enabled", False)
        ),
        ear_max_velocity_deg_s=float(
            output_config.get("ear_max_velocity_deg_s", 90.0)
        ),
        ear_max_acceleration_deg_s2=float(
            output_config.get("ear_max_acceleration_deg_s2", 500.0)
        ),
        ear_max_jerk_deg_s3=float(
            output_config.get("ear_max_jerk_deg_s3", 4000.0)
        ),
    )


def output_worker(config: dict, ear_target_queue, neck_feedback_queue, stop_event) -> None:
    output_config = config["output"]
    face_tracking_config = config.get("face_tracking", {})
    touch_interaction_config = config.get("touch_interaction", {})
    library = ActionLibrary(
        config["paths"]["action_library"],
        motion_shaping=output_config,
        # Deep catalog validation samples many BVHs. All of those assets are
        # checked after the non-idle background preheat instead.
        validate_catalog=False,
    )
    audio_trigger = ActionAudioTrigger(load_audio_timing(library.root))
    preload_started = time.monotonic()
    idle_motion_count = _preload_action_assets(library, IDLE_MOTION_CODE)
    print(
        f"[physical-output] synchronous idle action ready "
        f"action={IDLE_MOTION_CODE} motions={idle_motion_count} "
        f"seconds={time.monotonic() - preload_started:.3f}",
        flush=True,
    )
    player = build_motion_player(library, output_config)
    period = 1.0 / float(output_config["update_fps"])
    head_velocity_limiter = HeadAngularVelocityLimiter(
        max_speed_degrees_per_second=float(
            output_config["head_max_angular_speed_degrees_per_second"]
        ),
        nominal_step_seconds=period,
        max_step_seconds=float(
            output_config["head_velocity_limit_max_step_seconds"]
        ),
        # Full-library authored statistics are diagnostic only. Populate them
        # when background preheating completes instead of blocking ROS startup.
        authored_statistics=None,
    )
    face_attention = FaceAttentionController(face_tracking_config)
    eye_gaze = EyeGazeController(face_tracking_config)
    touch_interaction = TouchInteractionController(touch_interaction_config)
    neck_error_detector = NeckTrackingErrorDetector(
        config.get("physical_input", {}).get("neck_tracking_error", {})
    )
    publisher = (
        Ros2Publisher(output_config, face_tracking_config)
        if output_config["enabled"]
        else None
    )
    require_actual_pose = bool(
        publisher
        and publisher.actual_pose_enabled
        and face_tracking_config.get("require_actual_pose_when_hardware", True)
    )
    runtime = Path(config["paths"]["runtime"])
    decision_path = runtime / "decision_snapshot.json"
    perception_path = runtime / "perception_snapshot.json"
    ear_output_path = runtime / "ear_output_snapshot.json"
    snapshot_sink = _AsyncSnapshotSink(runtime / "output_snapshot.json", 0.5)
    decision_reader = _AsyncJsonReader(decision_path, 0.05)
    perception_reader = _AsyncJsonReader(
        perception_path, float(face_tracking_config.get("perception_poll_seconds", 0.05))
    )
    ear_snapshot_reader = _AsyncJsonReader(ear_output_path, 0.2)
    realtime = realtime_section(config)
    shadow_enabled = bool(
        output_config["enabled"]
        and (
            face_tracking_config.get("alignment_shadow_recording_enabled", False)
            or os.environ.get("BANGBOO_FACE_ALIGNMENT_SHADOW") == "1"
        )
    )
    shadow_path = os.environ.get("BANGBOO_FACE_ALIGNMENT_CSV")
    if not shadow_path:
        shadow_path = str(runtime / "logs" / "face-alignment-full-load.csv")
    alignment_recorder = (
        BufferedFaceAlignmentRecorder(
            shadow_path,
            max_samples=int(
                face_tracking_config.get("alignment_shadow_max_samples", 200000)
            ),
            background_cpu=int(realtime["preheat_cpu"]) if realtime else None,
            background_nice=(
                int(realtime.get("preheat_nice", 10)) if realtime else 10
            ),
        )
        if shadow_enabled else None
    )
    if alignment_recorder is not None:
        print(
            f"[physical-output] face alignment shadow CSV buffered path={shadow_path}",
            flush=True,
        )
    scheduling = current_thread_schedule()
    physical_realtime_active = not bool(realtime)
    if realtime:
        # Pin only the main output thread now. It remains SCHED_OTHER while the
        # in-process preheater is alive, so heavy parsing can never inherit RR35.
        scheduling = apply_current_thread_schedule(
            "physical-output",
            cpu=int(realtime["physical_output_cpu"]),
            policy="other",
            priority=0,
            strict=bool(realtime.get("strict", True)),
        )
    ear_filter = EarTrajectoryLowPass(
        float(output_config.get("ear_filter_seconds", 0.04)),
        (float(output_config.get("ear_max_velocity_deg_s", 120.0))
         if output_config.get("ear_velocity_limit_enabled", False) else None),
        (float(output_config.get("ear_max_acceleration_deg_s2", 600.0))
         if output_config.get("ear_acceleration_limit_enabled", False) else None),
        float(output_config.get("ear_filter_max_step_seconds", 0.02)),
    )
    display_period = 1.0 / float(output_config["display_publish_fps"])
    gaze_period = 1.0 / float(output_config.get("gaze_publish_fps", 30.0))
    next_display = next_gaze = 0.0
    last_display = None
    last_display_snapshot = None
    neck_tracking_error_state = {
        "valid": False,
        "active": False,
        "status": "hardware_output_disabled",
    }
    next_body_arm_retry = 0.0
    next_snapshot = 0.0
    next_deadline = time.monotonic()
    preheater = _ActionLibraryPreheater(
        library,
        player,
        stop_event,
        on_complete=lambda statistics: setattr(
            head_velocity_limiter, "authored_statistics", statistics
        ),
        realtime=realtime,
    )
    preheater.start()
    try:
        while not stop_event.is_set():
            started = time.monotonic()
            if not physical_realtime_active and preheater.snapshot()["status"] == "complete":
                scheduling = apply_current_thread_schedule(
                    "physical-output",
                    cpu=int(realtime["physical_output_cpu"]),
                    policy=str(realtime["physical_output_policy"]),
                    priority=int(realtime["physical_output_priority"]),
                    strict=bool(realtime.get("strict", True)),
                )
                physical_realtime_active = True
            decision = decision_reader.latest()
            perception = perception_reader.latest()
            apply_actual_pose = (
                publisher.latest_actual_head_pose() if publisher is not None else None
            )
            face_attention.update_from_perception(
                perception,
                started,
                actual_pose_lookup=(
                    publisher.actual_head_pose_at if publisher is not None else None
                ),
                apply_actual_pose=apply_actual_pose,
                require_actual_pose=require_actual_pose,
            )
            alignment_event = face_attention.take_alignment_shadow_event()
            decision_age = started - float(decision.get("monotonic_at", started))
            requested = decision.get("action_code", "M4U0I0E1")
            requested_variant = decision.get("motion_variant")
            if decision_age > float(output_config["stale_decision_seconds"]):
                requested = "COMMAND_STOP"
                requested_variant = None
            requested_ready = preheater.is_ready(requested)
            if requested_ready:
                player.request(requested, started, requested_variant)
            else:
                preheater.prioritize(requested)
                if player.code is None:
                    player.request(IDLE_MOTION_CODE, started)
            sample = player.sample(started)
            if alignment_event is not None and alignment_recorder is not None:
                alignment_event.update({
                    "action": sample.get("code"),
                    "phase": sample.get("phase"),
                    "frame": sample.get("frame"),
                })
                alignment_recorder.submit(alignment_event)
            motion_touch_area = str(
                decision.get("motion_touch_area", decision.get("touch_area", "none"))
            )
            attended_joints, face_tracking_state = face_attention.apply(
                sample["joints"],
                sample,
                started,
                touch_area=motion_touch_area,
            )
            gaze = eye_gaze.update(face_tracking_state, sample, now=started)
            gaze_payload = gaze_command(gaze)
            interaction_joints, touch_interaction_state = touch_interaction.apply(
                attended_joints,
                sample,
                started,
                touch_area=motion_touch_area,
            )
            limited_joints, head_velocity_state = head_velocity_limiter.apply(
                interaction_joints,
                started,
                action_code=sample.get("code"),
            )
            face_attention.commit_output_pose(limited_joints, started)
            player.commit_output_pose(limited_joints, started)
            targets = physical_targets(
                limited_joints,
                float(output_config["ear_transition_seconds"]),
                player.last_velocity,
                player.last_acceleration,
            )
            raw_ears = dict(targets["ears"])
            filtered_ears, filtered_velocities, filtered_accelerations = ear_filter.update(
                raw_ears,
                targets["ear_velocities_deg_s"],
                targets["ear_accelerations_deg_s2"],
                started,
                bypass=requested in {"COMMAND_STOP", "SAFETY_OVERRIDE"},
            )
            targets["raw_continuous_ears"] = raw_ears
            targets["ears"] = filtered_ears
            targets["ear_velocities_deg_s"] = filtered_velocities
            targets["ear_accelerations_deg_s2"] = filtered_accelerations
            targets["ear_payload"] = ear_payload(
                filtered_ears, float(output_config["ear_transition_seconds"])
            )
            put_latest(ear_target_queue, {
                "ears": targets["ears"],
                "velocities": targets["ear_velocities_deg_s"],
                "accelerations": targets["ear_accelerations_deg_s2"],
                "raw_ears": raw_ears,
                "generated_at": started,
                "source_timestamp_ns": time.monotonic_ns(),
                "action": sample.get("code"),
                "phase": sample.get("phase"),
                "frame": sample.get("frame"),
            })
            display = display_frame(library, sample)
            command = display_command(display)
            audio_code = sample.get("audio_code") or sample.get("code")
            assets = library.actions.get(audio_code)
            audio = assets.music[0] if assets and assets.music else None
            audio_command, audio_timing = audio_trigger.update(sample, audio, now=started)

            if publisher:
                publisher.send("body", targets["body_payload"])
                # The default idle action is streamed immediately at startup; it
                # must not arm the motors. A real Agent action explicitly arms once.
                if sample.get("code") not in {
                    IDLE_MOTION_CODE, "COMMAND_STOP", "SAFETY_OVERRIDE"
                } and started >= next_body_arm_retry:
                    publisher.send("body_control", "mit_on")
                    next_body_arm_retry = started + float(
                        output_config.get("body_arm_retry_seconds", 0.5))
                if command and started >= next_display and command != last_display:
                    publisher.send("display", command)
                    last_display = command
                    last_display_snapshot = display_snapshot(display)
                    next_display = started + display_period
                if started >= next_gaze:
                    # The gaze stream intentionally includes repeated zeroes so
                    # a restarted ESP32 cannot retain a stale pupil offset.
                    publisher.send("gaze", gaze_payload)
                    next_gaze = started + gaze_period
                if audio_command:
                    publisher.send("speaker", audio_command)
                publisher.spin()

                actual_pose = publisher.latest_actual_head_pose()
                target_pose = (
                    {
                        "pitch": actual_pose["target_pitch"],
                        "roll": actual_pose["target_roll"],
                        "yaw": actual_pose["target_yaw"],
                    }
                    if actual_pose and actual_pose.get("tracking_target_valid")
                    else None
                )
                neck_tracking_error_state = neck_error_detector.update(
                    target_pose,
                    actual_pose,
                    actual_monotonic_at=(
                        actual_pose.get("monotonic_at") if actual_pose else None
                    ),
                    motor_state_normal=(
                        actual_pose.get("motor_state_normal")
                        if actual_pose else False
                    ),
                    now=time.monotonic(),
                )
                put_latest(neck_feedback_queue, neck_tracking_error_state)

            display_value = display_snapshot(display)
            legacy_expression = (
                str(display["path"]) if display and display["type"] == "image" else None)
            snapshot = {
                "schema_version": 1,
                "instance_id": config.get("_instance", {}).get("instance_id"),
                "hardware_enabled": bool(publisher),
                "requested_action": requested, "active_action": sample.get("code"),
                "requested_action_ready": requested_ready,
                "action_preheat": preheater.snapshot(),
                "scheduling": {
                    **scheduling,
                    "realtime_deferred_until_preheat_complete": bool(
                        realtime and not physical_realtime_active
                    ),
                },
                "requested_variant": requested_variant, "active_variant": sample.get("variant"),
                "phase": sample["phase"], "frame": sample["frame"], "fps": sample["fps"],
                "motion_path": sample["motion_path"], "expression_path": legacy_expression,
                "display": display_value,
                # A missing display frame must not erase the physical face.  Keep
                # the last successfully published expression until another valid
                # expression replaces it; motor safety remains independent.
                "effective_display": (
                    last_display_snapshot if display is None else display_value
                ),
                "display_retained": bool(display is None and last_display_snapshot),
                "display_clear_policy": "retain_last_valid",
                "audio_path": str(audio) if audio else None,
                "audio_timing": audio_timing,
                "environment_motion": sample["environment_motion"],
                "ear_trajectory": {
                    "interpolation": sample["trajectory_interpolation"],
                    "time_scale": round(float(sample["trajectory_time_scale"]), 6),
                    "bridge_active": sample["bridge_active"],
                    "bridge_duration_seconds": round(
                        float(sample["bridge_duration_seconds"]), 6),
                    "bridge_progress": round(float(sample["bridge_progress"]), 6),
                    "exit_phase_waiting": sample["exit_phase_waiting"],
                    "velocity_deg_s": {
                        name: round(value, 6) for name, value in
                        targets["ear_velocities_deg_s"].items()
                    },
                    "acceleration_deg_s2": {
                        name: round(value, 6) for name, value in
                        targets["ear_accelerations_deg_s2"].items()
                    },
                    "filter_seconds": float(output_config.get("ear_filter_seconds", 0.04)),
                },
                "idle_overlay": {
                    "active": sample["idle_overlay_active"],
                    "mix_weight": round(float(sample["idle_mix_weight"]), 6),
                    "idle_frame": sample["idle_frame"],
                    "source_speed_degrees_per_second": sample[
                        "source_speed_degrees_per_second"],
                    "terminal_hold_active": sample["terminal_hold_active"],
                    "terminal_hold_seconds": round(
                        float(sample["terminal_hold_seconds"]), 3),
                },
                "face_tracking": face_tracking_state,
                "actual_head_pose": (
                    publisher.actual_head_pose_snapshot(started)
                    if publisher is not None
                    else {
                        "enabled": False,
                        "status": "hardware_output_disabled",
                    }
                ),
                "neck_tracking_error": neck_tracking_error_state,
                "head_velocity_limit": head_velocity_state,
                "gaze": gaze,
                "touch_interaction": touch_interaction_state,
                "topics": {"body": output_config["body_topic"], "ears": output_config["ear_topic"],
                           "display": output_config["display_topic"],
                           "gaze": output_config["gaze_topic"],
                           "speaker": output_config["speaker_topic"]},
                "targets": targets, "decision_age_seconds": round(decision_age, 3),
                "updated_at": time.time(), "monotonic_at": started,
            }
            if started >= next_snapshot:
                snapshot["ear_stream"] = ear_snapshot_reader.latest()
                snapshot_sink.submit(snapshot, started)
                next_snapshot = started + 0.2
            next_deadline += period
            completed_at = time.monotonic()
            if completed_at > next_deadline + period:
                # Skip obsolete deadlines; never burst historical motor targets.
                next_deadline = completed_at
            stop_event.wait(max(0.0, next_deadline - completed_at))
    finally:
        preheater.close()
        decision_reader.close()
        perception_reader.close()
        ear_snapshot_reader.close()
        snapshot_sink.close()
        if alignment_recorder is not None:
            summary = alignment_recorder.close()
            print(
                "[physical-output] face alignment shadow CSV written "
                f"path={summary['path']} samples={summary['samples']} "
                f"dropped={summary['queue_dropped']} invalid={summary['invalid']}",
                flush=True,
            )
        if publisher:
            try:
                publisher.send("speaker", "stop")
                publisher.send("gaze", gaze_command(None))
            finally:
                publisher.close()
