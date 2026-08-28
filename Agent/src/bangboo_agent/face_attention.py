from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .face_geometry import (
    face_target_point,
    screen_aim_error_degrees,
    screen_top_and_normal,
    solve_screen_aim,
)
from .motion import JOINT_LIMITS, JOINT_NAMES


PITCH_INDEX = JOINT_NAMES.index("pitch_link")
ROLL_INDEX = JOINT_NAMES.index("roll_link")
YAW_INDEX = JOINT_NAMES.index("yaw_link")
ALL_ACTION_CODES = tuple(
    f"M{m}U{u}I{i}E{e}"
    for m in range(1, 5)
    for u in range(2)
    for i in range(2)
    for e in range(2)
)
SAFE_TOUCH_TRACKING_AREAS = frozenset({"belly", "hand_left", "hand_right"})
URGENT_CODES = frozenset({"SAFETY_OVERRIDE", "COMMAND_STOP"})
M1_TAIL_STRENGTH = 0.40
M1_TAIL_START_FRACTION = 0.80
M1_TAIL_FULL_FRACTION = 0.90
# About half a second at the authored BVH rate (approximately 24 FPS).
FACE_LOCK_WINDOW_MARGIN_FRAMES = 12.0
# Perception is accepted for at most 0.75 seconds by default. Keeping a longer
# command history lets us reconstruct the head pose at the camera capture time.
DEFAULT_COMMAND_POSE_HISTORY_SECONDS = 5.0
ENVIRONMENT_GAZE_ACTION_CODES = frozenset(
    {
        *(f"M1U{u}I{i}E{e}" for u in range(2) for i in range(2) for e in range(2)),
        "M2U1I0E1",
    }
)
# Observation performances normally redirect their authored head target to the
# detected face for the complete motion. Gentle search and both shy actions are
# deliberately excluded so their authored look-away beats remain visible.
OBSERVATION_CONTINUOUS_FACE_CODES = frozenset(
    {
        "M1U0I0E0",
        "M1U0I0E1",
        "M1U0I1E1",
        "M1U1I0E0",
        "M1U1I0E1",
        "M2U1I0E1",
    }
)
MOTION_PHASES = frozenset({"once", "entry", "loop", "exit"})


@dataclass(frozen=True)
class FaceTrackingPolicy:
    mode: str
    strength: float = 0.0
    authored_yaw_degrees: float = 0.0
    touch_areas: frozenset[str] = frozenset()


@dataclass(frozen=True)
class AttentionWindow:
    phase: str
    enter_start: float
    enter_end: float
    exit_start: float | None
    exit_end: float | None
    strength: float


@dataclass(frozen=True)
class EyeGazeOffset:
    """Independent per-eye offsets in the 640x262 face-canvas coordinate system."""

    left_x: float = 0.0
    left_y: float = 0.0
    right_x: float = 0.0
    right_y: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "left_x": round(float(self.left_x), 3),
            "left_y": round(float(self.left_y), 3),
            "right_x": round(float(self.right_x), 3),
            "right_y": round(float(self.right_y), 3),
        }


class EyeGazeController:
    """Choose face-lock, authored-look, or centred per-eye canvas offsets."""

    def __init__(self, config: dict | None = None):
        values = config or {}
        self.enabled = bool(values.get("enabled", True)) and bool(
            values.get("gaze_enabled", True)
        )
        self.max_x_pixels = max(
            0.0, float(values.get("gaze_max_x_pixels", 48.0))
        )
        self.max_y_pixels = max(
            0.0, float(values.get("gaze_max_y_pixels", 22.0))
        )
        self.max_yaw_degrees = max(
            1e-9, float(values.get("max_yaw_degrees", 25.0))
        )
        self.max_pitch_degrees = max(
            1e-9, float(values.get("max_pitch_degrees", 22.0))
        )
        self.face_full_weight = max(
            1e-9, float(values.get("gaze_face_full_weight", 0.4))
        )
        self.environment_x_gain = max(
            0.0, float(values.get("gaze_environment_x_gain", 1.4))
        )
        self.environment_y_gain = max(
            0.0, float(values.get("gaze_environment_y_gain", 0.7))
        )
        self.environment_max_x_pixels = max(
            0.0, float(values.get("gaze_environment_max_x_pixels", 18.0))
        )
        self.environment_max_y_pixels = max(
            0.0, float(values.get("gaze_environment_max_y_pixels", 10.0))
        )
        self.smoothing_seconds = max(
            0.0, float(values.get("gaze_smoothing_seconds", 0.18))
        )
        self._smoothed_offset = np.zeros(4, dtype=np.float64)
        self._last_update_at: float | None = None

    def update(
        self,
        face_tracking: dict | None,
        sample: dict | None = None,
        *,
        now: float | None = None,
    ) -> dict:
        state = face_tracking if isinstance(face_tracking, dict) else {}
        motion = sample if isinstance(sample, dict) else {}
        code = str(motion.get("code") or state.get("action_code") or "")
        phase = str(motion.get("phase") or "")
        mode = str(state.get("mode") or "")
        safety_center = (
            code in URGENT_CODES
            or phase in {"safe", "unavailable"}
            or mode in {"safety_off", "disabled"}
        )
        tracking_active = bool(state.get("active")) or (
            mode in {
                "search-turn-to-face",
                "search-face-lock",
            }
            and float(state.get("weight", 0.0)) > 0.0
        )
        gaze_active = bool(state.get("gaze_active", tracking_active))
        face_eligible = (
            self.enabled
            and not safety_center
            and gaze_active
            and mode != "search-away"
            and bool(state.get("enabled", True))
        )
        source = "center"
        face_gain = 0.0
        authored_pitch = 0.0
        authored_yaw = 0.0
        authored_x = 0.0
        authored_y = 0.0
        weight = 0.0
        environment_action = code in ENVIRONMENT_GAZE_ACTION_CODES

        if face_eligible:
            weight = float(
                np.clip(
                    state.get("gaze_weight", state.get("weight", 0.0)),
                    0.0,
                    1.0,
                )
            )
            target_gain = float(np.clip(state.get("target_gain", 1.0), 0.0, 1.0))
            yaw = float(
                state.get(
                    "gaze_target_yaw_degrees",
                    state.get("target_yaw_degrees", 0.0),
                )
            )
            pitch = float(
                state.get(
                    "gaze_target_pitch_degrees",
                    state.get("target_pitch_degrees", 0.0),
                )
            )
            if not all(
                math.isfinite(value) for value in (weight, target_gain, yaw, pitch)
            ):
                weight = target_gain = yaw = pitch = 0.0
                face_eligible = False
            policy_gain = (
                weight / target_gain
                if target_gain > 1e-9
                else 0.0
            )
            face_gain = target_gain * _smoothstep(
                float(np.clip(policy_gain / self.face_full_weight, 0.0, 1.0))
            )
            x = float(
                np.clip(
                    -yaw / self.max_yaw_degrees * self.max_x_pixels * face_gain,
                    -self.max_x_pixels,
                    self.max_x_pixels,
                )
            )
            y = float(
                np.clip(
                    -pitch / self.max_pitch_degrees * self.max_y_pixels * face_gain,
                    -self.max_y_pixels,
                    self.max_y_pixels,
                )
            )
            if face_eligible:
                source = "face"
                offset = EyeGazeOffset(x, y, x, y)
            else:
                offset = EyeGazeOffset()
        elif self.enabled and not safety_center and environment_action:
            joints = np.asarray(motion.get("joints", ()), dtype=np.float64)
            if joints.shape == (len(JOINT_NAMES),) and np.isfinite(joints).all():
                authored_pitch = math.degrees(float(joints[PITCH_INDEX]))
                authored_yaw = math.degrees(float(joints[YAW_INDEX]))
                authored_x = float(
                    np.clip(
                        -authored_yaw * self.environment_x_gain,
                        -self.environment_max_x_pixels,
                        self.environment_max_x_pixels,
                    )
                )
                authored_y = float(
                    np.clip(
                        -authored_pitch * self.environment_y_gain,
                        -self.environment_max_y_pixels,
                        self.environment_max_y_pixels,
                    )
                )
                source = "authored"
                offset = EyeGazeOffset(
                    authored_x, authored_y, authored_x, authored_y
                )
            else:
                offset = EyeGazeOffset()
        else:
            weight = 0.0
            offset = EyeGazeOffset()

        target = np.asarray(
            (offset.left_x, offset.left_y, offset.right_x, offset.right_y),
            dtype=np.float64,
        )
        timestamp = (
            float(now)
            if now is not None and math.isfinite(float(now))
            else None
        )
        immediate = (
            not self.enabled
            or safety_center
            or self.smoothing_seconds <= 0.0
            or timestamp is None
        )
        if immediate:
            self._smoothed_offset = target.copy()
            self._last_update_at = timestamp
        elif self._last_update_at is None:
            # A new controller starts at centred eyes and approaches its first
            # live target on subsequent output ticks.
            self._last_update_at = timestamp
        else:
            dt = max(timestamp - self._last_update_at, 0.0)
            self._last_update_at = timestamp
            alpha = 1.0 - math.exp(-dt / self.smoothing_seconds)
            self._smoothed_offset += alpha * (
                target - self._smoothed_offset
            )

        smoothed = EyeGazeOffset(*self._smoothed_offset)
        values = smoothed.as_dict()
        target_values = offset.as_dict()
        smoothing_active = bool(
            np.max(np.abs(self._smoothed_offset - target)) >= 0.0005
        )
        return {
            "enabled": self.enabled,
            "active": bool(
                self.enabled
                and any(abs(value) >= 0.0005 for value in values.values())
            ),
            "source": source,
            "coordinate_system": "face_canvas_pixels_x_right_y_down",
            "max_x_pixels": self.max_x_pixels,
            "max_y_pixels": self.max_y_pixels,
            "smoothing_seconds": self.smoothing_seconds,
            "smoothing_active": smoothing_active,
            "source_weight": round(face_gain if source == "face" else 0.0, 6),
            "face_gain": round(face_gain if source == "face" else 0.0, 6),
            "gaze_weight": round(weight if source == "face" else 0.0, 6),
            "environment_action": environment_action,
            "environment_x_gain": self.environment_x_gain,
            "environment_y_gain": self.environment_y_gain,
            "environment_max_x_pixels": self.environment_max_x_pixels,
            "environment_max_y_pixels": self.environment_max_y_pixels,
            "authored_pitch_degrees": round(authored_pitch, 4),
            "authored_yaw_degrees": round(authored_yaw, 4),
            "authored_x_pixels": round(authored_x, 3),
            "authored_y_pixels": round(authored_y, 3),
            **{
                f"target_{name}": value
                for name, value in target_values.items()
            },
            **values,
        }


def _off() -> FaceTrackingPolicy:
    return FaceTrackingPolicy("off")


# Every logical action is deliberately present. "off" is a semantic decision,
# not a fallback for a forgotten action.
ACTION_POLICIES: dict[str, FaceTrackingPolicy] = {
    # M1 policy modes also preserve the pre-expansion pupil schedule. The six
    # continuous observation head overrides are applied separately in apply().
    "M1U0I0E0": FaceTrackingPolicy("tail", M1_TAIL_STRENGTH, 0.25),
    "M1U0I0E1": FaceTrackingPolicy("discovery_lock", 1.0, 0.25),
    "M1U0I1E0": FaceTrackingPolicy("gentle_search", 1.0, -10.0),
    "M1U0I1E1": FaceTrackingPolicy("window", 1.0, -10.0),
    "M1U1I0E0": FaceTrackingPolicy("cautious_lock", 1.0, 0.25),
    "M1U1I0E1": FaceTrackingPolicy("nervous_release", 1.0, 0.25),
    "M1U1I1E0": FaceTrackingPolicy("shy_peek", 1.0, 0.25),
    "M1U1I1E1": FaceTrackingPolicy("shy_initiation", 1.0, 0.25),
    # M2: direct responses. Low-intensity actions use short windows; shy
    # actions preserve authored look-away beats instead of staring continuously.
    # Source confirmation is an observation action and follows the face.
    "M2U0I0E0": FaceTrackingPolicy("window", 0.65, -10.0),
    "M2U0I0E1": FaceTrackingPolicy("window", 0.70, -10.0),
    "M2U0I1E0": FaceTrackingPolicy("window", 1.0, -10.0),
    "M2U0I1E1": FaceTrackingPolicy("response_loop", 0.90, 0.0),
    "M2U1I0E0": FaceTrackingPolicy("angry_response", 0.90, 0.0),
    "M2U1I0E1": FaceTrackingPolicy("observation_face", 1.0, 0.25),
    "M2U1I1E0": FaceTrackingPolicy("cautious_response", 0.75, -10.0),
    "M2U1I1E1": FaceTrackingPolicy("shy_window", 0.50, -10.0),
    # M3: physical contact owns the performance. Only two positive/shy loop
    # phases get low-weight glances, and never while the head itself is touched.
    "M3U0I0E0": _off(),
    "M3U0I0E1": _off(),
    "M3U0I1E0": _off(),
    "M3U0I1E1": FaceTrackingPolicy(
        "touch_companion", 0.35, 0.0, SAFE_TOUCH_TRACKING_AREAS
    ),
    "M3U1I0E0": _off(),
    "M3U1I0E1": _off(),
    "M3U1I1E0": FaceTrackingPolicy(
        "touch_shy", 0.30, 0.0, SAFE_TOUCH_TRACKING_AREAS
    ),
    "M3U1I1E1": _off(),
    # M4: ordinary idle stays calmly attentive; uneasy idle checks the user
    # intermittently. Sleep and bored rest remain fully authored. Half-awake,
    # companion and peek actions keep their more specific semantic windows.
    "M4U0I0E0": _off(),
    "M4U0I0E1": FaceTrackingPolicy("idle_face", 1.0, 0.0),
    "M4U0I1E0": FaceTrackingPolicy("half_awake", 0.45, 10.0),
    "M4U0I1E1": FaceTrackingPolicy("quiet_companion", 0.65, 0.0),
    "M4U1I0E0": _off(),
    "M4U1I0E1": FaceTrackingPolicy("uneasy_idle", 0.45, 0.0),
    "M4U1I1E0": FaceTrackingPolicy("peek", 0.55, -10.0),
    "M4U1I1E1": FaceTrackingPolicy("hesitant_companion", 0.45, 0.0),
}

if set(ACTION_POLICIES) != set(ALL_ACTION_CODES):
    raise RuntimeError("face attention policies must cover all 32 logical actions")


SOURCE_NEUTRAL_YAW_DEGREES = 0.25
GUARDED_PEEK_AWAY_YAW_DEGREES = 5.25
NEW_M1_WINDOW_MODES = frozenset(
    {"discovery_lock", "cautious_lock", "nervous_release", "shy_peek"}
)
ABSOLUTE_FACE_TARGET_MODES = NEW_M1_WINDOW_MODES | {
    "angry_response",
    "idle_face",
    "shy_initiation",
}
NEW_M1_HEAD_WINDOWS = {
    "M1U0I0E1": (
        AttentionWindow("once", 62.0, 68.0, 72.0, 78.0, 0.35),
        AttentionWindow("once", 148.0, 164.0, None, None, 0.55),
    ),
    "M1U1I0E0": (
        AttentionWindow("once", 56.0, 83.0, None, None, 0.75),
    ),
    "M1U1I0E1": (
        AttentionWindow("exit", 0.0, 12.0, None, None, 0.55),
    ),
    "M1U1I1E0": (
        AttentionWindow("once", 13.0, 16.0, 20.0, 23.0, 0.12),
        AttentionWindow("once", 33.0, 36.0, 40.0, 43.0, 0.12),
        AttentionWindow("once", 55.0, 58.0, 62.0, 65.0, 0.12),
        AttentionWindow("once", 80.0, 83.0, 88.0, 91.0, 0.12),
        AttentionWindow("once", 101.0, 104.0, 109.0, 112.0, 0.12),
        AttentionWindow("once", 119.0, 122.0, 127.0, 130.0, 0.12),
        AttentionWindow("once", 140.0, 158.0, None, None, 0.35),
    ),
}
NEW_M1_GAZE_WINDOWS = {
    "M1U0I0E1": (
        AttentionWindow("once", 58.0, 64.0, 74.0, 80.0, 0.40),
        AttentionWindow("once", 144.0, 154.0, None, None, 0.40),
    ),
    "M1U1I0E0": (
        AttentionWindow("once", 50.0, 64.0, None, None, 0.40),
    ),
    "M1U1I0E1": (
        AttentionWindow("exit", 0.0, 5.0, None, None, 0.40),
    ),
    "M1U1I1E0": (
        AttentionWindow("once", 12.0, 14.0, 21.0, 23.0, 0.28),
        AttentionWindow("once", 32.0, 34.0, 41.0, 43.0, 0.28),
        AttentionWindow("once", 54.0, 56.0, 63.0, 65.0, 0.28),
        AttentionWindow("once", 79.0, 81.0, 89.0, 91.0, 0.28),
        AttentionWindow("once", 100.0, 102.0, 110.0, 112.0, 0.28),
        AttentionWindow("once", 118.0, 120.0, 128.0, 130.0, 0.28),
        AttentionWindow("once", 136.0, 150.0, None, None, 0.40),
    ),
}
SOURCE_TURN_RANGES = {
    ("M1U0I1E1", "once"): (
        (10.0, 27.0),
        (103.0, 120.0),
        (130.0, 147.0),
        (223.0, 240.0),
    ),
    ("M2U0I0E0", "once"): ((80.0, 95.0), (125.0, 140.0)),
    ("M2U0I0E1", "once"): ((80.0, 100.0), (130.0, 171.0)),
    ("M2U1I1E1", "once"): ((0.0, 9.0),),
    ("M4U1I1E0", "once"): ((106.0, 152.0), (316.0, 459.0)),
}


def _smoothstep(value: float) -> float:
    value = min(max(float(value), 0.0), 1.0)
    return value * value * (3.0 - 2.0 * value)


def _ramp(frame: float, start: float, end: float) -> float:
    if end <= start:
        return 1.0 if frame >= end else 0.0
    return _smoothstep((frame - start) / (end - start))


def _window_weight(
    frame: float,
    enter_start: float,
    enter_end: float,
    exit_start: float,
    exit_end: float,
) -> float:
    enter_start = max(0.0, enter_start - FACE_LOCK_WINDOW_MARGIN_FRAMES)
    exit_end += FACE_LOCK_WINDOW_MARGIN_FRAMES
    if frame < enter_start or frame > exit_end:
        return 0.0
    if frame <= enter_end:
        return _ramp(frame, enter_start, enter_end)
    if frame < exit_start:
        return 1.0
    return 1.0 - _ramp(frame, exit_start, exit_end)


def _deadband_target(current: float, requested: float, deadband: float) -> float:
    if abs(float(requested) - float(current)) <= deadband:
        return float(current)
    return float(requested)


def _critical_damped_step(
    current: float,
    velocity: float,
    target: float,
    dt: float,
    smoothing_seconds: float,
    max_speed: float,
) -> tuple[float, float]:
    if smoothing_seconds <= 0.0:
        return float(target), 0.0
    if dt <= 0.0:
        return float(current), float(velocity)

    omega = 2.0 / smoothing_seconds
    error = float(current) - float(target)
    coefficient = float(velocity) + omega * error
    decay = math.exp(-omega * dt)
    next_error = (error + coefficient * dt) * decay
    next_velocity = (float(velocity) - omega * coefficient * dt) * decay
    candidate = float(target) + next_error

    max_delta = max(0.0, float(max_speed)) * dt
    delta = float(np.clip(candidate - float(current), -max_delta, max_delta))
    next_value = float(current) + delta
    if abs(candidate - float(current)) > max_delta + 1e-12:
        next_velocity = delta / dt
    next_velocity = float(
        np.clip(next_velocity, -max(0.0, max_speed), max(0.0, max_speed))
    )

    before = float(target) - float(current)
    after = float(target) - next_value
    if before != 0.0 and before * after <= 0.0:
        return float(target), 0.0
    return next_value, next_velocity


def _attention_window_strength(
    windows: tuple[AttentionWindow, ...],
    sample: dict,
) -> float:
    phase = str(sample.get("phase") or "")
    frame = float(sample.get("frame") or 0.0)
    strengths = []
    for window in windows:
        if phase != window.phase:
            continue
        if window.exit_start is None or window.exit_end is None:
            weight = _ramp(
                frame,
                max(
                    0.0,
                    window.enter_start - FACE_LOCK_WINDOW_MARGIN_FRAMES,
                ),
                window.enter_end,
            )
        else:
            weight = _window_weight(
                frame,
                window.enter_start,
                window.enter_end,
                window.exit_start,
                window.exit_end,
            )
        strengths.append(window.strength * weight)
    return max(strengths, default=0.0)


def _new_m1_head_weight(sample: dict) -> float:
    code = str(sample.get("code") or "")
    return _attention_window_strength(NEW_M1_HEAD_WINDOWS.get(code, ()), sample)


def _new_m1_gaze_weight(sample: dict) -> float:
    code = str(sample.get("code") or "")
    return _attention_window_strength(NEW_M1_GAZE_WINDOWS.get(code, ()), sample)


def _segment_fade_out(frame: float, frame_count: int) -> float:
    if frame_count <= 1:
        return 0.0
    return 1.0 - _smoothstep(frame / (frame_count - 1))


def _m1_tail_weight(sample: dict) -> float:
    phase = str(sample.get("phase") or "")
    frame = float(sample.get("frame") or 0.0)
    frame_count = int(sample.get("frame_count") or 0)
    if phase == "once":
        if frame_count <= 1:
            return 0.0
        last_frame = float(frame_count - 1)
        return _ramp(
            frame,
            max(
                0.0,
                last_frame * M1_TAIL_START_FRACTION
                - FACE_LOCK_WINDOW_MARGIN_FRAMES,
            ),
            last_frame * M1_TAIL_FULL_FRACTION,
        )
    if phase == "exit":
        if frame_count <= 1:
            return 0.0
        return _ramp(frame, 0.0, min(float(frame_count - 1) * 0.25, 12.0))
    return 0.0


def _shy_initiation_weight(sample: dict) -> float:
    """Keep the authored shy-away performance, then lock the final invitation."""
    if sample.get("phase") != "once":
        return 0.0
    return _ramp(float(sample.get("frame") or 0.0), 219.0, 240.0)


def _m1_invitation_weight(sample: dict) -> float:
    if sample.get("phase") != "once":
        return 0.0
    frame = float(sample.get("frame") or 0.0)
    return max(
        _window_weight(frame, 10.0, 27.0, 103.0, 120.0),
        _window_weight(frame, 130.0, 147.0, 223.0, 240.0),
    )


def _in_ranges(frame: float, ranges: tuple[tuple[float, float], ...]) -> bool:
    return any(start <= frame <= end for start, end in ranges)


def _source_yaw_engagement(
    source_yaw: float,
    policy: FaceTrackingPolicy,
    away_yaw_degrees: float = SOURCE_NEUTRAL_YAW_DEGREES,
) -> float:
    source_degrees = math.degrees(float(source_yaw))
    span = away_yaw_degrees - policy.authored_yaw_degrees
    if abs(span) < 1e-9:
        return 1.0
    return float(
        np.clip(
            (away_yaw_degrees - source_degrees) / span,
            0.0,
            1.0,
        )
    )


def _base_policy_weight(policy: FaceTrackingPolicy, sample: dict) -> float:
    code = str(sample.get("code") or "")
    phase = str(sample.get("phase") or "")
    frame = float(sample.get("frame") or 0.0)
    frame_count = int(sample.get("frame_count") or 0)
    if phase in {"safe", "unavailable"} or policy.mode == "off":
        return 0.0

    if policy.mode in NEW_M1_WINDOW_MODES:
        return _new_m1_head_weight(sample)
    if policy.mode == "shy_initiation":
        return _shy_initiation_weight(sample)
    if policy.mode == "angry_response":
        return 1.0
    if policy.mode in {"idle_face", "uneasy_idle"}:
        return 1.0 if phase in MOTION_PHASES else 0.0
    if code == "M1U0I1E1":
        return max(
            _m1_invitation_weight(sample),
            M1_TAIL_STRENGTH * _m1_tail_weight(sample),
        )
    if code.startswith("M1"):
        return _m1_tail_weight(sample)
    if code == "M2U0I0E0" and phase == "once":
        return _window_weight(frame, 80.0, 95.0, 125.0, 140.0)
    if code == "M2U0I0E1" and phase == "once":
        return _window_weight(frame, 80.0, 100.0, 130.0, 171.0)
    if code == "M2U0I1E0" and phase == "once":
        return _window_weight(frame, 40.0, 64.0, 145.0, 194.0)
    if code == "M2U0I1E1":
        if phase in {"entry", "loop"}:
            return 1.0
        if phase == "exit":
            return _segment_fade_out(frame, frame_count)
    if code == "M2U1I1E0":
        if phase == "entry":
            return max(
                _window_weight(frame, 0.0, 13.0, 31.0, 36.0),
                _window_weight(frame, 48.0, 48.0, 68.0, 72.0),
                _ramp(frame, 87.0, max(frame_count - 1, 87.0)),
            )
        if phase == "loop":
            return 1.0
        if phase == "exit":
            return _segment_fade_out(frame, frame_count)
    if code == "M2U1I1E1" and phase == "once":
        # A flustered response acknowledges the user, then deliberately breaks
        # eye contact for the majority of the authored performance.
        return _window_weight(frame, 0.0, 9.0, 50.0, 80.0)
    if code == "M3U0I1E1" and phase == "loop":
        return 1.0
    if code == "M3U1I1E0" and phase == "loop":
        return 1.0
    if code == "M4U0I1E0" and phase == "exit":
        return _window_weight(frame, 43.0, 48.0, 55.0, 67.0)
    if code == "M4U0I1E1" and phase == "loop":
        return 1.0
    if code == "M4U1I1E0" and phase == "once":
        return max(
            _window_weight(frame, 106.0, 115.0, 116.0, 152.0),
            _window_weight(frame, 316.0, 325.0, 326.0, 459.0),
        )
    if code == "M4U1I1E1" and phase == "loop":
        return 1.0
    return 0.0


def _policy_weight(
    policy: FaceTrackingPolicy,
    sample: dict,
    source_yaw: float,
) -> float:
    nominal = _base_policy_weight(policy, sample)
    if nominal <= 0.0:
        return 0.0
    code = str(sample.get("code") or "")
    phase = str(sample.get("phase") or "")
    frame = float(sample.get("frame") or 0.0)

    if code == "M2U1I1E0":
        if phase == "entry":
            first_window_end = 36.0 + FACE_LOCK_WINDOW_MARGIN_FRAMES
            second_window_start = max(
                0.0, 48.0 - FACE_LOCK_WINDOW_MARGIN_FRAMES
            )
            second_window_end = 72.0 + FACE_LOCK_WINDOW_MARGIN_FRAMES
            final_window_start = max(
                0.0, 87.0 - FACE_LOCK_WINDOW_MARGIN_FRAMES
            )
            if 0.0 <= frame <= 13.0 or 31.0 < frame <= first_window_end:
                return _source_yaw_engagement(source_yaw, policy)
            if 13.0 < frame <= 31.0:
                return 1.0
            if (
                second_window_start <= frame <= second_window_end
                or frame >= final_window_start
            ):
                return _source_yaw_engagement(
                    source_yaw, policy, GUARDED_PEEK_AWAY_YAW_DEGREES
                )
            return 0.0
        if phase == "loop":
            return _source_yaw_engagement(
                source_yaw, policy, GUARDED_PEEK_AWAY_YAW_DEGREES
            )
        if phase == "exit":
            return nominal * _source_yaw_engagement(
                source_yaw, policy, GUARDED_PEEK_AWAY_YAW_DEGREES
            )

    ranges = SOURCE_TURN_RANGES.get((code, phase), ())
    if _in_ranges(frame, ranges):
        engagement = _source_yaw_engagement(source_yaw, policy)
        if code.startswith("M1"):
            return max(
                engagement,
                M1_TAIL_STRENGTH * _m1_tail_weight(sample),
            )
        return engagement
    return nominal


def _observation_gaze_weight(
    policy: FaceTrackingPolicy,
    sample: dict,
    source_yaw: float,
) -> float:
    """Return the pre-expansion pupil schedule for an observation action."""
    code = str(sample.get("code") or "")
    phase = str(sample.get("phase") or "")
    frame = float(sample.get("frame") or 0.0)
    if code not in ENVIRONMENT_GAZE_ACTION_CODES or phase not in MOTION_PHASES:
        return 0.0
    if policy.mode in NEW_M1_WINDOW_MODES:
        return _new_m1_gaze_weight(sample)
    if code == "M1U0I1E0":
        turn_start = max(0.0, 33.0 - FACE_LOCK_WINDOW_MARGIN_FRAMES)
        if phase == "once" and turn_start <= frame <= 141.0:
            return 1.0
        return M1_TAIL_STRENGTH * _m1_tail_weight(sample)
    if code == "M1U1I1E1":
        return M1_TAIL_STRENGTH * _m1_tail_weight(sample)
    if code == "M2U1I0E1":
        return 0.0
    return policy.strength * _policy_weight(policy, sample, source_yaw)


class FaceAttentionController:
    """Retarget selected authored head-motion windows to a base-frame face anchor."""

    def __init__(self, config: dict | None = None, *, random_seed: int = 7):
        values = config or {}
        self.enabled = bool(values.get("enabled", True))
        self.target_filter_seconds = max(
            0.0, float(values.get("target_filter_seconds", 0.35))
        )
        self.acquire_seconds = max(
            0.0, float(values.get("acquire_seconds", 0.25))
        )
        self.weight_smooth_seconds = max(
            0.0, float(values.get("weight_smooth_seconds", 0.20))
        )
        self.angle_smoothing_seconds = max(
            0.0, float(values.get("angle_smoothing_seconds", 0.45))
        )
        self.angle_deadband = math.radians(
            max(0.0, float(values.get("angle_deadband_degrees", 0.8)))
        )
        self.max_pitch_speed = math.radians(
            max(
                0.0,
                float(
                    values.get("max_pitch_speed_degrees_per_second", 30.0)
                ),
            )
        )
        self.max_yaw_speed = math.radians(
            max(
                0.0,
                float(values.get("max_yaw_speed_degrees_per_second", 45.0)),
            )
        )
        self.perception_ttl_seconds = max(
            0.05, float(values.get("perception_ttl_seconds", 0.75))
        )
        self.command_pose_history_seconds = max(
            self.perception_ttl_seconds,
            float(
                values.get(
                    "command_pose_history_seconds",
                    DEFAULT_COMMAND_POSE_HISTORY_SECONDS,
                )
            ),
        )
        self.max_pitch = math.radians(
            max(0.0, float(values.get("max_pitch_degrees", 22.0)))
        )
        self.max_yaw = math.radians(
            max(0.0, float(values.get("max_yaw_degrees", 25.0)))
        )
        self.max_blended_yaw = math.radians(
            max(0.0, float(values.get("max_blended_yaw_degrees", 0.0)))
        )
        self.camera_coordinate_frame = str(
            values.get("camera_coordinate_frame", "head_mounted_screen")
        )
        if self.camera_coordinate_frame not in {
            "fixed_robot_base",
            "head_mounted_screen",
        }:
            raise ValueError(
                "face_tracking.camera_coordinate_frame must be "
                "'fixed_robot_base' or 'head_mounted_screen'"
            )
        self.target_distance_meters = max(
            0.05, float(values.get("target_distance_meters", 0.65))
        )
        neutral_screen_top, _ = screen_top_and_normal(0.0, 0.0, 0.0)
        fixed_origin = np.asarray(
            values.get(
                "fixed_camera_origin_robot_base_m",
                neutral_screen_top,
            ),
            dtype=np.float64,
        )
        if fixed_origin.shape != (3,) or not np.isfinite(fixed_origin).all():
            raise ValueError(
                "face_tracking.fixed_camera_origin_robot_base_m must contain "
                "three finite values"
            )
        self.fixed_camera_origin = fixed_origin
        self._rng = np.random.default_rng(random_seed)
        self._last_sequence: int | None = None
        self._track_id: str | None = None
        self._commanded_pose_history: deque[
            tuple[float, float, float, float]
        ] = deque()
        self._spatial_anchor_valid = False
        self._spatial_anchor_pitch = 0.0
        self._spatial_anchor_yaw = 0.0
        self._capture_head_pitch = 0.0
        self._capture_head_roll = 0.0
        self._capture_head_yaw = 0.0
        self._capture_commanded_pitch: float | None = None
        self._capture_commanded_roll: float | None = None
        self._capture_commanded_yaw: float | None = None
        self._capture_pose_source = "unavailable"
        self._camera_ray_pitch = 0.0
        self._camera_ray_yaw = 0.0
        self._target_point_robot_base: np.ndarray | None = None
        self._target_solution_error_degrees: float | None = None
        self._target_solution_reachable = False
        self._target_pitch_saturated = False
        self._target_yaw_saturated = False
        self._filtered_pitch = 0.0
        self._filtered_yaw = 0.0
        self._last_filter_at: float | None = None
        self._follow_target_pitch = 0.0
        self._follow_target_yaw = 0.0
        self._followed_pitch = 0.0
        self._followed_yaw = 0.0
        self._follow_pitch_velocity = 0.0
        self._follow_yaw_velocity = 0.0
        self._last_angle_follow_at: float | None = None
        self._last_seen_at: float | None = None
        self._acquired_at: float | None = None
        self._latest_observation_visible = False
        self._capture_timestamp_exact = False
        self._capture_timestamp_source = "unavailable"
        self._capture_monotonic_at: float | None = None
        self._capture_age_seconds: float | None = None
        self._capture_pose_match_status = "unavailable"
        self._latest_alignment_shadow_event: dict | None = None
        self._last_exact_capture_monotonic_at: float | None = None
        self._last_apply_at: float | None = None
        self._current_weight = 0.0
        self._last_code: str | None = None
        self._gaze_phase = "face"
        self._gaze_phase_start = 0.0
        self._gaze_phase_duration = 1.0
        self._gaze_offset = np.zeros(2, dtype=np.float64)

    def commit_output_pose(self, joints: np.ndarray, now: float) -> None:
        """Record the final commanded head pose for capture-time interpolation."""
        pose = np.asarray(joints, dtype=np.float64)
        timestamp = float(now)
        if pose.shape != (len(JOINT_NAMES),) or not np.isfinite(pose).all():
            raise ValueError("face attention expects one finite seven-joint pose")
        if not math.isfinite(timestamp):
            raise ValueError("face attention expects a finite pose timestamp")

        sample = (
            timestamp,
            float(pose[PITCH_INDEX]),
            float(pose[ROLL_INDEX]),
            float(pose[YAW_INDEX]),
        )
        if self._commanded_pose_history and timestamp < self._commanded_pose_history[-1][0]:
            return
        if self._commanded_pose_history and timestamp == self._commanded_pose_history[-1][0]:
            self._commanded_pose_history[-1] = sample
        else:
            self._commanded_pose_history.append(sample)

        cutoff = timestamp - self.command_pose_history_seconds
        while (
            len(self._commanded_pose_history) > 1
            and self._commanded_pose_history[1][0] < cutoff
        ):
            self._commanded_pose_history.popleft()

    def _commanded_pose_at(
        self, captured_at: float, *, strict: bool = False
    ) -> tuple[float, float, float] | None:
        if not self._commanded_pose_history:
            return None if strict else (0.0, 0.0, 0.0)
        if captured_at < self._commanded_pose_history[0][0]:
            if strict:
                return None
            _, pitch, roll, yaw = self._commanded_pose_history[0]
            return pitch, roll, yaw
        if captured_at > self._commanded_pose_history[-1][0]:
            if strict:
                return None
            _, pitch, roll, yaw = self._commanded_pose_history[-1]
            return pitch, roll, yaw
        if captured_at == self._commanded_pose_history[0][0]:
            _, pitch, roll, yaw = self._commanded_pose_history[0]
            return pitch, roll, yaw
        if captured_at == self._commanded_pose_history[-1][0]:
            _, pitch, roll, yaw = self._commanded_pose_history[-1]
            return pitch, roll, yaw

        previous = self._commanded_pose_history[0]
        for following in tuple(self._commanded_pose_history)[1:]:
            if captured_at <= following[0]:
                duration = following[0] - previous[0]
                fraction = (
                    0.0 if duration <= 0.0 else (captured_at - previous[0]) / duration
                )
                pitch = previous[1] + fraction * (following[1] - previous[1])
                roll = previous[2] + fraction * (following[2] - previous[2])
                yaw = previous[3] + fraction * (following[3] - previous[3])
                return float(pitch), float(roll), float(yaw)
            previous = following
        _, pitch, roll, yaw = self._commanded_pose_history[-1]
        return pitch, roll, yaw

    def _clear_spatial_anchor(self, now: float) -> None:
        self._track_id = None
        self._spatial_anchor_valid = False
        self._spatial_anchor_pitch = 0.0
        self._spatial_anchor_yaw = 0.0
        self._capture_head_pitch = 0.0
        self._capture_head_roll = 0.0
        self._capture_head_yaw = 0.0
        self._capture_commanded_pitch = None
        self._capture_commanded_roll = None
        self._capture_commanded_yaw = None
        self._capture_pose_source = "unavailable"
        self._camera_ray_pitch = 0.0
        self._camera_ray_yaw = 0.0
        self._target_point_robot_base = None
        self._target_solution_error_degrees = None
        self._target_solution_reachable = False
        self._target_pitch_saturated = False
        self._target_yaw_saturated = False
        self._filtered_pitch = 0.0
        self._filtered_yaw = 0.0
        self._last_filter_at = None
        self._last_seen_at = None
        self._acquired_at = None
        self._latest_observation_visible = False
        self._capture_timestamp_exact = False
        self._capture_timestamp_source = "unavailable"
        self._capture_monotonic_at = None
        self._capture_age_seconds = None
        self._capture_pose_match_status = "unavailable"
        self._latest_alignment_shadow_event = None
        self._last_exact_capture_monotonic_at = None
        self._reset_angle_follower(float(now))

    def update_from_perception(
        self,
        snapshot: dict | None,
        now: float,
        *,
        actual_pose_lookup=None,
        apply_actual_pose: dict | None = None,
        require_actual_pose: bool = False,
    ) -> None:
        if not self.enabled or not isinstance(snapshot, dict):
            return
        try:
            sequence = int(snapshot.get("sequence"))
        except (TypeError, ValueError):
            return
        if sequence == self._last_sequence:
            return
        self._last_sequence = sequence
        self._latest_alignment_shadow_event = None
        self._latest_observation_visible = False

        try:
            captured = float(snapshot.get("monotonic_at"))
        except (TypeError, ValueError):
            return
        if not math.isfinite(captured) or float(now) - captured > self.perception_ttl_seconds:
            return
        line = snapshot.get("lines", {}).get("B", {})
        if not line.get("available") or line.get("stale"):
            return
        data = line.get("data")
        if not isinstance(data, dict):
            return
        target = data.get("face_target_screen")
        track_id = data.get("primary_user_track_id")
        if (
            not isinstance(target, dict)
            or not isinstance(track_id, str)
            or track_id in {"", "none"}
        ):
            return
        try:
            camera_ray_yaw = math.radians(float(target["azimuth_degrees"]))
            camera_ray_pitch = math.radians(float(target["elevation_degrees"]))
        except (KeyError, TypeError, ValueError):
            return
        if not math.isfinite(camera_ray_yaw) or not math.isfinite(camera_ray_pitch):
            return

        capture_meta = data.get("meta")
        timestamp_exact = bool(data.get("frame_timestamp_exact", False))
        timestamp_source = (
            str(capture_meta.get("frame_timestamp_source", "pi_video_frame_clock"))
            if isinstance(capture_meta, dict) and timestamp_exact
            else "receive_fallback"
        )
        capture_candidates = [data.get("frame_monotonic_at")]
        if isinstance(capture_meta, dict):
            capture_candidates.append(capture_meta.get("monotonic_at"))
        capture_candidates.append(captured)
        camera_captured = captured
        for capture_candidate in capture_candidates:
            try:
                candidate = float(capture_candidate)
            except (TypeError, ValueError):
                continue
            if math.isfinite(candidate):
                camera_captured = candidate
                break
        capture_age = float(now) - camera_captured
        if timestamp_exact and (
            capture_age < -0.05 or capture_age > self.perception_ttl_seconds
        ):
            self._capture_timestamp_exact = True
            self._capture_timestamp_source = timestamp_source
            self._capture_monotonic_at = camera_captured
            self._capture_age_seconds = capture_age
            self._capture_pose_match_status = "capture_time_stale"
            return
        if (
            timestamp_exact
            and self._last_exact_capture_monotonic_at is not None
            and camera_captured <= self._last_exact_capture_monotonic_at
        ):
            return
        commanded_pose = self._commanded_pose_at(
            camera_captured, strict=timestamp_exact
        )
        actual_match = None
        if actual_pose_lookup is not None:
            try:
                actual_match = actual_pose_lookup(camera_captured)
            except Exception:
                actual_match = {
                    "status": "actual_feedback_lookup_error",
                    "pose": None,
                }
        actual_pose = (
            actual_match.get("pose") if isinstance(actual_match, dict) else None
        )
        if actual_pose is not None:
            try:
                actual_pose = tuple(float(value) for value in actual_pose)
            except (TypeError, ValueError, OverflowError):
                actual_pose = None
            if (
                actual_pose is None
                or len(actual_pose) != 3
                or not all(math.isfinite(value) for value in actual_pose)
            ):
                actual_pose = None
                actual_match = {
                    "status": "invalid_actual_feedback_pose",
                    "pose": None,
                }
        if require_actual_pose and actual_pose is None:
            self._capture_timestamp_exact = timestamp_exact
            self._capture_timestamp_source = timestamp_source
            self._capture_monotonic_at = camera_captured
            self._capture_age_seconds = capture_age
            self._capture_pose_source = "actual_motor_feedback_unavailable"
            self._capture_pose_match_status = (
                str(actual_match.get("status"))
                if isinstance(actual_match, dict)
                else "actual_feedback_provider_unavailable"
            )
            return
        if actual_pose is not None:
            capture_pose = actual_pose
            self._capture_pose_source = "actual_motor_feedback"
            pose_match_status = str(
                actual_match.get("status", "interpolated_actual_feedback")
            )
        else:
            capture_pose = commanded_pose
            self._capture_pose_source = "commanded_output"
            pose_match_status = (
                "interpolated_exact"
                if timestamp_exact
                else "receive_time_fallback"
            )
        if capture_pose is None:
            self._capture_timestamp_exact = timestamp_exact
            self._capture_timestamp_source = timestamp_source
            self._capture_monotonic_at = camera_captured
            self._capture_age_seconds = capture_age
            self._capture_pose_match_status = "outside_command_history"
            return
        capture_head_pitch, capture_head_roll, capture_head_yaw = capture_pose
        target_point = face_target_point(
            azimuth=camera_ray_yaw,
            elevation=camera_ray_pitch,
            distance=self.target_distance_meters,
            coordinate_frame=self.camera_coordinate_frame,
            fixed_origin=self.fixed_camera_origin,
            capture_pose=(
                capture_head_pitch,
                capture_head_roll,
                capture_head_yaw,
            ),
        )
        if self.camera_coordinate_frame == "fixed_robot_base":
            solution = solve_screen_aim(
                target_point,
                roll=capture_head_roll,
                initial_pitch=capture_head_pitch + camera_ray_pitch,
                initial_yaw=capture_head_yaw + camera_ray_yaw,
                pitch_limits=(-self.max_pitch, self.max_pitch),
                yaw_limits=(-self.max_yaw, self.max_yaw),
            )
            anchor_pitch = solution.pitch
            anchor_yaw = solution.yaw
            self._target_solution_error_degrees = solution.error_degrees
            self._target_solution_reachable = solution.reachable
            self._target_pitch_saturated = solution.pitch_saturated
            self._target_yaw_saturated = solution.yaw_saturated
        else:
            # A camera mounted with the face screen sees angular error relative
            # to the commanded capture pose, so its screen extrinsic cancels in
            # the closed loop. Preserve that proven low-latency angular path.
            anchor_pitch = float(
                np.clip(
                    capture_head_pitch + camera_ray_pitch,
                    -self.max_pitch,
                    self.max_pitch,
                )
            )
            anchor_yaw = float(
                np.clip(
                    capture_head_yaw + camera_ray_yaw,
                    -self.max_yaw,
                    self.max_yaw,
                )
            )
            self._target_solution_error_degrees = screen_aim_error_degrees(
                anchor_pitch,
                capture_head_roll,
                anchor_yaw,
                target_point,
            )
            self._target_solution_reachable = bool(
                self._target_solution_error_degrees <= 0.05
            )
            self._target_pitch_saturated = bool(
                abs(anchor_pitch) >= self.max_pitch - 1e-7
            )
            self._target_yaw_saturated = bool(
                abs(anchor_yaw) >= self.max_yaw - 1e-7
            )

        apply_pose = None
        apply_pose_monotonic = None
        if isinstance(apply_actual_pose, dict) and bool(
            apply_actual_pose.get("motor_state_normal", False)
        ):
            try:
                candidate = tuple(
                    float(apply_actual_pose[name])
                    for name in ("pitch", "roll", "yaw")
                )
                candidate_monotonic = float(apply_actual_pose["monotonic_at"])
            except (KeyError, TypeError, ValueError, OverflowError):
                candidate = ()
                candidate_monotonic = float("nan")
            if (
                len(candidate) == 3
                and all(math.isfinite(value) for value in candidate)
                and math.isfinite(candidate_monotonic)
            ):
                apply_pose = candidate
                apply_pose_monotonic = candidate_monotonic
        if (
            self._capture_pose_source == "actual_motor_feedback"
            and apply_pose is not None
        ):
            frame_ref = (
                capture_meta.get("frame_ref")
                if isinstance(capture_meta, dict)
                and isinstance(capture_meta.get("frame_ref"), dict)
                else {}
            )
            self._latest_alignment_shadow_event = {
                "perception_sequence": sequence,
                "vision_sequence": (
                    capture_meta.get("sequence", "")
                    if isinstance(capture_meta, dict) else ""
                ),
                "frame_ref": dict(frame_ref),
                "track_id": track_id,
                "capture_timestamp_exact": timestamp_exact,
                "capture_timestamp_source": timestamp_source,
                "capture_pose_match_status": pose_match_status,
                "capture_pose_match": dict(actual_match or {}),
                "capture_monotonic": camera_captured,
                "vision_received_monotonic": (
                    capture_meta.get("monotonic_at")
                    if isinstance(capture_meta, dict) else None
                ),
                "apply_monotonic": float(now),
                "apply_pose_monotonic": apply_pose_monotonic,
                "camera_ray_pitch_rad": camera_ray_pitch,
                "camera_ray_yaw_rad": camera_ray_yaw,
                "capture_pose_rad": tuple(capture_pose),
                "apply_pose_rad": apply_pose,
                "aligned_target_rad": (anchor_pitch, anchor_yaw),
                "aligned_target_point_m": target_point.tolist(),
                "aligned_solution_error_deg": self._target_solution_error_degrees,
                "aligned_target_reachable": self._target_solution_reachable,
                "aligned_target_pitch_saturated": self._target_pitch_saturated,
                "aligned_target_yaw_saturated": self._target_yaw_saturated,
                "camera_coordinate_frame": self.camera_coordinate_frame,
                "target_distance_meters": self.target_distance_meters,
                "fixed_camera_origin": self.fixed_camera_origin.tolist(),
                "max_pitch_rad": self.max_pitch,
                "max_yaw_rad": self.max_yaw,
            }

        first_anchor = not self._spatial_anchor_valid
        track_changed = self._track_id != track_id
        if first_anchor:
            self._filtered_pitch = anchor_pitch
            self._filtered_yaw = anchor_yaw
            self._acquired_at = float(now)
        elif track_changed:
            # Keep the current acquisition gain while the continuously visible
            # primary face changes or a lost face is reacquired. The output-layer
            # follower absorbs the new base-frame anchor without releasing toward
            # the authored pose.
            self._filtered_pitch = anchor_pitch
            self._filtered_yaw = anchor_yaw
        else:
            dt = max(float(now) - float(self._last_filter_at or now), 0.0)
            alpha = (
                1.0
                if self.target_filter_seconds <= 0.0
                else 1.0 - math.exp(-dt / self.target_filter_seconds)
            )
            self._filtered_pitch += alpha * (anchor_pitch - self._filtered_pitch)
            self._filtered_yaw += alpha * (anchor_yaw - self._filtered_yaw)
        self._capture_head_pitch = capture_head_pitch
        self._capture_head_roll = capture_head_roll
        self._capture_head_yaw = capture_head_yaw
        if commanded_pose is not None:
            (
                self._capture_commanded_pitch,
                self._capture_commanded_roll,
                self._capture_commanded_yaw,
            ) = commanded_pose
        else:
            self._capture_commanded_pitch = None
            self._capture_commanded_roll = None
            self._capture_commanded_yaw = None
        self._camera_ray_pitch = camera_ray_pitch
        self._camera_ray_yaw = camera_ray_yaw
        self._target_point_robot_base = target_point
        self._spatial_anchor_pitch = self._filtered_pitch
        self._spatial_anchor_yaw = self._filtered_yaw
        self._spatial_anchor_valid = True
        self._last_filter_at = float(now)
        self._last_seen_at = float(now)
        self._track_id = track_id
        self._latest_observation_visible = True
        self._capture_timestamp_exact = timestamp_exact
        self._capture_timestamp_source = timestamp_source
        self._capture_monotonic_at = camera_captured
        self._capture_age_seconds = max(0.0, capture_age)
        self._capture_pose_match_status = pose_match_status
        if timestamp_exact:
            self._last_exact_capture_monotonic_at = camera_captured

    def take_alignment_shadow_event(self) -> dict | None:
        """Return one immutable shadow input without affecting face control."""
        event = self._latest_alignment_shadow_event
        self._latest_alignment_shadow_event = None
        return dict(event) if event is not None else None

    def _target_gain(self, now: float) -> tuple[float, str]:
        if not self.enabled or not self._spatial_anchor_valid:
            return 0.0, "unavailable"
        acquired_age = max(
            float(now) - float(self._acquired_at if self._acquired_at is not None else now),
            0.0,
        )
        acquire_gain = (
            1.0
            if self.acquire_seconds <= 0.0
            else _smoothstep(acquired_age / self.acquire_seconds)
        )
        status = "tracking" if self._latest_observation_visible else "anchored"
        return acquire_gain, status

    def _smoothed_weight(self, desired: float, now: float) -> float:
        desired = float(np.clip(desired, 0.0, 1.0))
        if self.weight_smooth_seconds <= 0.0:
            self._current_weight = desired
            self._last_apply_at = float(now)
            return self._current_weight
        if self._last_apply_at is None:
            self._last_apply_at = float(now)
            self._current_weight = 0.0
            return self._current_weight
        dt = max(float(now) - self._last_apply_at, 0.0)
        self._last_apply_at = float(now)
        alpha = 1.0 - math.exp(-dt / self.weight_smooth_seconds)
        self._current_weight += alpha * (desired - self._current_weight)
        return self._current_weight

    def _reset_angle_follower(self, now: float) -> None:
        self._follow_target_pitch = 0.0
        self._follow_target_yaw = 0.0
        self._followed_pitch = 0.0
        self._followed_yaw = 0.0
        self._follow_pitch_velocity = 0.0
        self._follow_yaw_velocity = 0.0
        self._last_angle_follow_at = float(now)

    def _update_angle_follower(self, now: float) -> tuple[float, float]:
        self._follow_target_pitch = _deadband_target(
            self._follow_target_pitch,
            self._filtered_pitch,
            self.angle_deadband,
        )
        self._follow_target_yaw = _deadband_target(
            self._follow_target_yaw,
            self._filtered_yaw,
            self.angle_deadband,
        )

        if self.angle_smoothing_seconds <= 0.0:
            self._followed_pitch = self._follow_target_pitch
            self._followed_yaw = self._follow_target_yaw
            self._follow_pitch_velocity = 0.0
            self._follow_yaw_velocity = 0.0
            self._last_angle_follow_at = float(now)
            return self._followed_pitch, self._followed_yaw

        if self._last_angle_follow_at is None:
            self._last_angle_follow_at = float(now)
            return self._followed_pitch, self._followed_yaw
        dt = max(float(now) - self._last_angle_follow_at, 0.0)
        self._last_angle_follow_at = float(now)
        self._followed_pitch, self._follow_pitch_velocity = (
            _critical_damped_step(
                self._followed_pitch,
                self._follow_pitch_velocity,
                self._follow_target_pitch,
                dt,
                self.angle_smoothing_seconds,
                self.max_pitch_speed,
            )
        )
        self._followed_yaw, self._follow_yaw_velocity = _critical_damped_step(
            self._followed_yaw,
            self._follow_yaw_velocity,
            self._follow_target_yaw,
            dt,
            self.angle_smoothing_seconds,
            self.max_yaw_speed,
        )
        return self._followed_pitch, self._followed_yaw

    def _gaze_durations(self, policy_mode: str, phase: str) -> tuple[float, float]:
        ranges = {
            "quiet_companion": {
                "face": (4.0, 8.0),
                "drift_away": (2.5, 4.0),
                "away": (3.0, 7.0),
                "drift_back": (2.5, 4.0),
            },
            "hesitant_companion": {
                "face": (0.6, 1.2),
                "drift_away": (0.35, 0.65),
                "away": (2.0, 4.5),
                "drift_back": (0.4, 0.8),
            },
            "uneasy_idle": {
                "face": (0.8, 1.8),
                "drift_away": (0.3, 0.6),
                "away": (0.8, 2.2),
                "drift_back": (0.3, 0.6),
            },
            "touch_companion": {
                "face": (1.5, 3.0),
                "drift_away": (0.4, 0.8),
                "away": (1.5, 3.0),
                "drift_back": (0.4, 0.8),
            },
            "touch_shy": {
                "face": (0.5, 1.0),
                "drift_away": (0.3, 0.6),
                "away": (2.5, 5.0),
                "drift_back": (0.4, 0.8),
            },
        }
        return ranges[policy_mode][phase]

    def _start_gaze_phase(self, policy_mode: str, phase: str, now: float) -> None:
        self._gaze_phase = phase
        self._gaze_phase_start = float(now)
        low, high = self._gaze_durations(policy_mode, phase)
        self._gaze_phase_duration = float(self._rng.uniform(low, high))
        if phase == "face":
            self._gaze_offset[:] = 0.0
        elif phase == "drift_away":
            if policy_mode == "quiet_companion":
                yaw_range, pitch_range = (8.0, 15.0), (-6.0, 6.0)
            elif policy_mode == "uneasy_idle":
                yaw_range, pitch_range = (6.0, 12.0), (-3.0, 3.0)
            elif policy_mode == "touch_companion":
                yaw_range, pitch_range = (6.0, 11.0), (-4.0, 4.0)
            else:
                yaw_range, pitch_range = (10.0, 18.0), (-4.0, 4.0)
            sign = -1.0 if self._rng.random() < 0.5 else 1.0
            self._gaze_offset = np.radians(
                [
                    float(self._rng.uniform(*pitch_range)),
                    sign * float(self._rng.uniform(*yaw_range)),
                ]
            )

    def _gaze_cycle_offset(self, policy_mode: str, now: float) -> tuple[np.ndarray, str]:
        while float(now) - self._gaze_phase_start >= self._gaze_phase_duration:
            transition_at = self._gaze_phase_start + self._gaze_phase_duration
            next_phase = {
                "face": "drift_away",
                "drift_away": "away",
                "away": "drift_back",
                "drift_back": "face",
            }[self._gaze_phase]
            self._start_gaze_phase(policy_mode, next_phase, transition_at)
        elapsed = max(float(now) - self._gaze_phase_start, 0.0)
        progress = elapsed / max(self._gaze_phase_duration, 1e-9)
        if self._gaze_phase == "face":
            return np.zeros(2, dtype=np.float64), "face"
        if self._gaze_phase == "drift_away":
            return _smoothstep(progress) * self._gaze_offset, "drift_away"
        if self._gaze_phase == "away":
            return self._gaze_offset.copy(), "away"
        return (1.0 - _smoothstep(progress)) * self._gaze_offset, "drift_back"

    def _gentle_search_pose(
        self,
        source: np.ndarray,
        sample: dict,
    ) -> tuple[np.ndarray, str, float]:
        tail_weight = _m1_tail_weight(sample)
        if sample.get("phase") != "once":
            if tail_weight <= 0.0:
                return source.copy(), "off", 0.0
            target = source.copy()
            target[PITCH_INDEX] += self._followed_pitch
            target[YAW_INDEX] = self._followed_yaw
            return target, "m1-tail", M1_TAIL_STRENGTH * tail_weight
        frame = float(sample.get("frame") or 0.0)
        target = source.copy()
        source_pitch = float(source[PITCH_INDEX])
        source_yaw = float(source[YAW_INDEX])
        face_pitch = self._followed_pitch
        face_yaw = self._followed_yaw
        away_yaw = (
            math.radians(10.0)
            if abs(face_yaw) < math.radians(3.0)
            else -face_yaw
        )
        turn_start = max(0.0, 33.0 - FACE_LOCK_WINDOW_MARGIN_FRAMES)
        if frame < turn_start:
            weight = _ramp(frame, 0.0, max(0.0, turn_start - 9.0))
            target[YAW_INDEX] = (1.0 - weight) * source_yaw + weight * away_yaw
            target[PITCH_INDEX] = source_pitch
            mode = "search-away"
        elif frame <= 51.0:
            weight = _ramp(frame, turn_start, 51.0)
            target[YAW_INDEX] = (1.0 - weight) * away_yaw + weight * face_yaw
            target[PITCH_INDEX] = (
                (1.0 - weight) * source_pitch + weight * face_pitch
            )
            mode = "search-turn-to-face"
        else:
            target[YAW_INDEX] = face_yaw
            target[PITCH_INDEX] = face_pitch
            mode = "search-face-lock"
        return target, mode, 1.0

    def apply(
        self,
        joints: np.ndarray,
        sample: dict,
        now: float,
        *,
        touch_area: str = "none",
    ) -> tuple[np.ndarray, dict]:
        source = np.asarray(joints, dtype=np.float64)
        if source.shape != (len(JOINT_NAMES),) or not np.isfinite(source).all():
            raise ValueError("face attention expects one finite seven-joint pose")
        code = str(sample.get("code") or "")
        policy = ACTION_POLICIES.get(code, _off())
        if code != self._last_code:
            if policy.mode in {
                "quiet_companion",
                "hesitant_companion",
                "uneasy_idle",
                "touch_companion",
                "touch_shy",
            }:
                self._start_gaze_phase(policy.mode, "face", float(now))
            self._last_code = code

        touch_allowed = not policy.touch_areas or touch_area in policy.touch_areas
        hard_off = code in URGENT_CODES or not self.enabled
        if hard_off:
            self._clear_spatial_anchor(float(now))
            self._current_weight = 0.0
            self._last_apply_at = float(now)
            result = source.copy()
            mode = "safety_off" if code in URGENT_CODES else "disabled"
            return result, self._state(
                code,
                policy,
                mode,
                "unavailable",
                active=False,
                weight=0.0,
                target_gain=0.0,
                touch_allowed=touch_allowed,
                output_pose=result,
            )

        target_gain, target_status = self._target_gain(float(now))
        followed_pitch, followed_yaw = self._update_angle_follower(float(now))
        observation_gaze_weight = _observation_gaze_weight(
            policy, sample, float(source[YAW_INDEX])
        )

        if policy.mode == "gentle_search":
            custom, mode, tracking_strength = self._gentle_search_pose(
                source, sample
            )
            desired_weight = (
                policy.strength * tracking_strength * target_gain
                if touch_allowed
                else 0.0
            )
            weight = self._smoothed_weight(desired_weight, float(now))
            blend_gain = float(
                np.clip(sample.get("motion_blend_weight", 1.0), 0.0, 1.0)
            )
            effective_weight = weight * blend_gain
            result = source + effective_weight * (custom - source)
        else:
            continuous_observation = code in OBSERVATION_CONTINUOUS_FACE_CODES
            if continuous_observation:
                policy_weight = (
                    1.0
                    if str(sample.get("phase") or "") in MOTION_PHASES
                    else 0.0
                )
                tracking_strength = 1.0
            else:
                policy_weight = (
                    _policy_weight(policy, sample, float(source[YAW_INDEX]))
                    if touch_allowed
                    else 0.0
                )
                tracking_strength = policy.strength
            absolute_face_target = (
                continuous_observation
                or policy.mode in ABSOLUTE_FACE_TARGET_MODES
            )
            desired_weight = tracking_strength * policy_weight * target_gain
            weight = self._smoothed_weight(desired_weight, float(now))
            blend_gain = float(
                np.clip(sample.get("motion_blend_weight", 1.0), 0.0, 1.0)
            )
            effective_weight = weight * blend_gain
            offset = np.zeros(2, dtype=np.float64)
            mode = (
                "observation-face"
                if continuous_observation and desired_weight > 0.0
                else policy.mode
                if absolute_face_target and desired_weight > 0.0
                else "track" if desired_weight > 0.0 else "off"
            )
            if policy.mode in {
                "quiet_companion",
                "hesitant_companion",
                "uneasy_idle",
                "touch_companion",
                "touch_shy",
            } and policy_weight > 0.0:
                offset, gaze_mode = self._gaze_cycle_offset(policy.mode, float(now))
                mode = f"{policy.mode}:{gaze_mode}"
            desired_pitch = followed_pitch + float(offset[0])
            desired_yaw = followed_yaw + float(offset[1])
            m1_tail_weight = (
                _m1_tail_weight(sample)
                if code.startswith("M1") and not absolute_face_target
                else 0.0
            )
            invitation_weight = (
                _m1_invitation_weight(sample)
                if code == "M1U0I1E1"
                else 0.0
            )
            tail_only = policy.mode == "tail" or (
                code == "M1U0I1E1"
                and m1_tail_weight > 0.0
                and invitation_weight
                <= M1_TAIL_STRENGTH * m1_tail_weight + 1e-9
            )
            if m1_tail_weight > 0.0:
                mode = "m1-tail"
            authored_yaw = (
                float(source[YAW_INDEX])
                if tail_only
                else math.radians(policy.authored_yaw_degrees)
            )
            result = source.copy()
            if absolute_face_target:
                result[PITCH_INDEX] += effective_weight * (
                    desired_pitch - float(source[PITCH_INDEX])
                )
                result[YAW_INDEX] += effective_weight * (
                    desired_yaw - float(source[YAW_INDEX])
                )
            else:
                result[PITCH_INDEX] += effective_weight * desired_pitch
                result[YAW_INDEX] += effective_weight * (
                    desired_yaw - authored_yaw
                )

        blended_yaw_before_limit = float(result[YAW_INDEX])
        blended_yaw_limited = False
        if effective_weight > 1e-4 and self.max_blended_yaw > 0.0:
            result[YAW_INDEX] = float(
                np.clip(
                    result[YAW_INDEX],
                    -self.max_blended_yaw,
                    self.max_blended_yaw,
                )
            )
            blended_yaw_limited = not math.isclose(
                result[YAW_INDEX], blended_yaw_before_limit, abs_tol=1e-12
            )

        result[PITCH_INDEX] = float(
            np.clip(
                result[PITCH_INDEX],
                JOINT_LIMITS[PITCH_INDEX, 0],
                JOINT_LIMITS[PITCH_INDEX, 1],
            )
        )
        result[YAW_INDEX] = float(
            np.clip(
                result[YAW_INDEX],
                JOINT_LIMITS[YAW_INDEX, 0],
                JOINT_LIMITS[YAW_INDEX, 1],
            )
        )
        active = effective_weight > 1e-4 and bool(
            np.max(np.abs(result - source)) > 1e-7
        )
        if not active and mode not in {"search-away", "search-turn-to-face"}:
            mode = "off"
        if code in ENVIRONMENT_GAZE_ACTION_CODES:
            gaze_weight = observation_gaze_weight * target_gain
            if policy.mode not in NEW_M1_WINDOW_MODES:
                gaze_weight *= blend_gain
            gaze_active = gaze_weight > 1e-4
        else:
            gaze_weight = effective_weight
            gaze_active = active or (
                mode in {
                    "search-turn-to-face",
                    "search-face-lock",
                }
                and effective_weight > 0.0
            )
        return result, self._state(
            code,
            policy,
            mode,
            target_status,
            active=active,
            weight=effective_weight,
            target_gain=target_gain,
            touch_allowed=touch_allowed,
            gaze_active=gaze_active,
            gaze_weight=gaze_weight,
            blended_yaw_limited=blended_yaw_limited,
            blended_yaw_before_limit=blended_yaw_before_limit,
            output_pose=result,
        )

    def _state(
        self,
        code: str,
        policy: FaceTrackingPolicy,
        mode: str,
        target_status: str,
        *,
        active: bool,
        weight: float,
        target_gain: float,
        touch_allowed: bool,
        gaze_active: bool | None = None,
        gaze_weight: float | None = None,
        blended_yaw_limited: bool = False,
        blended_yaw_before_limit: float = 0.0,
        output_pose: np.ndarray | None = None,
    ) -> dict:
        resolved_gaze_active = active if gaze_active is None else gaze_active
        resolved_gaze_weight = weight if gaze_weight is None else gaze_weight
        if self._spatial_anchor_valid and self._commanded_pose_history:
            _, commanded_pitch, _, commanded_yaw = self._commanded_pose_history[-1]
            gaze_target_pitch = self._followed_pitch - commanded_pitch
            gaze_target_yaw = self._followed_yaw - commanded_yaw
        elif self._spatial_anchor_valid:
            gaze_target_pitch = self._followed_pitch
            gaze_target_yaw = self._followed_yaw
        else:
            gaze_target_pitch = 0.0
            gaze_target_yaw = 0.0
        screen_aim_error: float | None = None
        if self._target_point_robot_base is not None and output_pose is not None:
            screen_aim_error = screen_aim_error_degrees(
                float(output_pose[PITCH_INDEX]),
                float(output_pose[ROLL_INDEX]),
                float(output_pose[YAW_INDEX]),
                self._target_point_robot_base,
            )
        return {
            "enabled": self.enabled,
            "active": bool(active),
            "action_code": code or None,
            "policy_mode": policy.mode,
            "mode": mode,
            "weight": round(float(weight), 6),
            "gaze_active": bool(resolved_gaze_active),
            "gaze_weight": round(float(resolved_gaze_weight), 6),
            "target_gain": round(float(target_gain), 6),
            "target_status": target_status,
            "max_blended_yaw_degrees": round(
                math.degrees(self.max_blended_yaw), 4
            ),
            "blended_yaw_limited": bool(blended_yaw_limited),
            "blended_yaw_before_limit_degrees": round(
                math.degrees(blended_yaw_before_limit), 4
            ),
            "target_track_id": self._track_id,
            "command_pose_history_seconds": round(
                self.command_pose_history_seconds, 3
            ),
            "capture_timestamp_exact": self._capture_timestamp_exact,
            "capture_timestamp_source": self._capture_timestamp_source,
            "capture_monotonic_at": self._capture_monotonic_at,
            "capture_age_seconds": (
                round(self._capture_age_seconds, 6)
                if self._capture_age_seconds is not None
                else None
            ),
            "capture_pose_match_status": self._capture_pose_match_status,
            "capture_pose_source": self._capture_pose_source,
            "camera_coordinate_frame": self.camera_coordinate_frame,
            "anchor_coordinate_frame": (
                "robot_base_screen_aim"
                if self.camera_coordinate_frame == "fixed_robot_base"
                else (
                    "robot_base_actual_motor_angles"
                    if self._capture_pose_source == "actual_motor_feedback"
                    else "robot_base_commanded_angles"
                )
            ),
            "spatial_anchor_valid": self._spatial_anchor_valid,
            "target_point_robot_base_m": (
                [round(float(value), 6) for value in self._target_point_robot_base]
                if self._target_point_robot_base is not None
                else None
            ),
            "target_solution_error_degrees": (
                round(float(self._target_solution_error_degrees), 4)
                if self._target_solution_error_degrees is not None
                else None
            ),
            "target_solution_reachable": self._target_solution_reachable,
            "target_pitch_saturated": self._target_pitch_saturated,
            "target_yaw_saturated": self._target_yaw_saturated,
            "screen_aim_error_degrees": (
                round(float(screen_aim_error), 4)
                if screen_aim_error is not None
                else None
            ),
            "spatial_anchor_pitch_degrees": round(
                math.degrees(self._spatial_anchor_pitch), 4
            ),
            "spatial_anchor_yaw_degrees": round(
                math.degrees(self._spatial_anchor_yaw), 4
            ),
            "capture_head_pitch_degrees": round(
                math.degrees(self._capture_head_pitch), 4
            ),
            "capture_head_roll_degrees": round(
                math.degrees(self._capture_head_roll), 4
            ),
            "capture_head_yaw_degrees": round(
                math.degrees(self._capture_head_yaw), 4
            ),
            "capture_commanded_pitch_degrees": (
                round(math.degrees(self._capture_commanded_pitch), 4)
                if self._capture_commanded_pitch is not None
                else None
            ),
            "capture_commanded_roll_degrees": (
                round(math.degrees(self._capture_commanded_roll), 4)
                if self._capture_commanded_roll is not None
                else None
            ),
            "capture_commanded_yaw_degrees": (
                round(math.degrees(self._capture_commanded_yaw), 4)
                if self._capture_commanded_yaw is not None
                else None
            ),
            "capture_actual_minus_command_pitch_degrees": (
                round(math.degrees(
                    self._capture_head_pitch - self._capture_commanded_pitch
                ), 4)
                if self._capture_pose_source == "actual_motor_feedback"
                and self._capture_commanded_pitch is not None
                else None
            ),
            "capture_actual_minus_command_roll_degrees": (
                round(math.degrees(
                    self._capture_head_roll - self._capture_commanded_roll
                ), 4)
                if self._capture_pose_source == "actual_motor_feedback"
                and self._capture_commanded_roll is not None
                else None
            ),
            "capture_actual_minus_command_yaw_degrees": (
                round(math.degrees(
                    self._capture_head_yaw - self._capture_commanded_yaw
                ), 4)
                if self._capture_pose_source == "actual_motor_feedback"
                and self._capture_commanded_yaw is not None
                else None
            ),
            "camera_ray_pitch_error_degrees": round(
                math.degrees(self._camera_ray_pitch), 4
            ),
            "camera_ray_yaw_error_degrees": round(
                math.degrees(self._camera_ray_yaw), 4
            ),
            "target_pitch_degrees": round(math.degrees(self._followed_pitch), 4),
            "target_yaw_degrees": round(math.degrees(self._followed_yaw), 4),
            "gaze_target_pitch_degrees": round(
                math.degrees(gaze_target_pitch), 4
            ),
            "gaze_target_yaw_degrees": round(math.degrees(gaze_target_yaw), 4),
            "filtered_target_pitch_degrees": round(
                math.degrees(self._filtered_pitch), 4
            ),
            "filtered_target_yaw_degrees": round(
                math.degrees(self._filtered_yaw), 4
            ),
            "target_pitch_velocity_degrees_per_second": round(
                math.degrees(self._follow_pitch_velocity), 4
            ),
            "target_yaw_velocity_degrees_per_second": round(
                math.degrees(self._follow_yaw_velocity), 4
            ),
            "touch_gated": bool(policy.touch_areas),
            "touch_allowed": bool(touch_allowed),
        }
