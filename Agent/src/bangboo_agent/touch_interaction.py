from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .motion import JOINT_LIMITS, JOINT_NAMES


PITCH_INDEX = JOINT_NAMES.index("pitch_link")
ROLL_INDEX = JOINT_NAMES.index("roll_link")
YAW_INDEX = JOINT_NAMES.index("yaw_link")

TOUCH_AREAS = frozenset({
    "head_front",
    "cheek_left",
    "cheek_right",
    "head_top",
    "head_back",
    "belly",
    "butt_left",
    "butt_right",
    "hand_left",
    "hand_right",
})

# Screen-space convention validated against the live robot: positive yaw and
# positive roll point/lean toward picture-left; negative values mirror right.
SCREEN_SIDE = {
    "cheek_left": 1.0,
    "butt_left": 1.0,
    "hand_left": 1.0,
    "cheek_right": -1.0,
    "butt_right": -1.0,
    "hand_right": -1.0,
}
LOW_TOUCH_PITCH_DEGREES = {
    "hand_left": -4.0,
    "hand_right": -4.0,
    "butt_left": -6.0,
    "butt_right": -6.0,
}


@dataclass(frozen=True)
class TouchPositionPolicy:
    mode: str
    yaw_degrees: float
    roll_degrees: float


# The magnitudes are offsets layered on top of the authored BVH. Roll is the
# primary "lean into the hand" cue; yaw is deliberately only a small companion
# turn. Negative actions use the exact opposite signs to lean away.
M3_TOUCH_POLICIES: dict[str, TouchPositionPolicy] = {
    "M3U0I0E0": TouchPositionPolicy("approach", 2.5, 7.0),
    "M3U0I0E1": TouchPositionPolicy("approach", 2.0, 7.0),
    "M3U0I1E0": TouchPositionPolicy("approach", 3.0, 10.0),
    "M3U0I1E1": TouchPositionPolicy("approach", 3.0, 10.0),
    "M3U1I0E0": TouchPositionPolicy("avoid", 3.0, 10.0),
    "M3U1I0E1": TouchPositionPolicy("avoid", 4.0, 14.0),
    "M3U1I1E0": TouchPositionPolicy("shy", 2.0, 8.0),
    "M3U1I1E1": TouchPositionPolicy("avoid", 4.0, 12.0),
}

if len(M3_TOUCH_POLICIES) != 8:
    raise RuntimeError("touch interaction policies must cover all eight M3 actions")


def _smoothstep(value: float) -> float:
    value = min(max(float(value), 0.0), 1.0)
    return value * value * (3.0 - 2.0 * value)


def _exit_gain(sample: dict) -> float:
    frame_count = int(sample.get("frame_count") or 0)
    if frame_count <= 1:
        return 0.0
    frame = float(sample.get("frame") or 0.0)
    return 1.0 - _smoothstep(frame / (frame_count - 1))


def _response(policy: TouchPositionPolicy, sample: dict) -> tuple[str, float, float]:
    phase = str(sample.get("phase") or "")
    if phase in {"safe", "unavailable"}:
        return "off", 0.0, 0.0

    gain = _exit_gain(sample) if phase == "exit" else 1.0
    if policy.mode == "approach":
        return "approach", 1.0, gain
    if policy.mode == "avoid":
        return "avoid", -1.0, gain
    if phase == "entry":
        return "shy-avoid", -1.0, 0.70
    if phase == "loop":
        return "shy-approach", 1.0, 0.75
    if phase == "exit":
        return "shy-approach", 1.0, 0.75 * gain
    return "off", 0.0, 0.0


class TouchInteractionController:
    """Add screen-position-aware lean/avoid offsets to M3 head motion."""

    def __init__(self, config: dict | None = None):
        values = config or {}
        self.enabled = bool(values.get("enabled", True))
        self.transition_seconds = max(
            0.0, float(values.get("transition_seconds", 0.25))
        )
        self.recent_touch_seconds = max(
            0.0, float(values.get("recent_touch_seconds", 5.0))
        )
        self._last_code: str | None = None
        self._recent_area: str | None = None
        self._recent_touch_at: float | None = None
        self._latched_area: str | None = None
        self._current_offset = np.zeros(3, dtype=np.float64)
        self._last_apply_at: float | None = None

    def _resolve_area(self, code: str, touch_area: str, now: float) -> str | None:
        valid_input = touch_area if touch_area in TOUCH_AREAS else None
        if valid_input is not None:
            self._recent_area = valid_input
            self._recent_touch_at = float(now)

        is_m3 = code in M3_TOUCH_POLICIES
        entering_m3 = is_m3 and code != self._last_code
        if not is_m3:
            self._latched_area = None
        elif valid_input is not None:
            self._latched_area = valid_input
        elif entering_m3:
            recent = (
                self._recent_area is not None
                and self._recent_touch_at is not None
                and float(now) - self._recent_touch_at <= self.recent_touch_seconds
            )
            self._latched_area = self._recent_area if recent else None

        self._last_code = code
        return self._latched_area

    def _smoothed_offset(self, desired: np.ndarray, now: float) -> np.ndarray:
        if self.transition_seconds <= 0.0:
            self._current_offset = desired.copy()
            self._last_apply_at = float(now)
            return self._current_offset
        if self._last_apply_at is None:
            self._last_apply_at = float(now)
            self._current_offset[:] = 0.0
            return self._current_offset
        dt = max(float(now) - self._last_apply_at, 0.0)
        self._last_apply_at = float(now)
        alpha = 1.0 - math.exp(-dt / self.transition_seconds)
        self._current_offset += alpha * (desired - self._current_offset)
        return self._current_offset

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
            raise ValueError("touch interaction expects one finite seven-joint pose")

        code = str(sample.get("code") or "")
        area = self._resolve_area(code, str(touch_area), float(now))
        policy = M3_TOUCH_POLICIES.get(code)
        if not self.enabled or policy is None:
            self._current_offset[:] = 0.0
            self._last_apply_at = float(now)
            return source.copy(), self._state(
                code,
                policy,
                "disabled" if not self.enabled else "off",
                area,
                str(touch_area),
                "none",
                np.zeros(3, dtype=np.float64),
                active=False,
                gain=0.0,
            )

        side = SCREEN_SIDE.get(area or "", 0.0)
        screen_side = "left" if side > 0.0 else "right" if side < 0.0 else "center"
        response_mode, polarity, phase_gain = _response(policy, sample)
        desired = np.zeros(3, dtype=np.float64)
        if side != 0.0 and phase_gain > 0.0:
            desired[PITCH_INDEX] = math.radians(
                LOW_TOUCH_PITCH_DEGREES.get(area or "", 0.0)
                * polarity
                * phase_gain
            )
            desired[ROLL_INDEX] = math.radians(
                side * policy.roll_degrees * polarity * phase_gain
            )
            desired[YAW_INDEX] = math.radians(
                side * policy.yaw_degrees * polarity * phase_gain
            )
        offset = self._smoothed_offset(desired, float(now)).copy()
        blend_gain = float(
            np.clip(sample.get("motion_blend_weight", 1.0), 0.0, 1.0)
        )
        effective = offset * blend_gain
        result = source.copy()
        for index in (PITCH_INDEX, ROLL_INDEX, YAW_INDEX):
            result[index] = float(
                np.clip(
                    result[index] + effective[index],
                    JOINT_LIMITS[index, 0],
                    JOINT_LIMITS[index, 1],
                )
            )
        active = bool(
            np.max(np.abs(effective)) > 1e-7
            and np.max(np.abs(result - source)) > 1e-7
        )
        return result, self._state(
            code,
            policy,
            response_mode if active else "off",
            area,
            str(touch_area),
            screen_side,
            effective,
            active=active,
            gain=phase_gain * blend_gain,
        )

    def _state(
        self,
        code: str,
        policy: TouchPositionPolicy | None,
        response_mode: str,
        area: str | None,
        input_touch_area: str,
        screen_side: str,
        offset: np.ndarray,
        *,
        active: bool,
        gain: float,
    ) -> dict:
        return {
            "enabled": self.enabled,
            "active": bool(active),
            "action_code": code or None,
            "policy_mode": policy.mode if policy is not None else "off",
            "response_mode": response_mode,
            "touch_area": area,
            "input_touch_area": (
                input_touch_area if input_touch_area in TOUCH_AREAS else "none"
            ),
            "touch_latched": bool(
                area is not None and input_touch_area not in TOUCH_AREAS
            ),
            "screen_side": screen_side,
            "gain": round(float(gain), 6),
            "pitch_offset_degrees": round(math.degrees(float(offset[PITCH_INDEX])), 4),
            "roll_offset_degrees": round(math.degrees(float(offset[ROLL_INDEX])), 4),
            "yaw_offset_degrees": round(math.degrees(float(offset[YAW_INDEX])), 4),
        }
