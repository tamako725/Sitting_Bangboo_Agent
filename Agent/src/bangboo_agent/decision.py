from __future__ import annotations

import time

from .decision_engine import (RuleBasedDecisionEngine, SLEEP_ACTION_CODE,
                              WAKE_BRIDGE_ACTION_CODE)
from .legacy_decision import action_code_to_audio_id


_EVENT_KEYS = (
    "loud_noise",
    "keyword_just_detected",
    "environmental_play_just_detected",
)
_TOUCH_AREAS = {
    "cheek_left", "cheek_right", "head_left", "head_right", "head_top",
    "head_back_left", "head_back_right",
    "belly", "butt_left", "butt_right", "hand_left", "hand_right",
}
_BACK_TOUCH_AREAS = {"head_back_left", "head_back_right", "butt_left", "butt_right"}
_LEGACY_GESTURE_TO_HAND_GESTURE = {
    "wave": "open_palm",
    "reach": "open_palm",
}


def _fresh_data(snapshot: dict, line: str) -> dict:
    value = snapshot.get("lines", {}).get(line, {})
    if value.get("stale"):
        return {}
    return value.get("data") or {}


class RuleEngine:
    """Adapter from the current B/C/D snapshot contract to the decision engine."""

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.engine = RuleBasedDecisionEngine()
        self.last_event_counters = {key: 0 for key in _EVENT_KEYS}
        self.previous_gesture = "none"
        self.m3_motion_variant: str | None = None
        self.pending_sleep_wake_variant: str | None = None

    def _events(self, vision: dict, audio: dict) -> dict:
        counters = audio.get("event_counters", {})
        events = {}
        for key in _EVENT_KEYS:
            current = int(counters.get(key, 0))
            events[key] = current > self.last_event_counters[key]
            self.last_event_counters[key] = current

        gesture = vision.get("gesture", "none")
        events["gesture_just_detected"] = (
            gesture in {"wave", "reach"}
            and self.previous_gesture not in {"wave", "reach"}
        )
        self.previous_gesture = gesture
        return events

    def update(self, snapshot: dict, now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        vision = _fresh_data(snapshot, "B")
        if "hand_gesture" not in vision:
            hand_gesture = _LEGACY_GESTURE_TO_HAND_GESTURE.get(vision.get("gesture"))
            if hand_gesture is not None:
                vision = {**vision, "hand_gesture": hand_gesture}
        audio_payload = _fresh_data(snapshot, "C")
        physical_payload = _fresh_data(snapshot, "D")
        audio_state = audio_payload.get("state", {})
        touch_state = physical_payload.get("touch_state") or {}
        safety_state = physical_payload.get("safety_state") or {}
        physical_state = physical_payload.get("physical_state") or {}
        events = self._events(vision, audio_payload)
        identity = vision.get("identity") or {}
        was_sleeping = self.engine.action_selector.current_action_code == SLEEP_ACTION_CODE
        touch_area = touch_state.get("touch_area", "none")
        if not touch_state.get("touch_detected") or touch_area not in _TOUCH_AREAS:
            touch_area = "none"
        if was_sleeping and touch_area in _TOUCH_AREAS:
            self.pending_sleep_wake_variant = (
                "back" if touch_area in _BACK_TOUCH_AREAS else "front"
            )
        friendliness_score = None
        if identity.get("status") == "recognized" and not identity.get("stale", False):
            try:
                candidate_score = float(identity["friendliness"]["score"])
            except (KeyError, TypeError, ValueError):
                candidate_score = 0.0
            if 1.0 <= candidate_score <= 5.0:
                friendliness_score = candidate_score

        result = self.engine.update(
            vision,
            audio_state,
            touch_state=touch_state,
            safety_state=safety_state,
            physical_state=physical_state,
            events=events,
            now=now,
            friendliness_score=friendliness_score,
        )
        intense_shaking = bool(
            result.get("touch_input_suppressed_by_intense_shaking")
        )
        motion_touch_area = "none" if intense_shaking else touch_area
        if intense_shaking:
            # A simultaneous touch remains visible in the decision snapshot,
            # but cannot select an M3 variant or add touch-position offsets.
            self.m3_motion_variant = None
            self.pending_sleep_wake_variant = None
        if result["action_code"] == "M3U0I0E0":
            if motion_touch_area in _TOUCH_AREAS:
                self.m3_motion_variant = (
                    "back" if motion_touch_area in _BACK_TOUCH_AREAS else "front"
                )
            # Keep the selected side while ActionSelector finishes the M3 clip
            # after the touch itself has already been released.
            self.m3_motion_variant = (
                self.m3_motion_variant or self.pending_sleep_wake_variant or "front"
            )
            self.pending_sleep_wake_variant = None
        else:
            self.m3_motion_variant = None
            if result["action_code"] != WAKE_BRIDGE_ACTION_CODE:
                self.pending_sleep_wake_variant = None
        return {
            "schema_version": 1,
            **result,
            "audio_id": action_code_to_audio_id(result["action_code"]),
            "channel": result["M"],
            "candidate_action": self.engine.action_selector.pending_code,
            "touch_area": touch_area,
            "motion_touch_area": motion_touch_area,
            "touch_type": touch_state.get("touch_type", "none") if touch_area != "none" else "none",
            "touch_force": float(touch_state.get("force", 0.0)) if touch_area != "none" else 0.0,
            "motion_variant": self.m3_motion_variant,
            "events": events,
            "identity": {
                key: identity.get(key)
                for key in (
                    "status",
                    "display_label",
                    "friendliness",
                    "familiarity",
                    "enrollment",
                    "profile_revision",
                )
                if key in identity
            },
            "friendliness_score_used": friendliness_score,
            "source_perception_sequence": snapshot.get("sequence"),
            "decided_at": time.time(),
            "monotonic_at": now,
            "decision_engine": "rule_based_2026_07",
        }
