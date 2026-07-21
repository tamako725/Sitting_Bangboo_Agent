from __future__ import annotations

import time

from .legacy_decision import ACTION_NAMES, RuleBasedDecisionEngine


_EVENT_KEYS = (
    "loud_noise",
    "keyword_just_detected",
    "command_stop_just_detected",
    "environmental_play_just_detected",
)


def _fresh_data(snapshot: dict, line: str) -> dict:
    value = snapshot.get("lines", {}).get(line, {})
    if value.get("stale"):
        return {}
    return value.get("data") or {}


class RuleEngine:
    """Adapter from the current snapshot contract to the original decision engine."""

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.engine = RuleBasedDecisionEngine()
        self.last_event_counters = {key: 0 for key in _EVENT_KEYS}
        self.previous_gesture = "none"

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
        audio_payload = _fresh_data(snapshot, "C")
        physical_payload = _fresh_data(snapshot, "D")
        audio_state = audio_payload.get("state", {})
        touch_state = physical_payload.get("touch_state") or {}
        safety_state = physical_payload.get("safety_state") or {}
        physical_state = physical_payload.get("physical_state") or {}
        events = self._events(vision, audio_payload)

        result = self.engine.update(
            vision,
            audio_state,
            touch_state=touch_state,
            safety_state=safety_state,
            physical_state=physical_state,
            events=events,
            now=now,
        )
        return {
            "schema_version": 1,
            **result,
            "channel": result["M"],
            "candidate_action": self.engine.action_selector.pending_code,
            "events": events,
            "source_perception_sequence": snapshot.get("sequence"),
            "decided_at": time.time(),
            "monotonic_at": now,
            "decision_engine": "legacy_rule_based",
        }
