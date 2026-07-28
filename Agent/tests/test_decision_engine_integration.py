from __future__ import annotations

import json
from queue import Queue
import threading
import time

import pytest

from bangboo_agent.decision import RuleEngine
from bangboo_agent.decision_engine import EUIEngine
from bangboo_agent.decision_service import decision_worker


def _snapshot(*, vision=None, audio=None, physical=None, sequence=1):
    def line(data):
        return {
            "available": True,
            "stale": False,
            "age_seconds": 0.0,
            "data": data or {},
        }

    return {
        "sequence": sequence,
        "lines": {
            "B": line(vision),
            "C": line(audio),
            "D": line(physical),
        },
    }


def test_updated_engine_fields_keep_audio_id_compatibility():
    engine = RuleEngine()
    physical = {
        "touch_state": {
            "touch_detected": True,
            "touch_type": "stroke",
            "touch_area": "head_front",
            "force": 0.0,
        },
        "physical_state": {"physical_state": "neutral"},
        "safety_state": {"is_triggered": False},
    }

    decision = engine.update(_snapshot(physical=physical), now=10.0)

    assert decision["action_code"] == "M3U0I0E0"
    assert decision["audio_id"] == 10
    assert decision["m_reason"].startswith("touch_detected")
    assert isinstance(decision["eui_reasons"], list)
    assert set(decision["eui_reasons_by_dimension"]) == {"E", "U", "I"}
    assert "touch" in decision["fired_stimuli"]


def test_long_touch_significantly_reduces_high_u_once_after_five_seconds():
    engine = EUIEngine()
    teasing = {"semantic_intent": "teasing"}

    high = engine.update({}, teasing, {}, now=0.0, touch_state={})
    assert high["U"] >= 35.0

    at_boundary = engine.update(
        {},
        teasing,
        {},
        now=5.0,
        touch_state={"touch_detected": True, "duration_ms": 5000},
    )
    assert at_boundary["U"] >= 35.0
    assert "touch:long_soothing" not in at_boundary["fired_stimuli"]

    soothed = engine.update(
        {},
        teasing,
        {},
        now=5.001,
        touch_state={"touch_detected": True, "duration_ms": 5001},
    )
    assert "touch:long_soothing" in soothed["fired_stimuli"]
    assert at_boundary["U"] - soothed["U"] == pytest.approx(18.0, abs=0.2)

    held = engine.update(
        {},
        teasing,
        {},
        now=10.0,
        touch_state={"touch_detected": True, "duration_ms": 10000},
    )
    assert "touch:long_soothing" not in held["fired_stimuli"]


def test_long_touch_waits_for_high_u_and_can_fire_later_during_the_same_touch():
    engine = EUIEngine()
    long_touch = {"touch_detected": True, "duration_ms": 5001}

    low = engine.update({}, {}, {}, now=0.0, touch_state=long_touch)
    assert low["U"] < 35.0
    assert "touch:long_soothing" not in low["fired_stimuli"]

    raised_while_held = engine.update(
        {},
        {"semantic_intent": "teasing"},
        {},
        now=1.0,
        touch_state={**long_touch, "duration_ms": 6001},
    )
    assert "intent:teasing" in raised_while_held["fired_stimuli"]
    assert "touch:long_soothing" in raised_while_held["fired_stimuli"]


def test_legacy_wave_gesture_reaches_updated_hand_gesture_path():
    engine = RuleEngine()
    vision = {
        "person_present": True,
        "primary_user_detected": True,
        "face_emotion": "unknown",
        "eye_contact": False,
        "gesture": "wave",
        "distance_trend": "stable",
        "distance_level": "near",
    }

    first = engine.update(_snapshot(vision=vision), now=20.0)
    held = engine.update(_snapshot(vision=vision, sequence=2), now=20.6)

    assert "gesture:open_palm" in first["fired_stimuli"]
    assert held["channel"] == "M2"
    assert held["action_code"].startswith("M2")
    assert held["m_reason"] == "hand_gesture=open_palm"


def test_recognized_fresh_friendliness_is_used_without_leaking_private_fields():
    engine = RuleEngine()
    identity = {
        "status": "recognized",
        "display_label": "known01",
        "friendliness": {"score": 4.25, "tier": "共鸣频道"},
        "familiarity": {"coefficient": 1.1, "tier": "临时授权"},
        "enrollment": "recognized",
        "profile_revision": 3,
        "session_id": "private-session-routing-key",
        "stale": False,
        "embedding": [0.1, 0.2],
        "face_jpeg": b"private",
        "user_id": "private-user-id",
    }
    vision = {
        "person_present": True,
        "primary_user_detected": True,
        "face_emotion": "unknown",
        "eye_contact": False,
        "gesture": "none",
        "hand_gesture": "none",
        "distance_trend": "stable",
        "distance_level": "mid",
        "identity": identity,
    }

    decision = engine.update(_snapshot(vision=vision), now=30.0)

    assert decision["friendliness_score_used"] == 4.25
    assert decision["identity"]["display_label"] == "known01"
    for private_key in ("embedding", "face_jpeg", "user_id", "session_id"):
        assert private_key not in decision["identity"]

    identity["stale"] = True
    stale = engine.update(_snapshot(vision=vision, sequence=2), now=30.1)
    assert stale["friendliness_score_used"] is None


def test_decision_service_forwards_relationship_privately_not_to_snapshot(tmp_path):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    config = {
        "paths": {"runtime": str(runtime)},
        "decision": {"update_fps": 50.0, "input_ttl_seconds": 1.5},
        "user_library": {"enabled": True},
    }
    now = time.monotonic()
    vision = {
        "person_present": True,
        "primary_user_detected": True,
        "face_emotion": "unknown",
        "eye_contact": False,
        "gesture": "none",
        "hand_gesture": "thumbs_up",
        "distance_trend": "stable",
        "distance_level": "mid",
        "identity": {
            "status": "recognized",
            "display_label": "known01",
            "friendliness": {"score": 3.0, "tier": "清晰信号"},
            "familiarity": {"coefficient": 1.0, "tier": "访客权限"},
            "enrollment": "recognized",
            "profile_revision": 1,
            "session_id": "private-routing-session",
            "stale": False,
        },
    }
    snapshot = _snapshot(vision=vision)
    snapshot["monotonic_at"] = now
    input_queue = Queue(maxsize=1)
    relationship_queue = Queue(maxsize=8)
    stop_event = threading.Event()
    input_queue.put(snapshot)
    worker = threading.Thread(
        target=decision_worker,
        args=(config, input_queue, relationship_queue, stop_event),
        daemon=True,
    )
    worker.start()
    relationship = relationship_queue.get(timeout=2.0)
    stop_event.set()
    worker.join(timeout=2.0)

    assert relationship["session_id"] == "private-routing-session"
    assert "gesture:thumbs_up" in relationship["fired_stimuli"]
    written = json.loads((runtime / "decision_snapshot.json").read_text())
    serialized = json.dumps(written)
    assert "private-routing-session" not in serialized
    assert "embedding" not in serialized
    assert "face_jpeg" not in serialized
