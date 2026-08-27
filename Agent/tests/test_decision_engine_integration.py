from __future__ import annotations

import json
from queue import Queue
import threading
import time

import pytest

from bangboo_agent.decision import RuleEngine
from bangboo_agent.decision_engine import (
    E_AMBIENT_RISE_HALF_LIFE_SECONDS,
    E_AMBIENT_FALL_HALF_LIFE_SECONDS,
    EVENT_STIMULUS_RISE_HALF_LIFE_SECONDS,
    EUI_FALL_HALF_LIFE_SECONDS,
    EUI_RISE_HALF_LIFE_SECONDS,
    I_AMBIENT_FALL_HALF_LIFE_SECONDS,
    I_AMBIENT_RISE_HALF_LIFE_SECONDS,
    PRIMARY_USER_INTERACTION_FADE_END_SECONDS,
    PRIMARY_USER_INTERACTION_HOLD_SECONDS,
    RuleBasedDecisionEngine,
    STIMULUS_RECOVERY_HALF_LIFE_OVERRIDES,
    STIMULUS_RECOVERY_HALF_LIFE_SECONDS,
    THUMBS_DOWN_FEEDBACK_ACTION_CODE,
    U_AMBIENT_FALL_HALF_LIFE_SECONDS,
    U_AMBIENT_RISE_HALF_LIFE_SECONDS,
    EUIEngine,
)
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
            "touch_area": "head_top",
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


def test_neck_tracking_error_signal_fires_the_intense_shaking_eui_stimulus():
    engine = EUIEngine()
    physical = {
        "physical_state": "neutral",
        "shake_intensity_active": 1.0,
        "neck_tracking_error": {
            "valid": True,
            "active": True,
            "absolute_pitch_error_degrees": 9.0,
        },
    }
    first = engine.update({}, {}, {}, physical_state=physical, now=1.0)
    assert "shaking_intense" in first["fired_stimuli"]
    assert (first["E"], first["U"], first["I"]) == (6.0, 95.0, 10.0)
    assert (first["E_bit"], first["U_bit"], first["I_bit"]) == (0, 1, 0)

    later = engine.update({}, {}, {}, physical_state=physical, now=2.6)
    assert (later["E"], later["U"], later["I"]) == (6.0, 95.0, 10.0)


def test_intense_shaking_uses_minus_thirty_e_and_i_ceilings():
    from bangboo_agent.decision_engine import STIMULUS_CEILINGS

    assert STIMULUS_CEILINGS["shaking_intense"] == (-30.0, 80.0, -30.0)


def test_intense_shaking_triggers_m3_and_wins_over_touch():
    engine = RuleBasedDecisionEngine()
    touch = {
        "touch_detected": True,
        "touch_type": "hold",
        "touch_area": "head_top",
        "duration_ms": 1200,
    }
    physical = {
        "physical_state": "neutral",
        "shake_intensity_active": 1.0,
        "neck_tracking_error": {
            "valid": True,
            "active": True,
            "absolute_pitch_error_degrees": 9.0,
        },
    }

    result = engine.update(
        {}, {}, touch_state=touch, physical_state=physical, now=1.0,
    )

    assert result["M"] == "M3"
    assert result["action_code"] == "M3U1I0E0"
    assert result["m_reason"] == "neck_tracking_error=intense_shaking"
    assert result["hold_touch_phase"] == "idle"
    assert result["touch_input_suppressed_by_intense_shaking"] is True
    assert "touch" not in result["fired_stimuli"]


def test_intense_shaking_interrupts_current_m3_once_with_post_eui_action():
    engine = RuleBasedDecisionEngine()
    touch = {
        "touch_detected": True,
        "touch_type": "stroke",
        "touch_area": "head_top",
        "duration_ms": 100,
    }
    touched = engine.update({}, {}, touch_state=touch, now=1.0)
    assert touched["action_code"] == "M3U0I0E0"

    physical = {
        "physical_state": "neutral",
        "shake_intensity_active": 1.0,
    }
    interrupted = engine.update(
        {}, {}, touch_state=touch, physical_state=physical, now=1.1,
    )
    assert interrupted["action_code"] == "M3U1I0E0"
    assert interrupted["duration_so_far"] == 0.0

    # A continuing event must not force-restart the same animation every frame.
    continuing = engine.update(
        {}, {}, touch_state=touch, physical_state=physical, now=1.2,
    )
    assert continuing["action_code"] == "M3U1I0E0"
    assert continuing["duration_so_far"] == 0.1


def test_intense_shaking_interrupts_sleep_without_wake_bridge():
    engine = RuleBasedDecisionEngine()
    engine.action_selector.current_action_code = "M4U0I0E0"
    engine.action_selector.action_started_at = 1.0

    result = engine.update(
        {}, {},
        physical_state={
            "physical_state": "neutral",
            "shake_intensity_active": 1.0,
        },
        now=2.0,
    )

    assert result["action_code"] == "M3U1I0E0"
    assert result["duration_so_far"] == 0.0


def test_intense_shaking_keeps_touch_diagnostic_but_suppresses_touch_motion():
    engine = RuleEngine()
    physical = {
        "touch_state": {
            "touch_detected": True,
            "touch_type": "hold",
            "touch_area": "head_back_left",
            "duration_ms": 1200,
            "force": 0.0,
        },
        "physical_state": {
            "physical_state": "neutral",
            "shake_intensity_active": 1.0,
        },
        "safety_state": {"is_triggered": False},
    }

    result = engine.update(_snapshot(physical=physical), now=10.0)

    assert result["m_reason"] == "neck_tracking_error=intense_shaking"
    assert result["touch_area"] == "head_back_left"
    assert result["motion_touch_area"] == "none"
    assert result["motion_variant"] is None


def test_long_touch_significantly_reduces_high_u_once_after_five_seconds():
    engine = EUIEngine()
    teasing = {"semantic_intent": "teasing"}

    high = engine.update({}, teasing, {}, now=0.0, touch_state={})
    assert high["U"] == 15.0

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
    assert soothed["U"] == at_boundary["U"]

    after_rise = engine.update(
        {},
        teasing,
        {},
        now=6.601,
        touch_state={"touch_detected": True, "duration_ms": 6601},
    )
    assert at_boundary["U"] - after_rise["U"] >= 8.0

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
    assert "touch:long_soothing" not in raised_while_held["fired_stimuli"]

    raised_while_held = engine.update(
        {},
        {"semantic_intent": "unknown"},
        {},
        now=5.8,
        touch_state={**long_touch, "duration_ms": 10801},
    )
    assert raised_while_held["U"] < 35.0
    assert "touch:long_soothing" not in raised_while_held["fired_stimuli"]

    engine.update(
        {},
        {"semantic_intent": "teasing"},
        {},
        now=5.9,
        touch_state={**long_touch, "duration_ms": 10901},
    )
    raised_while_held = engine.update(
        {},
        {"semantic_intent": "teasing"},
        {},
        now=7.5,
        touch_state={**long_touch, "duration_ms": 12501},
    )
    assert raised_while_held["U"] >= 35.0
    assert "touch:long_soothing" in raised_while_held["fired_stimuli"]


def test_all_ambient_and_event_rise_half_lives_are_unified_at_1_6_seconds():
    assert EUI_RISE_HALF_LIFE_SECONDS == 1.6
    assert E_AMBIENT_RISE_HALF_LIFE_SECONDS == EUI_RISE_HALF_LIFE_SECONDS
    assert U_AMBIENT_RISE_HALF_LIFE_SECONDS == EUI_RISE_HALF_LIFE_SECONDS
    assert I_AMBIENT_RISE_HALF_LIFE_SECONDS == EUI_RISE_HALF_LIFE_SECONDS
    assert EVENT_STIMULUS_RISE_HALF_LIFE_SECONDS == EUI_RISE_HALF_LIFE_SECONDS


def test_default_fall_half_life_is_18_seconds_with_a_thumbs_down_12_second_override():
    assert EUI_FALL_HALF_LIFE_SECONDS == 18.0
    assert E_AMBIENT_FALL_HALF_LIFE_SECONDS == EUI_FALL_HALF_LIFE_SECONDS
    assert U_AMBIENT_FALL_HALF_LIFE_SECONDS == EUI_FALL_HALF_LIFE_SECONDS
    assert I_AMBIENT_FALL_HALF_LIFE_SECONDS == EUI_FALL_HALF_LIFE_SECONDS
    assert STIMULUS_RECOVERY_HALF_LIFE_SECONDS == EUI_FALL_HALF_LIFE_SECONDS
    assert STIMULUS_RECOVERY_HALF_LIFE_OVERRIDES == {
        "gesture:thumbs_down": 12.0,
    }


def test_ambient_signals_cover_half_the_target_gap_after_1_6_seconds():
    engine = EUIEngine()
    vision = {"distance_level": "too_close", "distance_trend": "approaching"}

    initial = engine.update(vision, {}, {}, now=0.0, touch_state={})
    halfway = engine.update(vision, {}, {}, now=1.6, touch_state={})

    assert initial["U"] == 15.0
    assert initial["I"] == 40.0
    assert halfway["U"] == pytest.approx(27.5, abs=0.1)
    assert halfway["I"] == pytest.approx(47.5, abs=0.1)


def test_primary_user_interest_target_is_ten():
    engine = EUIEngine()
    vision = {"primary_user_detected": True}

    engine.update(vision, {}, {}, now=0.0, touch_state={})
    halfway = engine.update(vision, {}, {}, now=1.6, touch_state={})

    assert halfway["I"] == pytest.approx(45.0, abs=0.1)


def test_primary_user_interest_holds_then_fades_without_interaction():
    engine = EUIEngine()
    vision = {"primary_user_detected": True}

    engine.update(vision, {}, {}, now=0.0, touch_state={})
    engine.update(vision, {}, {}, now=15.0, touch_state={})
    assert engine._primary_user_interest_bonus(15.0) == 10.0

    engine.update(vision, {}, {}, now=30.0, touch_state={})
    assert engine._primary_user_interest_bonus(30.0) == pytest.approx(5.0)
    contributions = engine._ambient_contributions(vision, {}, {}, now=30.0)
    assert ("primary_user_detected", 0.0, 0.0, 5.0) in contributions

    engine.update(vision, {}, {}, now=45.0, touch_state={})
    assert engine._primary_user_interest_bonus(45.0) == 0.0
    contributions = engine._ambient_contributions(vision, {}, {}, now=45.0)
    assert not any(label == "primary_user_detected" for label, *_ in contributions)


def test_real_interaction_refreshes_primary_user_interest_timeout():
    engine = EUIEngine()
    vision = {"primary_user_detected": True}

    engine.update(vision, {}, {}, now=0.0, touch_state={})
    engine.update(
        vision,
        {},
        {},
        now=30.0,
        touch_state={"touch_detected": True},
    )
    assert engine._last_primary_user_interaction_at == 30.0
    assert engine._primary_user_interest_bonus(45.0) == 10.0
    assert engine._primary_user_interest_bonus(60.0) == pytest.approx(5.0)
    assert engine._primary_user_interest_bonus(75.0) == 0.0


def test_inactive_primary_user_eventually_allows_interest_bit_to_clear():
    engine = EUIEngine()
    approaching = {
        "primary_user_detected": True,
        "distance_trend": "approaching",
    }

    engine.update(approaching, {}, {}, now=0.0, touch_state={})
    raised = engine.update(approaching, {}, {}, now=3.2, touch_state={})
    assert raised["I_bit"] == 1

    inactive = {"primary_user_detected": True, "distance_trend": "stable"}
    cleared = engine.update(inactive, {}, {}, now=100.0, touch_state={})
    assert cleared["I"] < 45.0
    assert cleared["I_bit"] == 0


def test_primary_user_interaction_timeout_constants_match_product_policy():
    assert PRIMARY_USER_INTERACTION_HOLD_SECONDS == 15.0
    assert PRIMARY_USER_INTERACTION_FADE_END_SECONDS == 45.0


def test_touch_interest_starts_at_six_and_saturates_at_eight():
    engine = EUIEngine()

    engine._fire_stimulus("touch")
    state = engine._impulse_categories["touch"]
    assert state["_target_I"] == 6.0

    for _ in range(20):
        engine._fire_stimulus("touch")
    assert state["_target_I"] == pytest.approx(8.0, abs=0.001)


def test_event_response_covers_half_the_live_target_gap_after_1_6_seconds():
    engine = EUIEngine()

    initial = engine.update({}, {}, {"loud_noise": True}, now=0.0, touch_state={})
    halfway = engine.update({}, {}, {}, now=1.6, touch_state={})
    state = engine._impulse_categories["loud_noise"]

    assert initial["U"] == 15.0
    assert state["U"] == pytest.approx(state["_target_U"] * 0.514, rel=1e-3)
    assert halfway["U"] == pytest.approx(15.0 + state["U"], abs=0.1)


def test_event_rise_is_independent_of_decision_update_frequency():
    one_step = EUIEngine()
    many_steps = EUIEngine()
    one_step.update({}, {}, {"loud_noise": True}, now=0.0, touch_state={})
    many_steps.update({}, {}, {"loud_noise": True}, now=0.0, touch_state={})

    one_step_result = one_step.update({}, {}, {}, now=1.6, touch_state={})
    for index in range(1, 17):
        many_steps_result = many_steps.update(
            {}, {}, {}, now=index * 0.1, touch_state={}
        )

    assert many_steps_result["U"] == pytest.approx(one_step_result["U"], abs=0.1)
    assert many_steps._impulse_categories["loud_noise"]["U"] == pytest.approx(
        one_step._impulse_categories["loud_noise"]["U"], rel=1e-9
    )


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


def _thumbs_down_vision():
    return {
        "primary_user_detected": True,
        "face_emotion": "neutral",
        "eye_contact": True,
        "gesture": "none",
        "hand_gesture": "thumbs_down",
        "distance_trend": "stable",
        "distance_level": "mid",
    }


def test_thumbs_down_forces_an_immediate_fixed_negative_feedback_response():
    engine = RuleBasedDecisionEngine()
    eui = engine.eui_engine
    eui._ambient_signal_states["preexisting_high"] = {
        "E": 24.0, "U": 0.0, "I": 20.0,
    }
    eui.E_ambient, eui.U_ambient, eui.I_ambient = 60.0, 15.0, 60.0
    eui.E_bit, eui.U_bit, eui.I_bit = 1, 0, 1
    engine.action_selector.current_action_code = "M2U0I1E1"
    engine.action_selector.action_started_at = 0.0

    result = engine.update(_thumbs_down_vision(), {}, events={}, now=10.0)

    assert (result["E"], result["U"], result["I"]) == (42.0, 47.0, 40.0)
    assert (result["E_bit"], result["U_bit"], result["I_bit"]) == (0, 1, 0)
    assert result["M"] == "M2"
    assert result["action_code"] == THUMBS_DOWN_FEEDBACK_ACTION_CODE
    assert result["m_reason"] == \
        "hand_gesture=thumbs_down(direct_negative_feedback)"
    assert "gesture:thumbs_down" in result["fired_stimuli"]
    stimulus = eui._impulse_categories["gesture:thumbs_down"]
    assert stimulus["E"] == stimulus["_target_E"] == pytest.approx(-18.0)
    assert stimulus["U"] == stimulus["_target_U"] == pytest.approx(32.0)
    assert stimulus["I"] == stimulus["_target_I"] == pytest.approx(-20.0)
    assert engine.action_selector.action_started_at == 10.0


def test_thumbs_down_response_uses_an_exact_twelve_second_recovery_half_life():
    eui = EUIEngine()
    vision = _thumbs_down_vision()

    eui.update(
        vision, {}, {}, now=0.0, touch_state={}, friendliness_score=1.0,
    )
    initial = eui._impulse_categories["gesture:thumbs_down"]
    assert (initial["E"], initial["U"], initial["I"]) == (-18.0, 32.0, -20.0)

    eui.update(
        {**vision, "hand_gesture": "none"},
        {},
        {},
        now=12.0,
        touch_state={},
        friendliness_score=1.0,
    )
    recovered = eui._impulse_categories["gesture:thumbs_down"]
    assert recovered["E"] == recovered["_target_E"] == pytest.approx(-9.0)
    assert recovered["U"] == recovered["_target_U"] == pytest.approx(16.0)
    assert recovered["I"] == recovered["_target_I"] == pytest.approx(-10.0)


@pytest.mark.parametrize(
    ("touch_state", "safety_state", "events", "expected_action"),
    [
        ({"touch_detected": True, "touch_type": "tap"}, {}, {}, "M3U1I0E0"),
        ({}, {"is_triggered": True}, {}, "SAFETY_OVERRIDE"),
        ({}, {}, {"command_stop_just_detected": True}, THUMBS_DOWN_FEEDBACK_ACTION_CODE),
    ],
)
def test_thumbs_down_keeps_m3_and_safety_precedence_while_retired_voice_stop_is_ignored(
    touch_state, safety_state, events, expected_action,
):
    engine = RuleBasedDecisionEngine()

    result = engine.update(
        _thumbs_down_vision(),
        {},
        touch_state=touch_state,
        safety_state=safety_state,
        events=events,
        now=10.0,
    )

    assert result["action_code"] == expected_action
    assert "gesture:thumbs_down" in result["fired_stimuli"]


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
