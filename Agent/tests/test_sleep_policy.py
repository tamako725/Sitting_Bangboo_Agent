from __future__ import annotations

from copy import deepcopy
import math

import bangboo_agent.decision_engine as decision_engine
from bangboo_agent.decision import RuleEngine
from bangboo_agent.decision_engine import (
    ACTION_DURATIONS,
    IDLE_ACTION_CODE,
    M4_IDLE_CYCLE_WEIGHTS,
    M4_NON_SLEEP_RELATIVE_WEIGHTS,
    M4_SLEEP_DEADLINE_SECONDS,
    M4_SLEEP_SUPPRESS_SECONDS,
    M4IdleCycler,
    RuleBasedDecisionEngine,
    SLEEP_ACTION_CODE,
    SLEEP_WAKE_EXIT_DURATION_SECONDS,
    WAKE_BRIDGE_ACTION_CODE,
)


def _force_sleep(engine: RuleBasedDecisionEngine, now: float = 0.0) -> None:
    engine.action_selector.current_action_code = SLEEP_ACTION_CODE
    engine.action_selector.action_started_at = now
    cycler = engine.m4_idle_cycler
    cycler.m4_entered_at = now
    cycler.cycling_active = True
    cycler.current_override_code = SLEEP_ACTION_CODE
    cycler.cycle_started_at = now
    cycler.loops_target = None
    cycler.sleep_latched = True


def _snapshot(*, vision=None, audio=None, physical=None, sequence=1):
    def line(data):
        return {"available": True, "stale": False, "age_seconds": 0.0, "data": data or {}}

    return {
        "sequence": sequence,
        "lines": {
            "B": line(vision),
            "C": line(audio),
            "D": line(physical),
        },
    }


def test_m4_u1_probabilities_are_halved_while_sleep_stays_at_40_percent():
    assert math.isclose(sum(M4_IDLE_CYCLE_WEIGHTS.values()), 1.0)
    assert M4_IDLE_CYCLE_WEIGHTS[SLEEP_ACTION_CODE] == 0.40
    non_sleep_total = sum(M4_NON_SLEEP_RELATIVE_WEIGHTS.values())
    for code, weight in M4_NON_SLEEP_RELATIVE_WEIGHTS.items():
        if not code.startswith("M4U1"):
            continue
        previous_probability = weight / non_sleep_total * 0.60
        assert math.isclose(
            M4_IDLE_CYCLE_WEIGHTS[code],
            previous_probability * 0.50,
        )


def test_hesitant_companion_probability_before_and_after_sleep_window():
    hesitant_code = "M4U1I1E1"
    non_sleep_probability = sum(
        M4_IDLE_CYCLE_WEIGHTS[code]
        for code in M4_NON_SLEEP_RELATIVE_WEIGHTS
    )
    before_40_seconds = M4_IDLE_CYCLE_WEIGHTS[hesitant_code] / non_sleep_probability
    after_40_seconds = M4_IDLE_CYCLE_WEIGHTS[hesitant_code]

    assert math.isclose(before_40_seconds, 1 / 184)
    assert math.isclose(after_40_seconds, 3 / 920)


def test_removed_u1_probability_is_distributed_proportionally_to_u0_actions():
    u0_codes = [
        code for code in M4_NON_SLEEP_RELATIVE_WEIGHTS
        if code.startswith("M4U0")
    ]
    u1_codes = [
        code for code in M4_NON_SLEEP_RELATIVE_WEIGHTS
        if code.startswith("M4U1")
    ]
    old_total = sum(M4_NON_SLEEP_RELATIVE_WEIGHTS.values())
    old_u1_probability = sum(
        M4_NON_SLEEP_RELATIVE_WEIGHTS[code] / old_total * 0.60
        for code in u1_codes
    )

    assert math.isclose(
        sum(M4_IDLE_CYCLE_WEIGHTS[code] for code in u0_codes),
        0.60 - old_u1_probability * 0.50,
    )
    baseline = u0_codes[0]
    for code in u0_codes[1:]:
        assert math.isclose(
            M4_IDLE_CYCLE_WEIGHTS[code] / M4_IDLE_CYCLE_WEIGHTS[baseline],
            M4_NON_SLEEP_RELATIVE_WEIGHTS[code]
            / M4_NON_SLEEP_RELATIVE_WEIGHTS[baseline],
        )


def test_sleep_is_excluded_before_40_seconds_and_allowed_at_40(monkeypatch):
    seen_exclusions = []

    def choose(_weights, excluded):
        seen_exclusions.append(set(excluded))
        return IDLE_ACTION_CODE

    monkeypatch.setattr(decision_engine, "_weighted_random_choice_excluding", choose)
    cycler = M4IdleCycler()
    cycler.m4_entered_at = 0.0
    cycler._reroll(M4_SLEEP_SUPPRESS_SECONDS - 0.001)
    cycler._reroll(M4_SLEEP_SUPPRESS_SECONDS)
    assert seen_exclusions == [{SLEEP_ACTION_CODE}, set()]


def test_m4_is_formally_asleep_by_60_seconds(monkeypatch):
    awake_code = "M4U1I1E1"
    monkeypatch.setattr(
        decision_engine,
        "_weighted_random_choice_excluding",
        lambda _weights, _excluded: awake_code,
    )
    engine = RuleBasedDecisionEngine()

    entered_m4 = engine.update({}, {}, now=0.0)
    before_bridge = engine.update({}, {}, now=M4_SLEEP_DEADLINE_SECONDS - 8.001)
    bridge = engine.update({}, {}, now=M4_SLEEP_DEADLINE_SECONDS - 8.0)
    before_sleep = engine.update({}, {}, now=M4_SLEEP_DEADLINE_SECONDS - 0.001)
    asleep = engine.update({}, {}, now=M4_SLEEP_DEADLINE_SECONDS)

    assert entered_m4["M"] == "M4"
    assert before_bridge["action_code"] == awake_code
    assert bridge["action_code"] == WAKE_BRIDGE_ACTION_CODE
    assert before_sleep["action_code"] == WAKE_BRIDGE_ACTION_CODE
    assert asleep["action_code"] == SLEEP_ACTION_CODE


def test_m4_sleep_deadline_survives_a_missed_bridge_start_update(monkeypatch):
    awake_code = "M4U1I1E1"
    monkeypatch.setattr(
        decision_engine,
        "_weighted_random_choice_excluding",
        lambda _weights, _excluded: awake_code,
    )
    engine = RuleBasedDecisionEngine()

    engine.update({}, {}, now=0.0)
    active = engine.update({}, {}, now=3.0)
    asleep = engine.update({}, {}, now=M4_SLEEP_DEADLINE_SECONDS)

    assert active["action_code"] == awake_code
    assert asleep["action_code"] == SLEEP_ACTION_CODE


def test_sleep_candidate_runs_full_half_awake_then_chooses_and_latches_sleep(monkeypatch):
    monkeypatch.setattr(
        decision_engine,
        "_weighted_random_choice_excluding",
        lambda _weights, _excluded: SLEEP_ACTION_CODE,
    )
    monkeypatch.setattr(decision_engine.random, "random", lambda: 0.75)
    cycler = M4IdleCycler()
    cycler.m4_entered_at = 0.0
    cycler.cycling_active = True
    cycler.current_override_code = IDLE_ACTION_CODE
    cycler.cycle_started_at = 0.0
    cycler.loops_target = 1

    assert cycler.update(
        "M4", SLEEP_ACTION_CODE, 41.0,
        active_code=IDLE_ACTION_CODE, active_started_at=0.0,
    ) == WAKE_BRIDGE_ACTION_CODE
    assert cycler.update(
        "M4", SLEEP_ACTION_CODE, 42.0,
        active_code=WAKE_BRIDGE_ACTION_CODE, active_started_at=42.0,
    ) == WAKE_BRIDGE_ACTION_CODE
    assert cycler.update(
        "M4", SLEEP_ACTION_CODE,
        42.0 + ACTION_DURATIONS[WAKE_BRIDGE_ACTION_CODE] - 0.001,
        active_code=WAKE_BRIDGE_ACTION_CODE, active_started_at=42.0,
    ) == WAKE_BRIDGE_ACTION_CODE
    assert cycler.update(
        "M4", SLEEP_ACTION_CODE,
        42.0 + ACTION_DURATIONS[WAKE_BRIDGE_ACTION_CODE],
        active_code=WAKE_BRIDGE_ACTION_CODE, active_started_at=42.0,
    ) == SLEEP_ACTION_CODE
    assert cycler.sleep_latched is True
    assert cycler.update(
        "M4", "M4U1I1E1", 1000.0,
        active_code=SLEEP_ACTION_CODE, active_started_at=50.0,
    ) == SLEEP_ACTION_CODE


def test_sleep_candidate_can_choose_idle_after_half_awake(monkeypatch):
    monkeypatch.setattr(decision_engine.random, "random", lambda: 0.25)
    cycler = M4IdleCycler()
    cycler.m4_entered_at = 0.0
    cycler.cycling_active = True
    cycler._start_sleep_gate(41.0)
    result = cycler.update(
        "M4", SLEEP_ACTION_CODE,
        41.0 + ACTION_DURATIONS[WAKE_BRIDGE_ACTION_CODE],
        active_code=WAKE_BRIDGE_ACTION_CODE, active_started_at=41.0,
    )
    assert result == IDLE_ACTION_CODE
    assert cycler.sleep_latched is False
    assert cycler.loops_target is not None


def test_sleep_ignores_visual_input_and_latches_short_speech_through_wake_exit():
    engine = RuleBasedDecisionEngine()
    _force_sleep(engine)
    vision = {
        "person_present": True,
        "primary_user_detected": True,
        "eye_contact": True,
        "gesture": "open_palm",
        "hand_gesture": "open_palm",
        "distance_trend": "approaching",
        "face_emotion": "happy",
    }
    original = deepcopy(vision)
    sleeping = engine.update(vision, {}, events={"gesture_just_detected": True}, now=100.0)
    assert vision == original
    assert sleeping["action_code"] == SLEEP_ACTION_CODE
    assert sleeping["vision_input_suppressed"] is True
    assert sleeping["M"] == "M4"

    waking = engine.update(vision, {"speech_detected": True}, now=101.0)
    assert waking["action_code"] == WAKE_BRIDGE_ACTION_CODE
    assert waking["M"] == "M2"
    before_done = engine.update(
        vision, {}, now=101.0 + SLEEP_WAKE_EXIT_DURATION_SECONDS - 0.001)
    assert before_done["action_code"] == WAKE_BRIDGE_ACTION_CODE
    awake = engine.update(
        vision, {}, now=101.0 + SLEEP_WAKE_EXIT_DURATION_SECONDS + 0.001)
    assert awake["action_code"].startswith("M2")


def test_sleep_touch_wake_keeps_back_variant_until_m3_starts():
    engine = RuleEngine()
    _force_sleep(engine.engine)
    physical = {
        "touch_state": {
            "touch_detected": True,
            "touch_type": "tap",
            "touch_area": "head_back_right",
            "force": 0.0,
        },
        "physical_state": {},
        "safety_state": {},
    }
    waking = engine.update(_snapshot(physical=physical), now=10.0)
    assert waking["action_code"] == WAKE_BRIDGE_ACTION_CODE
    released = {
        "touch_state": {"touch_detected": False},
        "physical_state": {},
        "safety_state": {},
    }
    awake = engine.update(
        _snapshot(physical=released, sequence=2),
        now=10.0 + SLEEP_WAKE_EXIT_DURATION_SECONDS + 0.001,
    )
    assert awake["action_code"] == "M3U0I0E0"
    assert awake["motion_variant"] == "back"
