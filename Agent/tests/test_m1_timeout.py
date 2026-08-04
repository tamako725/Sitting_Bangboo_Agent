from __future__ import annotations

import bangboo_agent.decision_engine as decision_engine
from bangboo_agent.decision_engine import (
    IDLE_ACTION_CODE,
    M1_MAX_DURATION_SECONDS,
    M1DurationLimiter,
    RuleBasedDecisionEngine,
)


def _primary_user():
    return {"person_present": True, "primary_user_detected": True}


def test_continuous_m1_is_forced_immediately_into_m4_at_20_seconds(monkeypatch):
    monkeypatch.setattr(
        decision_engine,
        "_weighted_random_choice_excluding",
        lambda _weights, _excluded: IDLE_ACTION_CODE,
    )
    engine = RuleBasedDecisionEngine()

    started = engine.update(_primary_user(), {}, now=0.0)
    before = engine.update(_primary_user(), {}, now=M1_MAX_DURATION_SECONDS - 0.001)
    timed_out = engine.update(_primary_user(), {}, now=M1_MAX_DURATION_SECONDS)
    still_locked = engine.update(_primary_user(), {}, now=M1_MAX_DURATION_SECONDS + 1.0)

    assert started["M"] == "M1"
    assert before["M"] == "M1"
    assert timed_out["M"] == "M4"
    assert timed_out["action_code"] == IDLE_ACTION_CODE
    assert timed_out["duration_so_far"] == 0.0
    assert engine.m4_idle_cycler.m4_entered_at == M1_MAX_DURATION_SECONDS
    assert still_locked["M"] == "M4"
    assert "超时锁定" in still_locked["m_reason"]


def test_m2_and_m3_refresh_the_window_from_their_latest_frame():
    limiter = M1DurationLimiter()
    assert limiter.update("M1", "start", 0.0)[0] == "M1"
    assert limiter.update("M2", "speech", 10.0)[0] == "M2"
    assert limiter.update("M3", "touch", 11.0)[0] == "M3"
    assert limiter.update("M1", "resume", 30.999)[0] == "M1"

    m, reason, force = limiter.update("M1", "resume", 31.0)
    assert m == "M4"
    assert "20秒" in reason
    assert force is True


def test_natural_m4_rearms_m1_after_the_person_leaves():
    limiter = M1DurationLimiter()
    limiter.update("M1", "present", 0.0)
    assert limiter.update("M1", "present", 20.0)[0] == "M4"
    assert limiter.update("M1", "present", 21.0)[0] == "M4"

    assert limiter.update("M4", "person left", 22.0)[0] == "M4"
    assert limiter.update("M1", "person returned", 23.0)[0] == "M1"
    assert limiter.update("M1", "person returned", 42.999)[0] == "M1"
    assert limiter.update("M1", "person returned", 43.0)[0] == "M4"


def test_only_a_new_eye_contact_rising_edge_rearms_timed_out_m1():
    engine = RuleBasedDecisionEngine()
    looking = {**_primary_user(), "eye_contact": True}
    looking_away = {**_primary_user(), "eye_contact": False}

    assert engine.update(looking, {}, now=0.0)["M"] == "M1"
    assert engine.update(looking, {}, now=M1_MAX_DURATION_SECONDS)["M"] == "M4"

    sustained = engine.update(looking, {}, now=21.0)
    assert sustained["M"] == "M4"
    assert "超时锁定" in sustained["m_reason"]

    assert engine.update(looking_away, {}, now=22.0)["M"] == "M4"
    rearmed = engine.update(looking, {}, now=23.0)
    assert rearmed["M"] == "M1"
    assert rearmed["action_code"].startswith("M1")
    assert rearmed["m_reason"] == "新的目光对视，解除M1超时锁定"
    assert engine.m1_duration_limiter.window_started_at == 23.0


def test_sleep_internal_m4_does_not_rearm_a_timed_out_m1():
    limiter = M1DurationLimiter()
    limiter.update("M1", "present", 0.0)
    limiter.update("M1", "present", 20.0)

    assert limiter.update(
        "M4", "sleep latch", 30.0, rearm_on_m4=False)[0] == "M4"
    assert limiter.update("M1", "still present", 31.0)[0] == "M4"


def test_urgent_channels_do_not_refresh_or_clear_the_m1_window():
    limiter = M1DurationLimiter()
    limiter.update("M1", "present", 0.0)
    assert limiter.update("SAFETY_OVERRIDE", "safety", 10.0)[0] == "SAFETY_OVERRIDE"
    m, _reason, force = limiter.update("M1", "present", 20.0)
    assert m == "M4"
    assert force is True


def test_new_single_m1_actions_are_protected_until_their_full_bvh_duration():
    durations = {
        "M1U0I0E1": 10.46,
        "M1U1I0E0": 10.46,
        "M1U1I1E0": 10.46,
        "M1U1I1E1": 16.71,
    }
    for code, duration in durations.items():
        assert decision_engine.ACTION_DURATIONS[code] == duration

        selector = decision_engine.ActionSelector()
        selector.update(code, 0.0, force=True)
        selector.update("M1U0I0E0", 0.0)

        before = selector.update("M1U0I0E0", duration - 0.001)
        completed = selector.update("M1U0I0E0", duration)

        assert before["action_code"] == code
        assert completed["action_code"] == "M1U0I0E0"
