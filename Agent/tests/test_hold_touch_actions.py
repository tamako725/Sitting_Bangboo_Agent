from bangboo_agent.decision import RuleEngine
from bangboo_agent.decision_engine import (
    ACTION_DURATIONS,
    hold_touch_action_code,
)


def _snapshot(touch_state, sequence=1):
    def line(data):
        return {"available": True, "stale": False, "age_seconds": 0.0, "data": data}

    physical = {
        "touch_state": touch_state,
        "physical_state": {"physical_state": "neutral"},
        "safety_state": {"is_triggered": False},
    }
    return {
        "sequence": sequence,
        "lines": {"B": line({}), "C": line({}), "D": line(physical)},
    }


def test_eui_bits_map_to_the_four_sustained_touch_actions():
    assert hold_touch_action_code({"U_bit": 0, "I_bit": 0, "E_bit": 0}) == "M3U0I1E1"
    assert hold_touch_action_code({"U_bit": 1, "I_bit": 0, "E_bit": 1}) == "M3U1I0E0"
    assert hold_touch_action_code({"U_bit": 1, "I_bit": 1, "E_bit": 0}) == "M3U1I1E0"
    assert hold_touch_action_code({"U_bit": 1, "I_bit": 1, "E_bit": 1}) == "M3U1I1E1"


def test_hold_waits_for_first_m3_then_forces_the_sustained_action():
    engine = RuleEngine()
    stroke = {"touch_detected": True, "touch_type": "stroke",
              "touch_area": "cheek_left", "duration_ms": 100}
    first = engine.update(_snapshot(stroke), now=10.0)
    assert first["action_code"] == "M3U0I0E0"
    assert first["hold_touch_phase"] == "initial"

    hold = {**stroke, "touch_type": "hold", "duration_ms": 800}
    recognized = engine.update(_snapshot(hold, 2), now=10.8)
    selected = recognized["hold_touch_action_code"]
    assert selected in {"M3U0I1E1", "M3U1I0E0", "M3U1I1E0", "M3U1I1E1"}
    assert recognized["action_code"] == "M3U0I0E0"

    almost_done = engine.update(
        _snapshot({**hold, "duration_ms": 10450}, 3), now=20.45
    )
    assert almost_done["action_code"] == "M3U0I0E0"
    sustained = engine.update(
        _snapshot({**hold, "duration_ms": 10470}, 4), now=20.47
    )
    assert sustained["action_code"] == selected
    assert sustained["hold_touch_phase"] == "sustained"


def test_releasing_touch_clears_the_hold_session():
    engine = RuleEngine()
    stroke = {"touch_detected": True, "touch_type": "stroke",
              "touch_area": "head_left", "duration_ms": 0}
    engine.update(_snapshot(stroke), now=1.0)
    engine.update(_snapshot({**stroke, "touch_type": "hold"}, 2), now=1.8)
    released = engine.update(_snapshot({"touch_detected": False}, 3), now=2.0)
    assert released["hold_touch_phase"] == "idle"
    assert released["hold_touch_action_code"] is None


def test_initial_accept_touch_duration_matches_251_frame_asset():
    assert ACTION_DURATIONS["M3U0I0E0"] == 10.46
