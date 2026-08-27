import math

from bangboo_agent.adapters.physical import (
    DEFAULT_GPIO_AREAS,
    GpioTouchInterpreter,
    NeckTrackingErrorDetector,
    combine_touch_states,
    gpio_areas_from_config,
    merge_neck_tracking_feedback,
    neutral_state,
)


def test_default_gpio_map_matches_raspberry_pi_wiring():
    assert DEFAULT_GPIO_AREAS == {
        5: "head_back_left", 6: "cheek_left", 12: "cheek_right",
        13: "cheek_left", 16: "head_back_right", 27: "cheek_right",
    }
    assert gpio_areas_from_config({}) == DEFAULT_GPIO_AREAS


def test_gpio27_reports_the_right_cheek_like_the_web_hotspot():
    reader = GpioTouchInterpreter({27: "cheek_right"}, debounce_seconds=0.0)
    state = reader.update({27: True}, 1.0)
    assert state["touch_state"]["touch_detected"] is True
    assert state["touch_state"]["touch_area"] == "cheek_right"
    assert state["meta"]["gpio_bcm"] == 27


def test_gpio6_reports_the_left_cheek_like_the_web_hotspot():
    reader = GpioTouchInterpreter({6: "cheek_left"}, debounce_seconds=0.0)
    state = reader.update({6: True}, 1.0)
    assert state["touch_state"]["touch_detected"] is True
    assert state["touch_state"]["touch_area"] == "cheek_left"
    assert state["meta"]["gpio_bcm"] == 6


def test_gpio_touch_is_debounced_and_reports_duration_and_hold():
    reader = GpioTouchInterpreter({5: "head_back_left"}, debounce_seconds=0.04,
                                  hold_seconds=0.8)
    assert not reader.update({5: True}, 10.0)["touch_state"]["touch_detected"]
    assert not reader.update({5: False}, 10.02)["touch_state"]["touch_detected"]
    reader.update({5: True}, 11.0)
    pressed = reader.update({5: True}, 11.05)
    assert pressed["touch_state"]["touch_area"] == "head_back_left"
    assert pressed["touch_state"]["touch_type"] == "stroke"
    held = reader.update({5: True}, 11.86)
    assert held["touch_state"]["touch_type"] == "hold"
    assert held["touch_state"]["duration_ms"] == 810
    reader.update({5: False}, 12.0)
    assert reader.update({5: False}, 12.05)["touch_state"]["touch_detected"] is False


def test_first_simultaneous_area_stays_selected_until_release():
    reader = GpioTouchInterpreter(
        {5: "head_back_left", 13: "cheek_left"}, debounce_seconds=0.0
    )
    first = reader.update({5: True, 13: False}, 1.0)
    assert first["touch_state"]["touch_area"] == "head_back_left"
    both = reader.update({5: True, 13: True}, 1.1)
    assert both["touch_state"]["touch_area"] == "head_back_left"
    switched = reader.update({5: False, 13: True}, 1.2)
    assert switched["touch_state"]["touch_area"] == "cheek_left"


def test_combined_touch_accepts_web_input_but_real_gpio_has_priority():
    gpio = GpioTouchInterpreter({27: "cheek_right"}, debounce_seconds=0.0)
    released = gpio.update({27: False}, 1.0)
    simulated = {
        "touch_state": {
            "touch_detected": True,
            "touch_type": "stroke",
            "touch_area": "belly",
            "duration_ms": 100,
            "force": 0.4,
            "force_supported": True,
        },
        "physical_state": {},
        "safety_state": {},
        "meta": {"source": "web_simulation"},
    }
    web_selected = combine_touch_states(released, simulated)
    assert web_selected["touch_state"]["touch_area"] == "belly"
    assert web_selected["meta"]["input_mode"] == "gpio_and_web_simulation"

    pressed = gpio.update({27: True}, 1.1)
    gpio_selected = combine_touch_states(pressed, simulated)
    assert gpio_selected["touch_state"]["touch_area"] == "cheek_right"
    assert gpio_selected["meta"]["source"] == "raspberry_pi_gpio"


def test_intense_shaking_requires_fixed_window_mean_reversals_and_confirmation():
    detector = NeckTrackingErrorDetector({
        "enabled": True,
        "enter_degrees": 4.0,
        "exit_degrees": 3.0,
        "window_seconds": 1.0,
        "activation_seconds": 0.4,
        "minimum_direction_reversals": 2,
        "reversal_excursion_degrees": 1.0,
        "feedback_ttl_seconds": 0.2,
    })
    target = {"pitch": 0.0}

    state = None
    # Maintain an oscillation that repeatedly crosses zero. Instantaneous dips
    # below the exit threshold must not clear the fixed rolling window.
    waveform = (8.0, 8.0, 0.0, -8.0, -8.0, 0.0)
    for index in range(11):
        now = index * 0.1
        error = waveform[index % len(waveform)]
        state = detector.update(
            target,
            {"pitch": math.radians(error)},
            actual_monotonic_at=now,
            motor_state_normal=True,
            now=now,
        )
    assert state is not None
    assert state["window_ready"] is True
    assert state["average_pitch_error_degrees"] >= 4.0
    assert state["direction_reversal_count"] >= 2
    assert state["status"] == "pending_intense_shaking"
    assert state["active"] is False

    # The complete combined condition must remain true for another 0.4 s.
    for index in range(11, 14):
        now = index * 0.1
        error = waveform[index % len(waveform)]
        before_confirmation = detector.update(
            target,
            {"pitch": math.radians(error)},
            actual_monotonic_at=now,
            motor_state_normal=True,
            now=now,
        )
    assert before_confirmation["active"] is False

    now = 1.4
    error = waveform[14 % len(waveform)]
    intense = detector.update(
        target,
        {"pitch": math.radians(error)},
        actual_monotonic_at=now,
        motor_state_normal=True,
        now=now,
    )
    assert intense["active"] is True
    assert intense["shake_trigger_count"] == 1
    assert intense["average_window_coverage_seconds"] == 1.0
    assert intense["average_pitch_error_degrees"] >= 4.0
    assert intense["entry_condition_met"] is True


def test_intense_shaking_does_not_trigger_without_repeated_reversals():
    detector = NeckTrackingErrorDetector({
        "enabled": True,
        "enter_degrees": 4.0,
        "exit_degrees": 3.0,
        "window_seconds": 1.0,
        "activation_seconds": 0.4,
        "minimum_direction_reversals": 2,
        "reversal_excursion_degrees": 1.0,
        "feedback_ttl_seconds": 0.2,
    })
    target = {"pitch": 0.0}
    for index in range(21):
        now = index * 0.1
        steady_error = detector.update(
            target,
            {"pitch": math.radians(6.0)},
            actual_monotonic_at=now,
            motor_state_normal=True,
            now=now,
        )
    assert steady_error["average_window_coverage_seconds"] == 1.0
    assert steady_error["average_pitch_error_degrees"] == 6.0
    assert steady_error["direction_reversal_count"] == 0
    assert steady_error["entry_condition_met"] is False
    assert steady_error["active"] is False


def test_intense_shaking_does_not_trigger_below_mean_error_threshold():
    detector = NeckTrackingErrorDetector({"enabled": True})
    target = {"pitch": 0.0}
    for index in range(21):
        now = index * 0.1
        error = 3.5 if (index // 2) % 2 == 0 else -3.5
        below_mean = detector.update(
            target,
            {"pitch": math.radians(error)},
            actual_monotonic_at=now,
            motor_state_normal=True,
            now=now,
        )
    assert below_mean["direction_reversal_count"] >= 2
    assert below_mean["average_pitch_error_degrees"] == 3.5
    assert below_mean["entry_condition_met"] is False
    assert below_mean["active"] is False


def test_intense_shaking_requires_normal_dm_motor_state():
    detector = NeckTrackingErrorDetector({"enabled": True})
    abnormal = detector.update(
        {"pitch": 0.0},
        {"pitch": math.radians(8.0)},
        actual_monotonic_at=1.0,
        motor_state_normal=False,
        now=1.0,
    )
    assert abnormal["active"] is False
    assert abnormal["status"] == "motor_state_abnormal"
    assert abnormal["motor_state_normal"] is False


def test_neck_tracking_error_becomes_the_d_line_intense_shake_signal():
    feedback = {
        "valid": True,
        "active": True,
        "status": "intense_shaking",
        "shake_trigger_count": 3,
        "absolute_pitch_error_degrees": 9.0,
        "monotonic_at": 5.0,
    }
    state = merge_neck_tracking_feedback(
        neutral_state(), feedback, now=5.05, ttl_seconds=0.2
    )
    physical = state["physical_state"]
    assert physical["shake_detected"] is True
    assert physical["shake_intensity_active"] == 1.0
    assert physical["shake_trigger_count"] == 3
    assert physical["physical_state"] == "neutral"
    assert state["meta"]["status"] == "ok"

    stale = merge_neck_tracking_feedback(
        neutral_state(), feedback, now=5.3, ttl_seconds=0.2
    )
    assert stale["physical_state"]["shake_intensity_active"] == 0.0
    assert stale["physical_state"]["neck_tracking_error"]["status"] == "feedback_stale"
