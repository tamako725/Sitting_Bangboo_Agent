from bangboo_agent.adapters.physical import (
    DEFAULT_GPIO_AREAS,
    GpioTouchInterpreter,
    combine_touch_states,
    gpio_areas_from_config,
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
