from bangboo_agent.adapters.physical import (
    DEFAULT_GPIO_AREAS,
    GpioTouchInterpreter,
    gpio_areas_from_config,
)


def test_default_gpio_map_matches_raspberry_pi_wiring():
    assert DEFAULT_GPIO_AREAS == {
        5: "head_back_left", 6: "head_left", 12: "cheek_right",
        13: "cheek_left", 16: "head_back_right",
    }
    assert gpio_areas_from_config({}) == DEFAULT_GPIO_AREAS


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
