from __future__ import annotations

import math
import inspect

import numpy as np

from bangboo_agent.motion import JOINT_NAMES
from bangboo_agent import output_service
from bangboo_agent.touch_interaction import (
    M3_TOUCH_POLICIES,
    TouchInteractionController,
)


PITCH = JOINT_NAMES.index("pitch_link")
ROLL = JOINT_NAMES.index("roll_link")
YAW = JOINT_NAMES.index("yaw_link")


def _controller() -> TouchInteractionController:
    return TouchInteractionController(
        {
            "enabled": True,
            "transition_seconds": 0.0,
            "recent_touch_seconds": 5.0,
        }
    )


def _sample(
    code: str,
    phase: str = "once",
    frame: int = 120,
    frame_count: int = 251,
    *,
    motion_blend_weight: float = 1.0,
) -> dict:
    return {
        "code": code,
        "phase": phase,
        "frame": frame,
        "frame_count": frame_count,
        "motion_blend_weight": motion_blend_weight,
    }


def test_all_eight_m3_actions_have_explicit_position_policies():
    expected = {
        f"M3U{u}I{i}E{e}"
        for u in range(2)
        for i in range(2)
        for e in range(2)
    }
    assert set(M3_TOUCH_POLICIES) == expected
    assert M3_TOUCH_POLICIES["M3U0I1E1"].mode == "approach"
    assert M3_TOUCH_POLICIES["M3U1I0E1"].mode == "avoid"
    assert M3_TOUCH_POLICIES["M3U1I1E0"].mode == "shy"


def test_approach_turns_and_leans_toward_the_left_side_of_the_picture():
    adjusted, state = _controller().apply(
        np.zeros(7),
        _sample("M3U0I1E1", phase="loop", frame=20, frame_count=48),
        1.0,
        touch_area="cheek_left",
    )

    assert adjusted[YAW] > 0.0
    assert adjusted[ROLL] > 0.0
    assert math.isclose(math.degrees(adjusted[YAW]), 3.0, abs_tol=1e-9)
    assert math.isclose(math.degrees(adjusted[ROLL]), 10.0, abs_tol=1e-9)
    assert abs(adjusted[ROLL]) > abs(adjusted[YAW])
    assert state["response_mode"] == "approach"
    assert state["screen_side"] == "left"
    assert state["active"] is True


def test_approach_right_is_the_exact_mirror_of_picture_left():
    source = np.zeros(7)
    controller = _controller()
    left, _ = controller.apply(
        source,
        _sample("M3U0I0E0", phase="front"),
        1.0,
        touch_area="cheek_left",
    )
    right, state = _controller().apply(
        source,
        _sample("M3U0I0E0", phase="front"),
        1.0,
        touch_area="cheek_right",
    )

    assert math.isclose(left[YAW], -right[YAW], abs_tol=1e-12)
    assert math.isclose(left[ROLL], -right[ROLL], abs_tol=1e-12)
    assert state["screen_side"] == "right"


def test_avoidance_moves_away_from_a_left_picture_touch():
    adjusted, state = _controller().apply(
        np.zeros(7),
        _sample("M3U1I0E1"),
        1.0,
        touch_area="cheek_left",
    )

    assert math.isclose(math.degrees(adjusted[YAW]), -4.0, abs_tol=1e-9)
    assert math.isclose(math.degrees(adjusted[ROLL]), -14.0, abs_tol=1e-9)
    assert abs(adjusted[ROLL]) > abs(adjusted[YAW])
    assert state["response_mode"] == "avoid"
    assert state["screen_side"] == "left"


def test_lower_side_touches_add_vertical_approach_or_avoidance():
    toward, _ = _controller().apply(
        np.zeros(7),
        _sample("M3U0I1E0", phase="loop", frame=20, frame_count=77),
        1.0,
        touch_area="hand_left",
    )
    away, _ = _controller().apply(
        np.zeros(7),
        _sample("M3U1I0E1"),
        1.0,
        touch_area="hand_left",
    )

    assert toward[PITCH] < 0.0
    assert away[PITCH] > 0.0
    assert toward[YAW] > 0.0
    assert away[YAW] < 0.0


def test_shy_acceptance_first_avoids_then_settles_toward_touch():
    entry, entry_state = _controller().apply(
        np.zeros(7),
        _sample("M3U1I1E0", phase="entry", frame=60, frame_count=109),
        1.0,
        touch_area="cheek_left",
    )
    loop, loop_state = _controller().apply(
        np.zeros(7),
        _sample("M3U1I1E0", phase="loop", frame=20, frame_count=61),
        1.0,
        touch_area="cheek_left",
    )

    assert entry[YAW] < 0.0
    assert entry[ROLL] < 0.0
    assert entry_state["response_mode"] == "shy-avoid"
    assert loop[YAW] > 0.0
    assert loop[ROLL] > 0.0
    assert loop_state["response_mode"] == "shy-approach"


def test_central_touch_areas_preserve_the_authored_pose():
    source = np.linspace(-0.2, 0.2, 7)
    for area in ("head_front", "head_top", "head_back", "belly"):
        adjusted, state = _controller().apply(
            source,
            _sample("M3U0I1E1", phase="loop", frame=20, frame_count=48),
            1.0,
            touch_area=area,
        )
        np.testing.assert_allclose(adjusted, source, err_msg=area)
        assert state["active"] is False
        assert state["screen_side"] == "center"


def test_touch_side_is_latched_until_the_m3_action_ends():
    controller = _controller()
    source = np.zeros(7)
    controller.apply(
        source,
        _sample("M3U0I0E1"),
        1.0,
        touch_area="cheek_left",
    )

    retained, retained_state = controller.apply(
        source,
        _sample("M3U0I0E1", frame=180),
        1.1,
        touch_area="none",
    )
    assert retained[YAW] > 0.0
    assert retained_state["touch_area"] == "cheek_left"
    assert retained_state["touch_latched"] is True

    released, released_state = controller.apply(
        source,
        _sample("M4U0I0E1", phase="loop", frame=20, frame_count=141),
        1.2,
        touch_area="none",
    )
    np.testing.assert_allclose(released, source)
    assert released_state["touch_area"] is None


def test_recent_touch_survives_a_short_wake_bridge_before_m3():
    controller = _controller()
    source = np.zeros(7)
    controller.apply(
        source,
        _sample("M4U0I1E0", phase="entry", frame=10, frame_count=111),
        1.0,
        touch_area="hand_right",
    )

    adjusted, state = controller.apply(
        source,
        _sample("M3U0I0E0", phase="front"),
        2.0,
        touch_area="none",
    )
    assert adjusted[YAW] < 0.0
    assert state["touch_area"] == "hand_right"
    assert state["touch_latched"] is True


def test_new_touch_offset_is_not_doubled_during_motion_transition():
    source_with_previous_offset = np.zeros(7)
    source_with_previous_offset[YAW] = math.radians(10.0)
    adjusted, state = _controller().apply(
        source_with_previous_offset,
        _sample(
            "M3U0I1E1",
            phase="loop",
            frame=20,
            frame_count=48,
            motion_blend_weight=0.0,
        ),
        1.0,
        touch_area="cheek_left",
    )

    np.testing.assert_allclose(adjusted, source_with_previous_offset)
    assert state["active"] is False


def test_output_worker_applies_touch_position_before_physical_conversion():
    source = inspect.getsource(output_service.output_worker)
    touch_apply = source.index("touch_interaction.apply(")
    commit = source.index("player.commit_output_pose(")
    physical = source.index("physical_targets(")
    assert touch_apply < commit < physical
