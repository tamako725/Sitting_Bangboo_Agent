import math

import numpy as np

from bangboo_agent.face_attention import FaceAttentionController
from bangboo_agent.face_geometry import (
    face_target_point,
    screen_aim_error_degrees,
    screen_top_and_normal,
    solve_screen_aim,
)
from bangboo_agent.motion import JOINT_NAMES


PITCH = JOINT_NAMES.index("pitch_link")
ROLL = JOINT_NAMES.index("roll_link")
YAW = JOINT_NAMES.index("yaw_link")


def _snapshot(*, azimuth: float, elevation: float, captured_at: float = 0.0) -> dict:
    return {
        "schema_version": 1,
        "sequence": 1,
        "monotonic_at": captured_at,
        "lines": {
            "B": {
                "available": True,
                "stale": False,
                "data": {
                    "primary_user_track_id": "user_1",
                    "frame_monotonic_at": captured_at,
                    "face_target_screen": {
                        "azimuth_degrees": azimuth,
                        "elevation_degrees": elevation,
                    },
                },
            }
        },
    }


def _sample() -> dict:
    return {
        "code": "M1U0I0E0",
        "phase": "once",
        "frame": 20,
        "frame_count": 240,
        "motion_blend_weight": 1.0,
    }


def test_screen_ik_points_top_midpoint_normal_through_target():
    expected_pitch = math.radians(-8.0)
    expected_roll = math.radians(4.0)
    expected_yaw = math.radians(11.0)
    top, normal = screen_top_and_normal(
        expected_pitch, expected_roll, expected_yaw
    )
    target = top + normal * 0.65

    solution = solve_screen_aim(
        target,
        roll=expected_roll,
        initial_pitch=0.0,
        initial_yaw=0.0,
        pitch_limits=(math.radians(-30.0), math.radians(45.0)),
        yaw_limits=(math.radians(-45.0), math.radians(45.0)),
    )

    assert solution.reachable is True
    assert solution.error_degrees < 0.01
    assert math.isclose(solution.pitch, expected_pitch, abs_tol=1e-4)
    assert math.isclose(solution.yaw, expected_yaw, abs_tol=1e-4)


def test_fixed_external_camera_target_does_not_follow_capture_head_pose():
    neutral_top, neutral_normal = screen_top_and_normal(0.0, 0.0, 0.0)
    target = face_target_point(
        azimuth=0.0,
        elevation=0.0,
        distance=0.65,
        coordinate_frame="fixed_robot_base",
        fixed_origin=neutral_top,
        capture_pose=(math.radians(18.0), 0.0, math.radians(-12.0)),
    )
    np.testing.assert_allclose(target, neutral_top + 0.65 * neutral_normal, atol=1e-9)


def test_fixed_external_camera_tracks_vertical_motion_during_same_m1():
    neutral_top, _ = screen_top_and_normal(0.0, 0.0, 0.0)
    controller = FaceAttentionController(
        {
            "enabled": True,
            "camera_coordinate_frame": "fixed_robot_base",
            "target_filter_seconds": 0.0,
            "weight_smooth_seconds": 0.0,
            "acquire_seconds": 0.0,
            "angle_smoothing_seconds": 0.0,
            "angle_deadband_degrees": 0.0,
            "max_pitch_degrees": 30.0,
            "max_yaw_degrees": 25.0,
            "target_distance_meters": 0.65,
            "fixed_camera_origin_robot_base_m": neutral_top.tolist(),
        }
    )
    sample = _sample()
    source = np.zeros(len(JOINT_NAMES), dtype=np.float64)

    controller.update_from_perception(
        _snapshot(azimuth=0.0, elevation=-15.0), now=0.0
    )
    low, low_state = controller.apply(
        source, sample, now=0.0, touch_area="none"
    )
    second = _snapshot(azimuth=0.0, elevation=15.0)
    second["sequence"] = 2
    second["monotonic_at"] = 0.1
    second["lines"]["B"]["data"]["frame_monotonic_at"] = 0.1
    controller.update_from_perception(second, now=0.1)
    high, high_state = controller.apply(
        source, sample, now=0.1, touch_area="none"
    )

    assert low_state["target_solution_reachable"] is True
    assert high_state["target_solution_reachable"] is True
    assert math.degrees(high[PITCH] - low[PITCH]) > 24.0
    assert high_state["target_pitch_saturated"] is False


def test_fixed_external_controller_aims_screen_normal_at_blue_target():
    neutral_top, _ = screen_top_and_normal(0.0, 0.0, 0.0)
    controller = FaceAttentionController(
        {
            "enabled": True,
            "camera_coordinate_frame": "fixed_robot_base",
            "target_filter_seconds": 0.0,
            "weight_smooth_seconds": 0.0,
            "acquire_seconds": 0.0,
            "angle_smoothing_seconds": 0.0,
            "angle_deadband_degrees": 0.0,
            "max_pitch_degrees": 30.0,
            "max_yaw_degrees": 25.0,
            "target_distance_meters": 0.65,
            "fixed_camera_origin_robot_base_m": neutral_top.tolist(),
        }
    )
    captured_pose = np.zeros(len(JOINT_NAMES), dtype=np.float64)
    captured_pose[PITCH] = math.radians(17.0)
    captured_pose[YAW] = math.radians(-9.0)
    controller.commit_output_pose(captured_pose, 0.0)
    controller.update_from_perception(
        _snapshot(azimuth=8.0, elevation=12.0), now=0.0
    )

    result, state = controller.apply(
        np.zeros(len(JOINT_NAMES), dtype=np.float64),
        _sample(),
        now=1.0,
        touch_area="none",
    )

    assert state["active"] is True
    assert state["camera_coordinate_frame"] == "fixed_robot_base"
    assert state["target_point_robot_base_m"] is not None
    error = screen_aim_error_degrees(
        result[PITCH],
        result[ROLL],
        result[YAW],
        np.asarray(state["target_point_robot_base_m"], dtype=np.float64),
    )
    assert error < 0.05
