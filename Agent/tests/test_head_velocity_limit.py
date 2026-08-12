from __future__ import annotations

import inspect
import json
import math

import numpy as np

from bangboo_agent.config import load_config
from bangboo_agent.face_attention import FaceAttentionController
from bangboo_agent.motion import (
    ActionLibrary,
    HeadAngularVelocityLimiter,
    JOINT_NAMES,
    MotionPlayer,
    authored_head_angular_speed_statistics,
)
from bangboo_agent import output_service


HEAD = tuple(JOINT_NAMES.index(name) for name in (
    "pitch_link",
    "roll_link",
    "yaw_link",
))


def _limiter(*, statistics: dict | None = None) -> HeadAngularVelocityLimiter:
    return HeadAngularVelocityLimiter(
        max_speed_degrees_per_second=180.0,
        nominal_step_seconds=0.01,
        max_step_seconds=0.02,
        authored_statistics=statistics,
    )


def _combined_speed(previous: np.ndarray, current: np.ndarray, dt: float) -> float:
    delta = current[np.asarray(HEAD)] - previous[np.asarray(HEAD)]
    return math.degrees(float(np.linalg.norm(delta))) / dt


def test_authored_head_speed_statistics_exclude_clip_seams_and_find_outlier():
    config = load_config()
    library = ActionLibrary(config["paths"]["action_library"])

    statistics = authored_head_angular_speed_statistics(library)

    assert statistics["edge_count"] == 8026
    assert math.isclose(
        statistics["peak_degrees_per_second"],
        333.778036943,
        abs_tol=1e-6,
    )
    assert math.isclose(
        statistics["percentile_99_9_degrees_per_second"],
        178.291064,
        abs_tol=1e-5,
    )
    assert statistics["peak_action_code"] == "M2U1I0E1"
    assert statistics["peak_phase"] == "entry"
    assert statistics["peak_from_frame"] == 36
    assert statistics["peak_to_frame"] == 37


def test_combined_head_speed_is_limited_while_ears_keep_the_requested_pose():
    limiter = _limiter()
    zero = np.zeros(len(JOINT_NAMES), dtype=np.float64)
    limiter.apply(zero, 0.0, action_code="COMMAND_STOP")
    requested = zero.copy()
    requested[list(HEAD)] = np.radians((18.0, 24.0, 0.0))
    requested[3:] = (0.1, -0.2, 0.3, -0.4)

    output, state = limiter.apply(requested, 0.01, action_code="M1U0I0E0")

    assert math.isclose(_combined_speed(zero, output, 0.01), 180.0, abs_tol=1e-9)
    np.testing.assert_allclose(np.degrees(output[list(HEAD)]), (1.08, 1.44, 0.0))
    np.testing.assert_allclose(output[3:], requested[3:])
    assert state["limited"] is True
    assert state["bypassed"] is False
    assert state["reason"] == "angular_speed"
    assert state["max_angular_speed_degrees_per_second"] == 180.0


def test_safe_and_stop_actions_bypass_the_head_speed_limit():
    for code in ("COMMAND_STOP", "SAFETY_OVERRIDE"):
        limiter = _limiter()
        start = np.zeros(len(JOINT_NAMES), dtype=np.float64)
        limiter.apply(start, 1.0, action_code="M4U0I0E1")
        requested = start.copy()
        requested[list(HEAD)] = np.radians((20.0, -15.0, 25.0))

        output, state = limiter.apply(requested, 1.001, action_code=code)

        np.testing.assert_allclose(output, requested)
        assert state["limited"] is False
        assert state["bypassed"] is True
        assert state["reason"] == "safety_bypass"


def test_long_scheduler_stall_does_not_authorize_one_large_target_jump():
    limiter = _limiter()
    zero = np.zeros(len(JOINT_NAMES), dtype=np.float64)
    limiter.apply(zero, 0.0, action_code="COMMAND_STOP")
    requested = zero.copy()
    requested[HEAD[2]] = math.radians(45.0)

    output, state = limiter.apply(requested, 1.0, action_code="M1U0I0E0")

    assert math.isclose(math.degrees(output[HEAD[2]]), 3.6, abs_tol=1e-9)
    assert state["elapsed_seconds"] == 1.0
    assert state["effective_step_seconds"] == 0.02
    assert state["limited"] is True


def test_duplicate_timestamp_diagnostics_remain_strict_json():
    limiter = _limiter()
    zero = np.zeros(len(JOINT_NAMES), dtype=np.float64)
    limiter.apply(zero, 1.0, action_code="COMMAND_STOP")
    requested = zero.copy()
    requested[HEAD[0]] = math.radians(10.0)

    output, state = limiter.apply(requested, 1.0, action_code="M1U0I0E0")

    np.testing.assert_allclose(output, zero)
    assert state["requested_angular_speed_degrees_per_second"] is None
    assert state["output_angular_speed_degrees_per_second"] == 0.0
    json.dumps(state, allow_nan=False)


def test_100_hz_bvh_frame_steps_are_capped_to_180_degrees_per_second():
    config = load_config()
    library = ActionLibrary(config["paths"]["action_library"])
    player = MotionPlayer(library, blend_seconds=0.0)
    limiter = _limiter()
    zero = np.zeros(len(JOINT_NAMES), dtype=np.float64)
    limiter.apply(zero, 0.0, action_code="COMMAND_STOP")
    player.request("M2U1I0E1", 0.0)
    previous_requested = player.sample(0.0)["joints"]
    previous_output = zero
    raw_peak = 0.0

    for step in range(1, 181):
        now = step / 100.0
        sample = player.sample(now)
        requested = sample["joints"]
        raw_peak = max(raw_peak, _combined_speed(previous_requested, requested, 0.01))
        output, _ = limiter.apply(requested, now, action_code=sample["code"])
        assert _combined_speed(previous_output, output, 0.01) <= 180.0 + 1e-8
        previous_requested = requested
        previous_output = output

    # The newer continuous trajectory layer already removes the former
    # >1000 deg/s frame step, but the authored 333.78 deg/s outlier must still
    # be caught by the final 180 deg/s limiter.
    assert raw_peak > 300.0


def test_face_tracking_retarget_is_capped_by_the_final_limiter():
    controller = FaceAttentionController(
        {
            "enabled": True,
            "target_filter_seconds": 0.0,
            "acquire_seconds": 0.0,
            "weight_smooth_seconds": 0.0,
            "angle_smoothing_seconds": 0.0,
            "angle_deadband_degrees": 0.0,
            "max_yaw_speed_degrees_per_second": 10_000.0,
            "max_pitch_speed_degrees_per_second": 10_000.0,
            "max_pitch_degrees": 22.0,
            "max_yaw_degrees": 25.0,
        },
        random_seed=7,
    )
    controller.update_from_perception(
        {
            "sequence": 1,
            "monotonic_at": 0.01,
            "lines": {
                "B": {
                    "available": True,
                    "stale": False,
                    "data": {
                        "primary_user_track_id": "user_1",
                        "face_target_screen": {
                            "azimuth_degrees": 25.0,
                            "elevation_degrees": 12.0,
                        },
                        "frame_monotonic_at": 0.01,
                        "meta": {"monotonic_at": 0.01},
                    },
                }
            },
        },
        0.01,
    )
    source = np.zeros(len(JOINT_NAMES), dtype=np.float64)
    requested, state = controller.apply(
        source,
        {
            "code": "M1U0I0E0",
            "phase": "once",
            "frame": 1,
            "frame_count": 251,
            "motion_blend_weight": 1.0,
        },
        0.01,
    )
    assert state["active"] is True
    limiter = _limiter()
    limiter.apply(source, 0.0, action_code="COMMAND_STOP")

    output, limit_state = limiter.apply(
        requested, 0.01, action_code="M1U0I0E0"
    )

    assert _combined_speed(source, requested, 0.01) > 180.0
    assert math.isclose(
        _combined_speed(source, output, 0.01), 180.0, abs_tol=1e-8
    )
    assert limit_state["limited"] is True


def test_action_switch_and_blended_motion_cannot_bypass_the_final_limiter():
    config = load_config()
    library = ActionLibrary(config["paths"]["action_library"])
    player = MotionPlayer(library, blend_seconds=0.35)
    limiter = _limiter()
    previous_output = np.zeros(len(JOINT_NAMES), dtype=np.float64)
    limiter.apply(previous_output, 0.0, action_code="COMMAND_STOP")
    player.request("M1U0I1E0", 0.0)

    for step in range(1, 101):
        now = step / 100.0
        sample = player.sample(now)
        output, _ = limiter.apply(sample["joints"], now, action_code=sample["code"])
        player.commit_output_pose(output)
        previous_output = output

    player.request("M2U1I0E0", 1.0)
    transition_requested_peak = 0.0
    previous_requested = previous_output.copy()
    for step in range(101, 141):
        now = step / 100.0
        sample = player.sample(now)
        requested = sample["joints"]
        transition_requested_peak = max(
            transition_requested_peak,
            _combined_speed(previous_requested, requested, 0.01),
        )
        output, _ = limiter.apply(requested, now, action_code=sample["code"])
        assert _combined_speed(previous_output, output, 0.01) <= 180.0 + 1e-8
        player.commit_output_pose(output)
        previous_requested = requested
        previous_output = output

    # The merged trajectory bridge now keeps this particular action switch
    # below the hard cap before it reaches the limiter.
    assert 150.0 < transition_requested_peak <= 180.0


def test_output_worker_limits_after_touch_and_commits_only_the_limited_pose():
    source = inspect.getsource(output_service.output_worker)

    touch = source.index("touch_interaction.apply(")
    limit = source.index("head_velocity_limiter.apply(")
    face_commit = source.index("face_attention.commit_output_pose(limited_joints")
    player_commit = source.index("player.commit_output_pose(limited_joints")
    physical = source.index("physical_targets(\n                limited_joints")

    assert touch < limit < face_commit < player_commit < physical
