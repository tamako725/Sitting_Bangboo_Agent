from __future__ import annotations

import math
import inspect
from pathlib import Path

import numpy as np

from bangboo_agent.config import load_config
from bangboo_agent.face_attention import (
    ACTION_POLICIES,
    ALL_ACTION_CODES,
    ENVIRONMENT_GAZE_ACTION_CODES,
    FACE_LOCK_WINDOW_MARGIN_FRAMES,
    OBSERVATION_CONTINUOUS_FACE_CODES,
    PITCH_INDEX,
    YAW_INDEX,
    EyeGazeController,
    FaceAttentionController,
)
from bangboo_agent.motion import ActionLibrary, MotionPlayer
from bangboo_agent import output_service


CONFIG = Path(__file__).parents[1] / "config" / "agent.toml"


def _config(**overrides):
    values = {
        "enabled": True,
        "target_filter_seconds": 0.0,
        "acquire_seconds": 0.0,
        "weight_smooth_seconds": 0.0,
        "angle_smoothing_seconds": 0.0,
        "angle_deadband_degrees": 0.0,
        "max_yaw_speed_degrees_per_second": 10000.0,
        "max_pitch_speed_degrees_per_second": 10000.0,
        "max_pitch_degrees": 22.0,
        "max_yaw_degrees": 25.0,
        "gaze_smoothing_seconds": 0.0,
    }
    values.update(overrides)
    return values


def _perception(
    sequence: int,
    *,
    azimuth: float | None,
    elevation: float = 0.0,
    track_id: str = "user_1",
    now: float = 1.0,
    frame_at: float | None = None,
    frame_timestamp_exact: bool = False,
):
    target = (
        None
        if azimuth is None
        else {
            "azimuth_degrees": azimuth,
            "elevation_degrees": elevation,
        }
    )
    return {
        "sequence": sequence,
        "monotonic_at": now,
        "lines": {
            "B": {
                "available": True,
                "stale": False,
                "age_seconds": 0.0,
                "data": {
                    "primary_user_track_id": track_id,
                    "face_target_screen": target,
                    "frame_monotonic_at": now if frame_at is None else frame_at,
                    "frame_timestamp_exact": frame_timestamp_exact,
                    "meta": {
                        "monotonic_at": now,
                        "frame_timestamp_source": (
                            "pi_video_frame_clock"
                            if frame_timestamp_exact
                            else "receive_fallback"
                        ),
                    },
                },
            }
        },
    }


def _sample(code: str, phase: str, frame: int, frame_count: int = 251):
    return {
        "code": code,
        "phase": phase,
        "frame": frame,
        "frame_count": frame_count,
        "motion_blend_weight": 1.0,
    }


def _gaze_sample(
    code: str,
    *,
    pitch_degrees: float = 0.0,
    yaw_degrees: float = 0.0,
    phase: str = "once",
):
    joints = np.zeros(7)
    joints[0] = math.radians(pitch_degrees)
    joints[2] = math.radians(yaw_degrees)
    return {
        **_sample(code, phase, 0),
        "joints": joints,
    }


def _controller(*, azimuth=-20.0, elevation=8.0):
    controller = FaceAttentionController(_config(), random_seed=7)
    controller.update_from_perception(
        _perception(1, azimuth=azimuth, elevation=elevation), 1.0
    )
    return controller


def test_capture_alignment_emits_one_shadow_event_without_changing_target():
    controller = FaceAttentionController(_config(), random_seed=7)
    perception = _perception(
        1,
        azimuth=4.0,
        elevation=2.0,
        now=10.3,
        frame_at=10.0,
        frame_timestamp_exact=True,
    )
    perception["lines"]["B"]["data"]["meta"].update({
        "sequence": 9,
        "frame_ref": {"stream_session_id": "stream", "frame_id": 17},
    })
    capture_pose = (0.0, 0.0, math.radians(5.0))
    match = {
        "status": "interpolated_actual_feedback",
        "pose": capture_pose,
        "before_monotonic_at": 9.99,
        "after_monotonic_at": 10.01,
        "gap_seconds": 0.02,
        "interpolation_fraction": 0.5,
    }
    controller.update_from_perception(
        perception,
        now=10.4,
        actual_pose_lookup=lambda _: match,
        apply_actual_pose={
            "pitch": 0.0,
            "roll": 0.0,
            "yaw": math.radians(15.0),
            "monotonic_at": 10.39,
            "motor_state_normal": True,
        },
        require_actual_pose=True,
    )

    event = controller.take_alignment_shadow_event()

    assert event is not None
    assert event["capture_pose_rad"] == capture_pose
    assert event["apply_pose_rad"][2] == math.radians(15.0)
    assert math.degrees(event["aligned_target_rad"][1]) == 9.0
    assert controller.take_alignment_shadow_event() is None


def test_every_logical_action_has_an_explicit_face_tracking_policy():
    expected = {
        f"M{m}U{u}I{i}E{e}"
        for m in range(1, 5)
        for u in range(2)
        for i in range(2)
        for e in range(2)
    }
    assert set(ALL_ACTION_CODES) == expected
    assert set(ACTION_POLICIES) == expected
    assert ACTION_POLICIES["M1U0I1E0"].mode == "gentle_search"
    assert all(
        ACTION_POLICIES[code].mode != "off"
        for code in expected
        if code.startswith("M1")
    )
    assert ACTION_POLICIES["M1U0I0E1"].mode == "discovery_lock"
    assert ACTION_POLICIES["M1U1I0E0"].mode == "cautious_lock"
    assert ACTION_POLICIES["M1U1I0E1"].mode == "nervous_release"
    assert ACTION_POLICIES["M1U1I1E0"].mode == "shy_peek"
    assert ACTION_POLICIES["M2U0I1E0"].mode == "window"
    assert ACTION_POLICIES["M2U1I0E0"].mode == "angry_response"
    assert ACTION_POLICIES["M2U1I0E1"].mode == "observation_face"
    assert ACTION_POLICIES["M4U0I0E1"].mode == "idle_face"
    assert ACTION_POLICIES["M4U0I1E1"].mode == "quiet_companion"
    assert ACTION_POLICIES["M4U1I0E1"].mode == "uneasy_idle"
    assert ACTION_POLICIES["M4U0I0E0"].mode == "off"
    assert ACTION_POLICIES["M4U1I0E0"].mode == "off"
    assert OBSERVATION_CONTINUOUS_FACE_CODES == {
        "M1U0I0E0",
        "M1U0I0E1",
        "M1U0I1E1",
        "M1U1I0E0",
        "M1U1I0E1",
        "M2U1I0E1",
    }
    assert ENVIRONMENT_GAZE_ACTION_CODES - OBSERVATION_CONTINUOUS_FACE_CODES == {
        "M1U0I1E0",
        "M1U1I1E0",
        "M1U1I1E1",
    }


def test_face_box_error_is_added_to_interpolated_commanded_head_pose():
    controller = FaceAttentionController(_config(), random_seed=7)
    earlier = np.zeros(7)
    earlier[PITCH_INDEX] = math.radians(2.0)
    earlier[YAW_INDEX] = math.radians(10.0)
    later = np.zeros(7)
    later[PITCH_INDEX] = math.radians(6.0)
    later[YAW_INDEX] = math.radians(20.0)
    controller.commit_output_pose(earlier, 0.8)
    controller.commit_output_pose(later, 1.0)

    controller.update_from_perception(
        _perception(
            1,
            azimuth=5.0,
            elevation=-3.0,
            now=1.0,
            frame_at=0.9,
        ),
        1.1,
    )
    _, state = controller.apply(
        np.zeros(7),
        _sample("M2U1I0E0", "once", 100),
        1.1,
        touch_area="none",
    )

    assert state["target_status"] == "tracking"
    assert state["spatial_anchor_valid"] is True
    assert state["capture_head_yaw_degrees"] == 15.0
    assert state["capture_head_pitch_degrees"] == 4.0
    assert state["camera_ray_yaw_error_degrees"] == 5.0
    assert state["camera_ray_pitch_error_degrees"] == -3.0
    assert state["spatial_anchor_yaw_degrees"] == 20.0
    assert state["spatial_anchor_pitch_degrees"] == 1.0
    assert state["target_yaw_degrees"] == 20.0
    assert state["target_pitch_degrees"] == 1.0

    # Once the commanded head has centred the face, a zero camera-ray error
    # must preserve the absolute anchor instead of snapping the target to zero.
    centred = np.zeros(7)
    centred[PITCH_INDEX] = math.radians(1.0)
    centred[YAW_INDEX] = math.radians(20.0)
    controller.commit_output_pose(centred, 1.2)
    controller.update_from_perception(
        _perception(2, azimuth=0.0, elevation=0.0, now=1.2), 1.2
    )
    _, centred_state = controller.apply(
        np.zeros(7),
        _sample("M2U1I0E0", "once", 100),
        1.2,
        touch_area="none",
    )
    assert centred_state["spatial_anchor_yaw_degrees"] == 20.0
    assert centred_state["spatial_anchor_pitch_degrees"] == 1.0
    assert centred_state["gaze_target_yaw_degrees"] == 0.0
    assert centred_state["gaze_target_pitch_degrees"] == 0.0
    centred_gaze = EyeGazeController(_config()).update(centred_state)
    assert centred_gaze["left_x"] == centred_gaze["right_x"] == 0.0
    assert centred_gaze["left_y"] == centred_gaze["right_y"] == 0.0


def test_exact_frame_timestamp_uses_history_and_reports_match_quality():
    controller = FaceAttentionController(
        _config(command_pose_history_seconds=5.0), random_seed=7
    )
    earlier = np.zeros(7)
    earlier[YAW_INDEX] = math.radians(0.0)
    later = np.zeros(7)
    later[YAW_INDEX] = math.radians(10.0)
    controller.commit_output_pose(earlier, 10.0)
    controller.commit_output_pose(later, 10.2)
    controller.update_from_perception(
        _perception(
            1,
            azimuth=5.0,
            now=10.25,
            frame_at=10.1,
            frame_timestamp_exact=True,
        ),
        10.25,
    )
    _, state = controller.apply(
        np.zeros(7), _sample("M4U0I0E1", "loop", 0), 10.25
    )
    assert state["command_pose_history_seconds"] == 5.0
    assert state["capture_timestamp_exact"] is True
    assert state["capture_timestamp_source"] == "pi_video_frame_clock"
    assert state["capture_pose_match_status"] == "interpolated_exact"
    assert state["capture_head_yaw_degrees"] == 5.0
    assert state["spatial_anchor_yaw_degrees"] == 10.0


def test_exact_frame_timestamp_prefers_interpolated_actual_motor_pose():
    controller = FaceAttentionController(
        _config(command_pose_history_seconds=5.0), random_seed=7
    )
    earlier = np.zeros(7)
    later = np.zeros(7)
    later[YAW_INDEX] = math.radians(10.0)
    controller.commit_output_pose(earlier, 10.0)
    controller.commit_output_pose(later, 10.2)

    controller.update_from_perception(
        _perception(
            1,
            azimuth=5.0,
            now=10.25,
            frame_at=10.1,
            frame_timestamp_exact=True,
        ),
        10.25,
        actual_pose_lookup=lambda _captured: {
            "status": "interpolated_actual_feedback",
            "pose": (0.0, 0.0, math.radians(2.0)),
        },
        require_actual_pose=True,
    )
    _, state = controller.apply(
        np.zeros(7), _sample("M4U0I0E1", "loop", 0), 10.25
    )

    assert state["capture_pose_source"] == "actual_motor_feedback"
    assert state["capture_pose_match_status"] == "interpolated_actual_feedback"
    assert state["anchor_coordinate_frame"] == "robot_base_actual_motor_angles"
    assert state["capture_head_yaw_degrees"] == 2.0
    assert state["capture_commanded_yaw_degrees"] == 5.0
    assert state["capture_actual_minus_command_yaw_degrees"] == -3.0
    assert state["spatial_anchor_yaw_degrees"] == 7.0


def test_required_actual_motor_pose_rejects_unbracketed_capture():
    controller = FaceAttentionController(_config(), random_seed=7)
    controller.commit_output_pose(np.zeros(7), 10.0)
    controller.commit_output_pose(np.zeros(7), 10.2)

    controller.update_from_perception(
        _perception(
            1,
            azimuth=5.0,
            now=10.25,
            frame_at=10.1,
            frame_timestamp_exact=True,
        ),
        10.25,
        actual_pose_lookup=lambda _captured: {
            "status": "actual_feedback_interpolation_gap",
            "pose": None,
        },
        require_actual_pose=True,
    )
    _, state = controller.apply(
        np.zeros(7), _sample("M4U0I0E1", "loop", 0), 10.25
    )

    assert state["spatial_anchor_valid"] is False
    assert state["capture_pose_source"] == "actual_motor_feedback_unavailable"
    assert state["capture_pose_match_status"] == \
        "actual_feedback_interpolation_gap"


def test_exact_frame_timestamp_outside_command_history_is_not_clamped_to_endpoint():
    controller = FaceAttentionController(_config(), random_seed=7)
    controller.commit_output_pose(np.zeros(7), 10.0)
    controller.commit_output_pose(np.zeros(7), 10.2)
    controller.update_from_perception(
        _perception(
            1,
            azimuth=5.0,
            now=10.25,
            frame_at=9.9,
            frame_timestamp_exact=True,
        ),
        10.25,
    )
    _, state = controller.apply(
        np.zeros(7), _sample("M4U0I0E1", "loop", 0), 10.25
    )
    assert state["spatial_anchor_valid"] is False
    assert state["capture_pose_match_status"] == "outside_command_history"


def test_lost_face_keeps_spatial_anchor_until_reacquired_or_safety_clears_it():
    controller = FaceAttentionController(_config(), random_seed=7)
    commanded = np.zeros(7)
    commanded[PITCH_INDEX] = math.radians(4.0)
    commanded[YAW_INDEX] = math.radians(10.0)
    controller.commit_output_pose(commanded, 0.9)
    controller.update_from_perception(
        _perception(1, azimuth=5.0, elevation=-2.0, now=1.0), 1.0
    )
    source = np.zeros(7)
    sample = _sample("M2U1I0E0", "once", 100)
    controller.apply(source, sample, 1.0, touch_area="none")

    controller.update_from_perception(
        _perception(2, azimuth=None, now=1.1), 1.1
    )
    held, held_state = controller.apply(
        source, sample, 301.1, touch_area="none"
    )
    assert held_state["target_status"] == "anchored"
    assert held_state["spatial_anchor_valid"] is True
    assert held_state["spatial_anchor_yaw_degrees"] == 15.0
    assert held_state["spatial_anchor_pitch_degrees"] == 2.0
    assert held[YAW_INDEX] > 0.0

    reacquired_pose = np.zeros(7)
    reacquired_pose[PITCH_INDEX] = math.radians(1.0)
    reacquired_pose[YAW_INDEX] = math.radians(12.0)
    controller.commit_output_pose(reacquired_pose, 302.0)
    controller.update_from_perception(
        _perception(
            3,
            azimuth=-4.0,
            elevation=2.0,
            track_id="user_2",
            now=302.0,
        ),
        302.0,
    )
    _, reacquired = controller.apply(
        source, sample, 302.0, touch_area="none"
    )
    assert reacquired["target_status"] == "tracking"
    assert reacquired["target_track_id"] == "user_2"
    assert reacquired["spatial_anchor_yaw_degrees"] == 8.0
    assert reacquired["spatial_anchor_pitch_degrees"] == 3.0

    safe, safe_state = controller.apply(
        source,
        _sample("SAFETY_OVERRIDE", "safe", 0, 1),
        302.01,
        touch_area="none",
    )
    np.testing.assert_allclose(safe, source)
    assert safe_state["spatial_anchor_valid"] is False

    after_safety, after_safety_state = controller.apply(
        source, sample, 302.02, touch_area="none"
    )
    np.testing.assert_allclose(after_safety, source)
    assert after_safety_state["target_status"] == "unavailable"


def test_face_angles_follow_continuously_with_speed_limits_and_track_switch_lag():
    config = _config(
        target_filter_seconds=0.35,
        acquire_seconds=0.25,
        weight_smooth_seconds=0.20,
        angle_smoothing_seconds=0.45,
        angle_deadband_degrees=0.8,
        max_yaw_speed_degrees_per_second=45.0,
        max_pitch_speed_degrees_per_second=30.0,
    )
    controller = FaceAttentionController(config, random_seed=7)
    source = np.zeros(7)
    sample = _sample("M2U1I0E0", "once", 100)
    rows = []
    sequence = 0
    next_perception_at = 0.0

    for tick in range(201):
        now = tick / 100.0
        perception_updated = False
        if now + 1e-9 >= next_perception_at:
            sequence += 1
            if now < 0.50:
                azimuth, elevation, track_id = 0.0, 0.0, "user_1"
            elif now < 1.50:
                azimuth, elevation, track_id = 20.0, 10.0, "user_1"
            else:
                azimuth, elevation, track_id = -20.0, -10.0, "user_2"
            controller.update_from_perception(
                _perception(
                    sequence,
                    azimuth=azimuth,
                    elevation=elevation,
                    track_id=track_id,
                    now=now,
                ),
                now,
            )
            next_perception_at += 1.0 / 15.0
            perception_updated = True

        joints, state = controller.apply(
            source, sample, now, touch_area="none"
        )
        rows.append(
            (
                now,
                math.degrees(joints[PITCH_INDEX]),
                math.degrees(joints[YAW_INDEX]),
                perception_updated,
                state,
            )
        )

    pitch = np.array([row[1] for row in rows])
    yaw = np.array([row[2] for row in rows])
    assert np.max(np.abs(np.diff(pitch))) <= 0.30 + 1e-9
    assert np.max(np.abs(np.diff(yaw))) <= 0.45 + 1e-9
    assert max(
        abs(row[4]["target_pitch_velocity_degrees_per_second"])
        for row in rows
    ) <= 30.0
    assert max(
        abs(row[4]["target_yaw_velocity_degrees_per_second"])
        for row in rows
    ) <= 45.0

    # The output keeps moving on 100 Hz ticks between two 15 Hz snapshots.
    between_updates = rows[55:60]
    assert not any(row[3] for row in between_updates)
    assert all(delta > 0.0 for delta in np.diff([row[2] for row in between_updates]))

    # A new track changes the requested ray immediately, but not the output.
    switch_index = next(
        index
        for index, row in enumerate(rows)
        if row[0] >= 1.50 and row[3]
    )
    assert rows[switch_index][4]["target_track_id"] == "user_2"
    assert rows[switch_index][4]["filtered_target_yaw_degrees"] == -20.0
    assert rows[switch_index][4]["target_yaw_degrees"] > 0.0
    assert abs(yaw[switch_index] - yaw[switch_index - 1]) <= 0.45 + 1e-9
    assert yaw[switch_index] > -20.0


def test_face_angle_deadband_holds_sub_degree_target_jitter():
    config = _config(
        angle_smoothing_seconds=0.45,
        angle_deadband_degrees=0.8,
        max_yaw_speed_degrees_per_second=45.0,
        max_pitch_speed_degrees_per_second=30.0,
    )
    controller = FaceAttentionController(config, random_seed=7)
    controller.update_from_perception(
        _perception(1, azimuth=0.5, elevation=-0.5, now=0.0), 0.0
    )
    source = np.zeros(7)
    sample = _sample("M2U1I0E0", "once", 100)

    for tick in range(101):
        joints, _ = controller.apply(
            source, sample, tick / 100.0, touch_area="none"
        )
        np.testing.assert_allclose(joints[[PITCH_INDEX, YAW_INDEX]], 0.0)


def test_every_enabled_policy_has_a_reachable_tracking_part():
    tracking_samples = {
        "M1U0I0E0": _sample("M1U0I0E0", "once", 240),
        "M1U0I0E1": _sample("M1U0I0E1", "once", 180),
        "M1U0I1E0": _sample("M1U0I1E0", "once", 60),
        "M1U0I1E1": _sample("M1U0I1E1", "once", 50),
        "M1U1I0E0": _sample("M1U1I0E0", "once", 80),
        "M1U1I0E1": _sample("M1U1I0E1", "exit", 20, 26),
        "M1U1I1E0": _sample("M1U1I1E0", "once", 160),
        "M1U1I1E1": _sample("M1U1I1E1", "once", 380, 401),
        "M2U0I0E0": _sample("M2U0I0E0", "once", 110),
        "M2U0I0E1": _sample("M2U0I0E1", "once", 110, 301),
        "M2U0I1E0": _sample("M2U0I1E0", "once", 100),
        "M2U0I1E1": _sample("M2U0I1E1", "loop", 20, 53),
        "M2U1I0E0": _sample("M2U1I0E0", "once", 125),
        "M2U1I0E1": _sample("M2U1I0E1", "loop", 20, 37),
        "M2U1I1E0": _sample("M2U1I1E0", "loop", 20, 61),
        "M2U1I1E1": _sample("M2U1I1E1", "once", 30),
        "M3U0I1E1": _sample("M3U0I1E1", "loop", 20, 48),
        "M3U1I1E0": _sample("M3U1I1E0", "loop", 20, 61),
        "M4U0I0E1": _sample("M4U0I0E1", "loop", 20, 141),
        "M4U0I1E0": _sample("M4U0I1E0", "exit", 50, 68),
        "M4U0I1E1": _sample("M4U0I1E1", "loop", 20, 141),
        "M4U1I0E1": _sample("M4U1I0E1", "loop", 20, 189),
        "M4U1I1E0": _sample("M4U1I1E0", "once", 115, 501),
        "M4U1I1E1": _sample("M4U1I1E1", "loop", 20, 189),
    }
    enabled = {
        code for code, policy in ACTION_POLICIES.items() if policy.mode != "off"
    }
    assert set(tracking_samples) == enabled

    for code, sample in tracking_samples.items():
        policy = ACTION_POLICIES[code]
        source = np.zeros(7)
        source[2] = math.radians(policy.authored_yaw_degrees)
        controller = _controller(azimuth=15.0, elevation=5.0)
        adjusted, state = controller.apply(
            source, sample, 1.0, touch_area="belly"
        )
        assert state["active"] is True, code
        assert not np.allclose(adjusted[[0, 2]], source[[0, 2]]), code

    disabled = set(ALL_ACTION_CODES) - enabled
    for code in disabled:
        source = np.linspace(-0.1, 0.1, 7)
        controller = _controller(azimuth=15.0, elevation=5.0)
        adjusted, state = controller.apply(
            source,
            _sample(code, "loop", 20, 100),
            1.0,
            touch_area="belly",
        )
        np.testing.assert_allclose(adjusted, source, err_msg=code)
        assert state["active"] is False, code


def test_plain_m4_idle_tracks_a_moving_face_without_retriggering_action():
    controller = FaceAttentionController(_config(), random_seed=7)
    source = np.zeros(7)
    sample = _sample("M4U0I0E1", "loop", 20, 141)
    controller.update_from_perception(
        _perception(1, azimuth=-12.0, elevation=-5.0, now=1.0), 1.0
    )
    first, first_state = controller.apply(
        source, sample, 1.0, touch_area="none"
    )
    controller.update_from_perception(
        _perception(2, azimuth=14.0, elevation=7.0, now=1.1), 1.1
    )
    moved, moved_state = controller.apply(
        source, sample, 1.1, touch_area="none"
    )

    assert first_state["mode"] == "idle_face"
    assert moved_state["mode"] == "idle_face"
    assert first_state["weight"] == moved_state["weight"] == 1.0
    assert math.isclose(first[YAW_INDEX], math.radians(-12.0), abs_tol=1e-9)
    assert math.isclose(moved[YAW_INDEX], math.radians(14.0), abs_tol=1e-9)
    assert math.isclose(moved[PITCH_INDEX], math.radians(7.0), abs_tol=1e-9)


def test_uneasy_m4_idle_starts_with_a_restrained_face_glance():
    source = np.zeros(7)
    adjusted, state = _controller(
        azimuth=15.0, elevation=5.0
    ).apply(
        source,
        _sample("M4U1I0E1", "loop", 20, 189),
        1.0,
        touch_area="none",
    )

    assert state["mode"] == "uneasy_idle:face"
    assert state["weight"] == 0.45
    assert adjusted[YAW_INDEX] > 0.0


def test_gentle_response_retargets_authored_yaw_and_preserves_other_joints():
    controller = _controller()
    source = np.array([0.0, 0.2, math.radians(-10.0), 0.1, 0.2, 0.3, 0.4])

    adjusted, state = controller.apply(
        source,
        _sample("M2U0I1E0", "once", 100),
        1.0,
        touch_area="none",
    )

    assert math.isclose(adjusted[0], math.radians(8.0), abs_tol=1e-9)
    assert math.isclose(adjusted[2], math.radians(-20.0), abs_tol=1e-9)
    np.testing.assert_allclose(adjusted[[1, 3, 4, 5, 6]], source[[1, 3, 4, 5, 6]])
    assert state["active"] is True
    assert state["mode"] == "track"
    assert state["action_code"] == "M2U0I1E0"


def test_face_tracking_clamps_the_final_blended_yaw_for_all_sources():
    controller = FaceAttentionController(
        _config(max_yaw_degrees=20.0, max_blended_yaw_degrees=15.0),
        random_seed=7,
    )
    controller.update_from_perception(
        _perception(1, azimuth=30.0, elevation=0.0), 1.0
    )
    source = np.zeros(7)

    low_weight, low_state = controller.apply(
        source,
        _sample("M1U0I0E0", "once", 250),
        1.0,
        touch_area="none",
    )
    assert math.isclose(math.degrees(low_weight[YAW_INDEX]), 15.0, abs_tol=1e-9)
    assert low_state["blended_yaw_limited"] is True
    assert low_state["blended_yaw_before_limit_degrees"] == 20.0

    high_weight, high_state = controller.apply(
        source,
        _sample("M2U1I0E0", "once", 125),
        1.1,
        touch_area="none",
    )
    assert math.isclose(math.degrees(high_weight[YAW_INDEX]), 15.0, abs_tol=1e-9)
    assert high_state["max_blended_yaw_degrees"] == 15.0
    assert high_state["blended_yaw_limited"] is True
    assert high_state["blended_yaw_before_limit_degrees"] == 18.0

    authored = source.copy()
    authored[YAW_INDEX] = math.radians(30.0)
    inactive, inactive_state = controller.apply(
        authored,
        _sample("M4U0I0E1", "loop", 20, 100),
        1.2,
        touch_area="none",
    )
    assert math.isclose(math.degrees(inactive[YAW_INDEX]), 15.0, abs_tol=1e-9)
    assert inactive_state["active"] is True
    assert inactive_state["policy_mode"] == "idle_face"
    assert inactive_state["blended_yaw_limited"] is True


def test_angry_response_tracks_face_and_locks_gaze_for_the_full_clip():
    source = np.array(
        [math.radians(-4.0), 0.2, math.radians(-12.0), 0.1, 0.2, 0.3, 0.4]
    )

    for frame in (0, 125, 250):
        sample = _sample("M2U1I0E0", "once", frame, 251)
        sample["joints"] = source.copy()
        controller = _controller(azimuth=20.0, elevation=8.0)
        adjusted, state = controller.apply(
            source, sample, 1.0, touch_area="none"
        )
        gaze = EyeGazeController(_config()).update(state, sample)

        assert state["policy_mode"] == "angry_response"
        assert state["mode"] == "angry_response"
        assert state["active"] is True
        assert math.isclose(state["weight"], 0.9, abs_tol=1e-9)
        assert math.isclose(
            adjusted[0], source[0] + 0.9 * (math.radians(8.0) - source[0])
        )
        assert math.isclose(
            adjusted[2], source[2] + 0.9 * (math.radians(20.0) - source[2])
        )
        np.testing.assert_allclose(
            adjusted[[1, 3, 4, 5, 6]], source[[1, 3, 4, 5, 6]]
        )
        assert gaze["source"] == "face"
        assert gaze["face_gain"] == 1.0


def test_tracking_window_leaves_authored_pose_untouched_outside_its_frames():
    controller = _controller()
    source = np.linspace(-0.2, 0.2, 7)

    adjusted, state = controller.apply(
        source,
        _sample("M2U0I1E0", "once", 220),
        1.0,
        touch_area="none",
    )

    np.testing.assert_allclose(adjusted, source)
    assert state["active"] is False
    assert state["policy_mode"] == "window"


def test_all_finite_face_lock_windows_share_the_twelve_frame_margin():
    assert FACE_LOCK_WINDOW_MARGIN_FRAMES == 12.0
    source = np.zeros(7)

    for code, phase, frame, frame_count in (
        ("M2U0I1E0", "once", 29, 251),
        ("M2U0I1E0", "once", 205, 251),
        ("M1U1I0E0", "once", 45, 251),
        ("M4U1I1E0", "once", 100, 465),
    ):
        adjusted, state = _controller(
            azimuth=20.0, elevation=8.0
        ).apply(
            source,
            _sample(code, phase, frame, frame_count),
            1.0,
            touch_area="none",
        )
        assert state["active"] is True, (code, phase, frame)
        assert not np.allclose(adjusted, source), (code, phase, frame)


def test_new_attention_is_not_double_applied_during_motion_transition():
    controller = _controller(azimuth=15.0, elevation=0.0)
    source_with_previous_attention = np.zeros(7)
    source_with_previous_attention[2] = math.radians(15.0)
    sample = _sample("M2U0I1E1", "loop", 20, 53)
    sample["motion_blend_weight"] = 0.0

    transition_start, state = controller.apply(
        source_with_previous_attention,
        sample,
        1.0,
        touch_area="none",
    )

    np.testing.assert_allclose(transition_start, source_with_previous_attention)
    assert state["active"] is False


def test_gentle_search_scans_away_then_locks_the_detected_face():
    source = np.zeros(7)

    away_controller = _controller(azimuth=20.0, elevation=6.0)
    away, away_state = away_controller.apply(
        source,
        _sample("M1U0I1E0", "once", 12),
        1.0,
        touch_area="none",
    )
    assert math.isclose(away[2], math.radians(-20.0), abs_tol=1e-9)
    assert math.isclose(away[0], 0.0, abs_tol=1e-9)
    assert away_state["mode"] == "search-away"

    earlier_turn_controller = _controller(azimuth=20.0, elevation=6.0)
    earlier_turn, earlier_turn_state = earlier_turn_controller.apply(
        source,
        _sample("M1U0I1E0", "once", 24),
        1.0,
        touch_area="none",
    )
    assert -math.radians(20.0) < earlier_turn[2] < math.radians(20.0)
    assert earlier_turn_state["mode"] == "search-turn-to-face"

    face_controller = _controller(azimuth=20.0, elevation=6.0)
    face, face_state = face_controller.apply(
        source,
        _sample("M1U0I1E0", "once", 60),
        1.0,
        touch_area="none",
    )
    assert math.isclose(face[2], math.radians(20.0), abs_tol=1e-9)
    assert math.isclose(face[0], math.radians(6.0), abs_tol=1e-9)
    assert face_state["mode"] == "search-face-lock"

    held_controller = _controller(azimuth=20.0, elevation=6.0)
    held, held_state = held_controller.apply(
        source,
        _sample("M1U0I1E0", "once", 160),
        1.0,
        touch_area="none",
    )
    assert math.isclose(held[2], math.radians(20.0), abs_tol=1e-9)
    assert math.isclose(held[0], math.radians(6.0), abs_tol=1e-9)
    assert held_state["mode"] == "search-face-lock"


def test_observation_actions_use_the_absolute_face_target_for_the_full_action():
    source = np.zeros(7)
    source[PITCH_INDEX] = math.radians(-7.0)
    source[YAW_INDEX] = math.radians(-18.0)
    samples = {
        "M1U0I0E0": _sample("M1U0I0E0", "once", 20),
        "M1U0I0E1": _sample("M1U0I0E1", "once", 20),
        "M1U0I1E1": _sample("M1U0I1E1", "once", 20),
        "M1U1I0E0": _sample("M1U1I0E0", "once", 20),
        "M1U1I0E1": _sample("M1U1I0E1", "entry", 20, 63),
        "M2U1I0E1": _sample("M2U1I0E1", "loop", 20, 37),
    }

    for code, sample in samples.items():
        tracked, state = _controller(
            azimuth=20.0, elevation=8.0
        ).apply(source, sample, 1.0, touch_area="none")
        assert state["active"] is True, code
        assert state["mode"] == "observation-face", code
        assert math.isclose(state["weight"], 1.0, abs_tol=1e-9), code
        assert math.isclose(
            tracked[PITCH_INDEX], math.radians(8.0), abs_tol=1e-9
        ), code
        assert math.isclose(
            tracked[YAW_INDEX], math.radians(20.0), abs_tol=1e-9
        ), code


def test_observation_actions_keep_authored_motion_until_a_face_is_available():
    source = np.linspace(-0.2, 0.2, 7)
    samples = {
        "M1U0I0E0": _sample("M1U0I0E0", "once", 20),
        "M1U0I0E1": _sample("M1U0I0E1", "once", 20),
        "M1U0I1E1": _sample("M1U0I1E1", "once", 20),
        "M1U1I0E0": _sample("M1U1I0E0", "once", 20),
        "M1U1I0E1": _sample("M1U1I0E1", "entry", 20, 63),
        "M2U1I0E1": _sample("M2U1I0E1", "loop", 20, 37),
    }

    for code, sample in samples.items():
        tracked, state = FaceAttentionController(
            _config(), random_seed=7
        ).apply(source, sample, 1.0, touch_area="none")
        np.testing.assert_allclose(tracked, source, err_msg=code)
        assert state["active"] is False, code
        assert state["target_status"] == "unavailable", code


def test_shy_initiation_preserves_look_away_then_locks_the_face_earlier():
    source = np.zeros(7)
    source[PITCH_INDEX] = math.radians(-6.0)
    source[YAW_INDEX] = math.radians(-15.0)

    away, away_state = _controller(azimuth=20.0, elevation=8.0).apply(
        source,
        _sample("M1U1I1E1", "once", 218, 401),
        1.0,
        touch_area="none",
    )
    np.testing.assert_allclose(away, source)
    assert away_state["active"] is False

    transition, transition_state = _controller(
        azimuth=20.0, elevation=8.0
    ).apply(
        source,
        _sample("M1U1I1E1", "once", 230, 401),
        1.0,
        touch_area="none",
    )
    assert 0.0 < transition_state["weight"] < 1.0
    assert source[PITCH_INDEX] < transition[PITCH_INDEX] < math.radians(8.0)
    assert source[YAW_INDEX] < transition[YAW_INDEX] < math.radians(20.0)

    tracked, tracked_state = _controller(azimuth=20.0, elevation=8.0).apply(
        source,
        _sample("M1U1I1E1", "once", 240, 401),
        1.0,
        touch_area="none",
    )
    assert tracked_state["active"] is True
    assert tracked_state["mode"] == "shy_initiation"
    assert math.isclose(tracked_state["weight"], 1.0, abs_tol=1e-9)
    assert math.isclose(tracked[PITCH_INDEX], math.radians(8.0), abs_tol=1e-9)
    assert math.isclose(tracked[YAW_INDEX], math.radians(20.0), abs_tol=1e-9)


def test_shy_peek_keeps_authored_look_away_and_low_weight_face_glances():
    source = np.zeros(7)
    source[PITCH_INDEX] = math.radians(-6.0)
    source[YAW_INDEX] = math.radians(-15.0)

    away, away_state = _controller(azimuth=20.0, elevation=8.0).apply(
        source,
        _sample("M1U1I1E0", "once", 0),
        1.0,
        touch_area="none",
    )
    np.testing.assert_allclose(away, source)
    assert away_state["active"] is False

    peek, peek_state = _controller(azimuth=20.0, elevation=8.0).apply(
        source,
        _sample("M1U1I1E0", "once", 18),
        1.0,
        touch_area="none",
    )
    assert peek_state["active"] is True
    assert math.isclose(peek_state["weight"], 0.12, abs_tol=1e-9)
    assert source[PITCH_INDEX] < peek[PITCH_INDEX] < math.radians(8.0)
    assert source[YAW_INDEX] < peek[YAW_INDEX] < math.radians(20.0)


def test_m1_tail_tracking_does_not_create_motion_without_a_motion_phase():
    controller = _controller(azimuth=20.0, elevation=8.0)
    source = np.linspace(-0.2, 0.2, 7)

    adjusted, state = controller.apply(
        source,
        _sample("M1U1I1E1", "unavailable", 0, 0),
        1.0,
        touch_area="none",
    )

    np.testing.assert_allclose(adjusted, source)
    assert state["active"] is False


def test_explicitly_disabled_actions_never_move_for_a_face_target():
    controller = _controller()
    source = np.linspace(-0.3, 0.3, 7)

    adjusted, state = controller.apply(
        source,
        _sample("M4U0I0E0", "loop", 80, 187),
        1.0,
        touch_area="none",
    )

    np.testing.assert_allclose(adjusted, source)
    assert state["active"] is False
    assert state["policy_mode"] == "off"


def test_touch_tracking_is_limited_to_belly_and_hands():
    source = np.zeros(7)
    controller = _controller(azimuth=20.0, elevation=0.0)

    blocked, blocked_state = controller.apply(
        source,
        _sample("M3U0I1E1", "loop", 20, 48),
        1.0,
        touch_area="head_front",
    )
    np.testing.assert_allclose(blocked, source)
    assert blocked_state["active"] is False

    allowed, allowed_state = controller.apply(
        source,
        _sample("M3U0I1E1", "loop", 20, 48),
        1.1,
        touch_area="belly",
    )
    assert allowed[2] > 0.0
    assert allowed_state["active"] is True
    assert allowed_state["touch_gated"] is True


def test_face_loss_keeps_the_last_spatial_anchor_without_timeout():
    controller = _controller(azimuth=15.0, elevation=0.0)
    source = np.zeros(7)
    sample = _sample("M2U0I1E1", "loop", 20, 53)

    visible, _ = controller.apply(source, sample, 1.0, touch_area="none")
    assert visible[2] > 0.0

    controller.update_from_perception(
        _perception(2, azimuth=None, now=1.1), 1.1
    )
    held, held_state = controller.apply(source, sample, 1.1, touch_area="none")
    assert held[2] > 0.0
    assert held_state["target_status"] == "anchored"

    anchored, anchored_state = controller.apply(
        source, sample, 101.31, touch_area="none"
    )
    assert anchored[2] > 0.0
    assert anchored_state["active"] is True
    assert anchored_state["target_status"] == "anchored"


def test_safety_actions_drop_face_tracking_immediately():
    controller = _controller(azimuth=15.0, elevation=0.0)
    source = np.zeros(7)
    tracked, _ = controller.apply(
        source,
        _sample("M2U0I1E1", "loop", 20, 53),
        1.0,
        touch_area="none",
    )
    assert tracked[2] > 0.0

    safe, state = controller.apply(
        source,
        _sample("SAFETY_OVERRIDE", "safe", 0, 1),
        1.01,
        touch_area="none",
    )
    np.testing.assert_allclose(safe, source)
    assert state["active"] is False
    assert state["mode"] == "safety_off"


def test_eye_gaze_uses_face_attention_weight_and_canvas_axis_signs():
    gaze = EyeGazeController(_config()).update({
        "active": True,
        "weight": 0.5,
        "target_yaw_degrees": 25.0,
        "target_pitch_degrees": 22.0,
    })

    assert gaze["coordinate_system"] == "face_canvas_pixels_x_right_y_down"
    assert gaze["left_x"] == gaze["right_x"] == -48.0
    assert gaze["left_y"] == gaze["right_y"] == -22.0
    assert gaze["source"] == "face"
    assert gaze["face_gain"] == 1.0
    assert gaze["active"] is True


def test_eye_gaze_is_zero_outside_the_active_face_tracking_window():
    controller = EyeGazeController(_config())

    gaze = controller.update({
        "active": False,
        "weight": 1.0,
        "target_yaw_degrees": -25.0,
        "target_pitch_degrees": -22.0,
    })

    assert gaze["active"] is False
    assert gaze["source_weight"] == 0.0
    assert {
        gaze[name] for name in ("left_x", "left_y", "right_x", "right_y")
    } == {0.0}


def test_eye_gaze_reuses_the_final_action_window_state():
    attention = _controller(azimuth=-25.0, elevation=22.0)
    gaze_controller = EyeGazeController(_config())
    source = np.zeros(7)

    _, tracking = attention.apply(
        source,
        _sample("M2U0I1E0", "once", 100),
        1.0,
        touch_area="none",
    )
    active_gaze = gaze_controller.update(tracking)
    assert active_gaze["left_x"] == active_gaze["right_x"] == 48.0
    assert active_gaze["left_y"] == active_gaze["right_y"] == -22.0

    _, outside = attention.apply(
        source,
        _sample("M2U0I1E0", "once", 220),
        1.1,
        touch_area="none",
    )
    assert EyeGazeController(_config()).update(outside)["active"] is False


def test_eye_gaze_keeps_the_spatial_anchor_while_face_box_is_lost():
    config = _config()
    attention = FaceAttentionController(config, random_seed=7)
    gaze_controller = EyeGazeController(config)
    attention.update_from_perception(
        _perception(1, azimuth=-25.0, elevation=0.0), 1.0
    )
    source = np.zeros(7)
    sample = _sample("M2U0I1E1", "loop", 20, 53)

    _, visible = attention.apply(source, sample, 1.0, touch_area="none")
    full_x = gaze_controller.update(visible)["left_x"]
    assert full_x > 0.0

    attention.update_from_perception(
        _perception(2, azimuth=None, now=1.1), 1.1
    )
    _, anchored = attention.apply(source, sample, 101.3, touch_area="none")
    anchored_gaze = gaze_controller.update(anchored)
    assert anchored["target_status"] == "anchored"
    assert anchored["target_gain"] == 1.0
    assert anchored_gaze["left_x"] == full_x
    assert anchored_gaze["source"] == "face"


def test_eye_gaze_environment_action_set_is_explicit_and_complete():
    assert ENVIRONMENT_GAZE_ACTION_CODES == {
        *(f"M1U{u}I{i}E{e}" for u in range(2) for i in range(2) for e in range(2)),
        "M2U1I0E1",
    }


def test_eye_gaze_environment_actions_follow_authored_head_pose():
    controller = EyeGazeController(_config())

    for code in ENVIRONMENT_GAZE_ACTION_CODES:
        gaze = controller.update(
            {"active": False},
            _gaze_sample(code, pitch_degrees=8.0, yaw_degrees=-10.0),
        )
        assert gaze["source"] == "authored"
        assert gaze["left_x"] == gaze["right_x"] == 14.0
        assert gaze["left_y"] == gaze["right_y"] == -5.6
        assert gaze["authored_yaw_degrees"] == -10.0
        assert gaze["authored_pitch_degrees"] == 8.0
        assert gaze["environment_action"] is True


def test_expanded_observation_head_tracking_does_not_expand_pupil_face_lock():
    source = np.zeros(7)
    source[PITCH_INDEX] = math.radians(-7.0)
    source[YAW_INDEX] = math.radians(-18.0)
    cases = (
        ("M1U0I0E0", "once", 20, 251),
        ("M1U0I0E1", "once", 20, 251),
        ("M1U1I0E0", "once", 20, 251),
        ("M1U1I0E1", "entry", 20, 63),
        ("M1U1I1E1", "once", 240, 401),
        ("M2U1I0E1", "loop", 20, 37),
    )

    for code, phase, frame, frame_count in cases:
        sample = _gaze_sample(
            code, pitch_degrees=-7.0, yaw_degrees=-18.0, phase=phase
        )
        sample.update(frame=frame, frame_count=frame_count)
        tracked, state = _controller(
            azimuth=20.0, elevation=8.0
        ).apply(source, sample, 1.0, touch_area="none")
        gaze = EyeGazeController(_config()).update(state, sample)

        assert state["active"] is True, code
        assert not np.allclose(
            tracked[[PITCH_INDEX, YAW_INDEX]],
            source[[PITCH_INDEX, YAW_INDEX]],
        )
        assert state["gaze_active"] is False, code
        assert state["gaze_weight"] == 0.0, code
        assert gaze["source"] == "authored", code


def test_gentle_search_head_stays_locked_after_search_without_extending_gaze():
    source = np.zeros(7)
    sample = _gaze_sample(
        "M1U0I1E0", pitch_degrees=0.0, yaw_degrees=0.0
    )
    sample.update(frame=160, frame_count=251)

    tracked, state = _controller(
        azimuth=20.0, elevation=8.0
    ).apply(source, sample, 1.0, touch_area="none")
    gaze = EyeGazeController(_config()).update(state, sample)

    assert math.isclose(tracked[PITCH_INDEX], math.radians(8.0), abs_tol=1e-9)
    assert math.isclose(tracked[YAW_INDEX], math.radians(20.0), abs_tol=1e-9)
    assert state["mode"] == "search-face-lock"
    assert state["gaze_active"] is False
    assert gaze["source"] == "authored"


def test_eye_gaze_non_environment_actions_remain_centred():
    gaze = EyeGazeController(_config()).update(
        {"active": False},
        _gaze_sample("M2U0I0E0", pitch_degrees=12.0, yaw_degrees=20.0),
    )

    assert gaze["source"] == "center"
    assert gaze["active"] is False
    assert gaze["environment_action"] is False
    assert {
        gaze[name] for name in ("left_x", "left_y", "right_x", "right_y")
    } == {0.0}


def test_eye_gaze_face_lock_overrides_environment_authored_pose():
    gaze = EyeGazeController(_config()).update(
        {
            "enabled": True,
            "active": True,
            "mode": "m1-tail",
            "weight": 0.4,
            "target_yaw_degrees": -25.0,
            "target_pitch_degrees": 22.0,
        },
        _gaze_sample("M1U0I0E0", pitch_degrees=-10.0, yaw_degrees=12.0),
    )

    assert gaze["source"] == "face"
    assert gaze["face_gain"] == 1.0
    assert gaze["left_x"] == gaze["right_x"] == 48.0
    assert gaze["left_y"] == gaze["right_y"] == -22.0
    assert gaze["authored_x_pixels"] == 0.0
    assert gaze["authored_y_pixels"] == 0.0


def test_eye_gaze_gentle_search_looks_with_authored_pose_until_turn_to_face():
    controller = EyeGazeController(_config())
    sample = _gaze_sample("M1U0I1E0", yaw_degrees=10.0)
    tracking = {
        "enabled": True,
        "active": True,
        "weight": 1.0,
        "target_yaw_degrees": -25.0,
        "target_pitch_degrees": 0.0,
    }

    away = controller.update({**tracking, "mode": "search-away"}, sample)
    assert away["source"] == "authored"
    assert away["left_x"] == away["right_x"] == -14.0
    assert away["face_gain"] == 0.0

    turn = controller.update(
        {**tracking, "active": False, "mode": "search-turn-to-face"},
        sample,
    )
    assert turn["source"] == "face"
    assert turn["left_x"] == turn["right_x"] == 48.0


def test_new_m1_gaze_windows_lead_head_tracking_and_preserve_authored_scans():
    cases = (
        ("M1U0I0E1", "once", 45, "authored", 0.0),
        ("M1U0I0E1", "once", 70, "face", 0.40),
        ("M1U0I0E1", "once", 100, "authored", 0.0),
        ("M1U0I0E1", "once", 180, "face", 0.40),
        ("M1U1I0E0", "once", 30, "authored", 0.0),
        ("M1U1I0E0", "once", 80, "face", 0.40),
        ("M1U1I0E1", "entry", 62, "authored", 0.0),
        ("M1U1I0E1", "loop", 16, "authored", 0.0),
        ("M1U1I0E1", "exit", 5, "face", 0.40),
        ("M1U1I0E1", "exit", 20, "face", 0.40),
    )
    source = np.zeros(7)
    source[2] = math.radians(-10.0)

    for code, phase, frame, gaze_source, gaze_weight in cases:
        sample = _gaze_sample(
            code, pitch_degrees=4.0, yaw_degrees=-10.0, phase=phase
        )
        sample.update(frame=frame, frame_count=251)
        attention = _controller(azimuth=-20.0, elevation=8.0)
        _, state = attention.apply(source, sample, 1.0, touch_area="none")
        gaze = EyeGazeController(_config()).update(state, sample)
        assert gaze["source"] == gaze_source, (code, phase, frame)
        assert math.isclose(
            state["gaze_weight"], gaze_weight, abs_tol=1e-6
        ), (code, phase, frame)


def test_shy_peek_eyes_glance_at_face_more_than_the_head_turns():
    attention = _controller(azimuth=20.0, elevation=8.0)
    gaze_controller = EyeGazeController(_config())
    source = np.zeros(7)
    source[2] = math.radians(-19.95)

    peek_sample = _gaze_sample(
        "M1U1I1E0", pitch_degrees=3.2, yaw_degrees=-19.95
    )
    peek_sample.update(frame=18, frame_count=251)
    peek_head, peek_state = attention.apply(
        source, peek_sample, 1.0, touch_area="none"
    )
    peek_gaze = gaze_controller.update(peek_state, peek_sample)
    assert peek_state["active"] is True
    assert math.isclose(peek_state["weight"], 0.12, abs_tol=1e-6)
    assert math.isclose(peek_state["gaze_weight"], 0.28, abs_tol=1e-6)
    assert peek_state["gaze_weight"] > peek_state["weight"]
    assert peek_gaze["source"] == "face"
    assert 0.0 < peek_gaze["face_gain"] < 1.0
    assert source[2] < peek_head[2] < math.radians(-15.0)

    away_sample = _gaze_sample(
        "M1U1I1E0", pitch_degrees=-2.0, yaw_degrees=-11.0
    )
    away_sample.update(frame=0, frame_count=251)
    away_head, away_state = attention.apply(
        source, away_sample, 1.1, touch_area="none"
    )
    np.testing.assert_allclose(away_head, source)
    away_gaze = gaze_controller.update(away_state, away_sample)
    assert away_state["gaze_weight"] == 0.0
    assert away_gaze["source"] == "authored"


def test_eye_gaze_face_weight_reaches_full_range_at_m1_tail_strength():
    controller = EyeGazeController(_config())
    base = {
        "enabled": True,
        "active": True,
        "mode": "m1-tail",
        "target_yaw_degrees": 25.0,
        "target_pitch_degrees": 22.0,
    }

    half = controller.update({**base, "weight": 0.2})
    assert half["face_gain"] == 0.5
    assert half["left_x"] == half["right_x"] == -24.0
    assert half["left_y"] == half["right_y"] == -11.0

    full = controller.update({**base, "weight": 0.4})
    assert full["face_gain"] == 1.0
    assert full["left_x"] == full["right_x"] == -48.0
    assert full["left_y"] == full["right_y"] == -22.0


def test_eye_gaze_authored_axis_signs_and_limits():
    controller = EyeGazeController(_config())

    positive = controller.update(
        {"active": False},
        _gaze_sample("M1U0I0E0", pitch_degrees=30.0, yaw_degrees=30.0),
    )
    assert positive["left_x"] == positive["right_x"] == -18.0
    assert positive["left_y"] == positive["right_y"] == -10.0

    negative = controller.update(
        {"active": False},
        _gaze_sample("M2U1I0E1", pitch_degrees=-30.0, yaw_degrees=-30.0),
    )
    assert negative["left_x"] == negative["right_x"] == 18.0
    assert negative["left_y"] == negative["right_y"] == 10.0


def test_eye_gaze_safety_and_disabled_states_force_center():
    sample = _gaze_sample("M1U0I0E0", yaw_degrees=10.0, phase="safe")
    safe = EyeGazeController(_config()).update(
        {
            "enabled": True,
            "active": True,
            "mode": "track",
            "weight": 1.0,
            "target_yaw_degrees": -25.0,
        },
        sample,
    )
    disabled = EyeGazeController(_config(gaze_enabled=False)).update(
        {"active": False},
        _gaze_sample("M1U0I0E0", yaw_degrees=10.0),
    )

    assert safe["source"] == disabled["source"] == "center"
    assert safe["active"] is disabled["active"] is False
    assert safe["left_x"] == disabled["left_x"] == 0.0


def test_eye_gaze_smoothing_keeps_normal_source_changes_continuous():
    controller = EyeGazeController(_config(gaze_smoothing_seconds=0.18))
    center_sample = _gaze_sample("M4U0I0E1")
    authored_sample = _gaze_sample("M1U0I0E0", yaw_degrees=-10.0)
    face_tracking = {
        "enabled": True,
        "active": True,
        "mode": "m1-tail",
        "weight": 0.4,
        "target_gain": 1.0,
        "target_yaw_degrees": 25.0,
        "target_pitch_degrees": 0.0,
    }

    assert controller.update({"active": False}, center_sample, now=0.0)["left_x"] == 0.0
    authored_start = controller.update(
        {"active": False}, authored_sample, now=0.0
    )
    assert authored_start["left_x"] == 0.0
    assert authored_start["target_left_x"] == 14.0
    assert authored_start["smoothing_active"] is True

    authored_mid = controller.update(
        {"active": False}, authored_sample, now=0.18
    )
    assert 0.0 < authored_mid["left_x"] < authored_mid["target_left_x"]

    before_switch = controller.update(
        {"active": False}, authored_sample, now=0.20
    )
    face_start = controller.update(face_tracking, authored_sample, now=0.20)
    assert face_start["source"] == "face"
    assert face_start["target_left_x"] == -48.0
    assert face_start["left_x"] == before_switch["left_x"]

    face_mid = controller.update(face_tracking, authored_sample, now=0.38)
    assert face_mid["target_left_x"] < face_mid["left_x"] < face_start["left_x"]

    center_start = controller.update(
        {"active": False}, center_sample, now=0.38
    )
    assert center_start["left_x"] == face_mid["left_x"]
    center_mid = controller.update(
        {"active": False}, center_sample, now=0.56
    )
    assert abs(center_mid["left_x"]) < abs(center_start["left_x"])


def test_eye_gaze_safety_center_bypasses_normal_smoothing():
    controller = EyeGazeController(_config(gaze_smoothing_seconds=0.18))
    sample = _gaze_sample("M1U0I0E0", yaw_degrees=-10.0)
    controller.update({"active": False}, sample, now=0.0)
    moving = controller.update({"active": False}, sample, now=0.18)
    assert moving["left_x"] > 0.0

    safe = controller.update(
        {"active": False},
        _gaze_sample("COMMAND_STOP", phase="safe"),
        now=0.19,
    )
    assert safe["left_x"] == safe["right_x"] == 0.0
    assert safe["smoothing_active"] is False


def test_motion_player_commits_displayed_attention_pose_for_next_transition():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    player = MotionPlayer(library, blend_seconds=0.35)
    player.request("M2U0I0E0", 0.0)
    sample = player.sample(0.2)
    displayed = sample["joints"].copy()
    displayed[2] += math.radians(12.0)

    player.commit_output_pose(displayed)
    player.request("M2U0I0E1", 0.2)

    np.testing.assert_allclose(player.blend_from, displayed)


def test_physical_output_wires_live_perception_through_face_attention():
    source = inspect.getsource(output_service.output_worker)
    assert "FaceAttentionController" in source
    assert "update_from_perception" in source
    assert "face_attention.apply" in source
    assert "head_velocity_limiter.apply" in source
    assert "face_attention.commit_output_pose(limited_joints, started)" in source
    assert "player.commit_output_pose(limited_joints, started)" in source
