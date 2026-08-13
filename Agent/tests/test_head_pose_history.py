from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from bangboo_agent.head_pose_history import ActualHeadPoseHistory
from bangboo_agent.output_service import Ros2Publisher


def test_interpolates_actual_pose_on_pi_monotonic_timeline():
    history = ActualHeadPoseHistory(
        history_seconds=5.0, max_interpolation_gap_seconds=0.05
    )
    history.append(10.00, 0.0, 0.1, 0.2, sequence=1)
    history.append(10.02, 0.2, 0.3, 0.4, sequence=2)

    match = history.lookup(10.01)

    assert match["status"] == "interpolated_actual_feedback"
    assert match["interpolation_fraction"] == pytest.approx(0.5)
    assert match["pose"] == pytest.approx((0.1, 0.2, 0.3))


def test_rejects_capture_outside_history_or_across_feedback_gap():
    history = ActualHeadPoseHistory(max_interpolation_gap_seconds=0.05)
    history.append(10.0, 0.0, 0.0, 0.0)
    history.append(10.2, 0.2, 0.0, 0.0)

    assert history.lookup(9.9)["status"] == "actual_feedback_outside_history"
    assert history.lookup(10.1)["status"] == "actual_feedback_interpolation_gap"
    assert history.lookup(10.3)["status"] == "actual_feedback_outside_history"


def test_history_is_bounded_and_reports_latest_diagnostics():
    history = ActualHeadPoseHistory(history_seconds=1.0)
    history.append(1.0, 0.0, 0.0, 0.0, sequence=1)
    history.append(2.1, math.radians(3.0), 0.0, 0.0, sequence=2)

    snapshot = history.snapshot(2.2)

    # Keep one sample before the cutoff so a capture exactly on the history
    # boundary can still be bracketed and interpolated.
    assert snapshot["sample_count"] == 2
    assert snapshot["latest_sequence"] == 2
    assert snapshot["latest_pitch_degrees"] == pytest.approx(3.0)
    assert snapshot["latest_age_seconds"] == pytest.approx(0.1)


def test_out_of_order_feedback_is_not_inserted():
    history = ActualHeadPoseHistory()
    history.append(2.0, 0.0, 0.0, 0.0)

    assert history.append(1.0, 1.0, 1.0, 1.0) is False
    assert history.out_of_order_samples == 1


def test_ros_feedback_callback_uses_published_pi_monotonic_timestamp(monkeypatch):
    publisher = object.__new__(Ros2Publisher)
    publisher.actual_pose_clock_tolerance_seconds = 1.0
    publisher.actual_pose_history = ActualHeadPoseHistory()
    publisher.actual_pose_received = 0
    publisher.actual_pose_invalid = 0
    publisher.actual_pose_clock_mismatch = 0
    monkeypatch.setattr("bangboo_agent.output_service.time.monotonic", lambda: 10.0)
    message = SimpleNamespace(
        valid=True,
        monotonic_ns=9_900_000_000,
        pitch=0.1,
        roll=0.2,
        yaw=0.3,
        sequence=17,
    )

    publisher._on_actual_head_pose(message)

    assert publisher.actual_pose_received == 1
    assert publisher.actual_pose_invalid == 0
    assert publisher.actual_pose_clock_mismatch == 0
    assert publisher.actual_pose_history.lookup(9.9)["pose"] == \
        pytest.approx((0.1, 0.2, 0.3))


def test_ros_feedback_callback_rejects_wrong_monotonic_clock(monkeypatch):
    publisher = object.__new__(Ros2Publisher)
    publisher.actual_pose_clock_tolerance_seconds = 0.5
    publisher.actual_pose_history = ActualHeadPoseHistory()
    publisher.actual_pose_received = 0
    publisher.actual_pose_invalid = 0
    publisher.actual_pose_clock_mismatch = 0
    monkeypatch.setattr("bangboo_agent.output_service.time.monotonic", lambda: 10.0)

    publisher._on_actual_head_pose(SimpleNamespace(
        valid=True,
        monotonic_ns=1_000_000_000,
        pitch=0.1,
        roll=0.2,
        yaw=0.3,
        sequence=18,
    ))

    assert publisher.actual_pose_clock_mismatch == 1
    assert publisher.actual_pose_history.snapshot(10.0)["sample_count"] == 0
