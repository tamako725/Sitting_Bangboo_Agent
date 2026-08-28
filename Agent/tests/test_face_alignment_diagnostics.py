from __future__ import annotations

import csv
import json
import math

from bangboo_agent.face_alignment_diagnostics import (
    BufferedFaceAlignmentRecorder,
    build_shadow_row,
)
from bangboo_agent.face_geometry import face_target_point


def _event() -> dict:
    capture_pose = (0.0, 0.0, math.radians(5.0))
    apply_pose = (0.0, 0.0, math.radians(15.0))
    ray_pitch = math.radians(2.0)
    ray_yaw = math.radians(3.0)
    aligned_target = (capture_pose[0] + ray_pitch, capture_pose[2] + ray_yaw)
    aligned_point = face_target_point(
        azimuth=ray_yaw,
        elevation=ray_pitch,
        distance=0.65,
        coordinate_frame="head_mounted_screen",
        fixed_origin=(0.0, 0.0, 0.0),
        capture_pose=capture_pose,
    )
    return {
        "perception_sequence": 7,
        "vision_sequence": 11,
        "frame_ref": {"stream_session_id": "session", "frame_id": 23},
        "track_id": "user_1",
        "action": "M1U0I1E1",
        "phase": "once",
        "frame": 12,
        "capture_timestamp_exact": True,
        "capture_timestamp_source": "pi_video_frame_clock",
        "capture_pose_match_status": "interpolated_actual_feedback",
        "capture_pose_match": {
            "before_monotonic_at": 9.99,
            "after_monotonic_at": 10.01,
            "gap_seconds": 0.02,
            "interpolation_fraction": 0.5,
        },
        "capture_monotonic": 10.0,
        "vision_received_monotonic": 10.3,
        "apply_monotonic": 10.4,
        "apply_pose_monotonic": 10.39,
        "camera_ray_pitch_rad": ray_pitch,
        "camera_ray_yaw_rad": ray_yaw,
        "capture_pose_rad": capture_pose,
        "apply_pose_rad": apply_pose,
        "aligned_target_rad": aligned_target,
        "aligned_target_point_m": aligned_point.tolist(),
        "aligned_solution_error_deg": 0.0,
        "aligned_target_reachable": True,
        "aligned_target_pitch_saturated": False,
        "aligned_target_yaw_saturated": False,
        "camera_coordinate_frame": "head_mounted_screen",
        "target_distance_meters": 0.65,
        "fixed_camera_origin": (0.0, 0.0, 0.0),
        "max_pitch_rad": math.radians(22.0),
        "max_yaw_rad": math.radians(25.0),
    }


def test_shadow_row_replays_same_ray_with_apply_time_pose():
    row = build_shadow_row(_event(), 1)

    assert math.isclose(row["capture_to_apply_ms"], 400.0, abs_tol=1e-9)
    assert math.isclose(row["pose_delta_yaw_deg"], 10.0, abs_tol=1e-9)
    assert math.isclose(row["aligned_target_yaw_deg"], 8.0, abs_tol=1e-9)
    assert math.isclose(row["unaligned_target_yaw_deg"], 18.0, abs_tol=1e-9)
    assert math.isclose(row["alignment_error_yaw_deg"], 10.0, abs_tol=1e-9)
    assert math.isclose(row["alignment_error_norm_deg"], 10.0, abs_tol=1e-9)


def test_recorder_buffers_and_writes_once_on_close(tmp_path):
    output = tmp_path / "face-alignment.csv"
    recorder = BufferedFaceAlignmentRecorder(output, max_samples=10)
    recorder.submit(_event())

    summary = recorder.close()

    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    saved_summary = json.loads(output.with_suffix(".summary.json").read_text())
    assert len(rows) == 1
    assert rows[0]["track_id"] == "user_1"
    assert float(rows[0]["shadow_compute_us"]) > 0.0
    assert summary["samples"] == saved_summary["samples"] == 1
    assert summary["queue_dropped"] == 0
