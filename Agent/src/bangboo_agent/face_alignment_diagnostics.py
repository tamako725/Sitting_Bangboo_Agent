from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import queue
import threading
import time
from typing import Any

import numpy as np

from .face_geometry import (
    face_target_point,
    screen_aim_error_degrees,
    solve_screen_aim,
)
from .realtime import apply_current_thread_schedule, set_current_thread_name


CSV_FIELDS = (
    "schema_version",
    "record_sequence",
    "perception_sequence",
    "vision_sequence",
    "stream_session_id",
    "frame_id",
    "track_id",
    "action",
    "phase",
    "frame",
    "capture_timestamp_exact",
    "capture_timestamp_source",
    "capture_pose_match_status",
    "camera_coordinate_frame",
    "capture_monotonic_ns",
    "vision_received_monotonic_ns",
    "apply_monotonic_ns",
    "capture_to_receive_ms",
    "receive_to_apply_ms",
    "capture_to_apply_ms",
    "apply_pose_monotonic_ns",
    "apply_pose_age_ms",
    "actual_feedback_before_ns",
    "actual_feedback_after_ns",
    "actual_feedback_gap_ms",
    "actual_feedback_interpolation_fraction",
    "camera_ray_pitch_deg",
    "camera_ray_yaw_deg",
    "capture_pose_pitch_deg",
    "capture_pose_roll_deg",
    "capture_pose_yaw_deg",
    "apply_pose_pitch_deg",
    "apply_pose_roll_deg",
    "apply_pose_yaw_deg",
    "pose_delta_pitch_deg",
    "pose_delta_roll_deg",
    "pose_delta_yaw_deg",
    "pose_delta_norm_deg",
    "aligned_target_pitch_deg",
    "aligned_target_yaw_deg",
    "unaligned_target_pitch_deg",
    "unaligned_target_yaw_deg",
    "alignment_error_pitch_deg",
    "alignment_error_yaw_deg",
    "alignment_error_norm_deg",
    "aligned_solution_error_deg",
    "unaligned_solution_error_deg",
    "unaligned_on_aligned_target_error_deg",
    "target_point_displacement_m",
    "aligned_target_reachable",
    "aligned_target_pitch_saturated",
    "aligned_target_yaw_saturated",
    "unaligned_target_reachable",
    "unaligned_target_pitch_saturated",
    "unaligned_target_yaw_saturated",
    "shadow_compute_us",
)


def _degrees(value: float) -> float:
    return math.degrees(float(value))


def _nanoseconds(value: float | None) -> int | str:
    if value is None or not math.isfinite(float(value)):
        return ""
    return int(round(float(value) * 1_000_000_000.0))


def _milliseconds_between(end: float | None, start: float | None) -> float | str:
    if end is None or start is None:
        return ""
    values = float(end), float(start)
    if not all(math.isfinite(value) for value in values):
        return ""
    return (values[0] - values[1]) * 1000.0


def _shadow_target(event: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    pose = tuple(float(value) for value in event["apply_pose_rad"])
    ray_pitch = float(event["camera_ray_pitch_rad"])
    ray_yaw = float(event["camera_ray_yaw_rad"])
    target = face_target_point(
        azimuth=ray_yaw,
        elevation=ray_pitch,
        distance=float(event["target_distance_meters"]),
        coordinate_frame=str(event["camera_coordinate_frame"]),
        fixed_origin=event["fixed_camera_origin"],
        capture_pose=pose,
    )
    pitch_limit = float(event["max_pitch_rad"])
    yaw_limit = float(event["max_yaw_rad"])
    if event["camera_coordinate_frame"] == "fixed_robot_base":
        solution = solve_screen_aim(
            target,
            roll=pose[1],
            initial_pitch=pose[0] + ray_pitch,
            initial_yaw=pose[2] + ray_yaw,
            pitch_limits=(-pitch_limit, pitch_limit),
            yaw_limits=(-yaw_limit, yaw_limit),
        )
        return target, {
            "pitch": solution.pitch,
            "yaw": solution.yaw,
            "error_degrees": solution.error_degrees,
            "reachable": solution.reachable,
            "pitch_saturated": solution.pitch_saturated,
            "yaw_saturated": solution.yaw_saturated,
        }
    pitch = float(np.clip(pose[0] + ray_pitch, -pitch_limit, pitch_limit))
    yaw = float(np.clip(pose[2] + ray_yaw, -yaw_limit, yaw_limit))
    error = screen_aim_error_degrees(pitch, pose[1], yaw, target)
    return target, {
        "pitch": pitch,
        "yaw": yaw,
        "error_degrees": error,
        "reachable": error <= 0.05,
        "pitch_saturated": abs(pitch) >= pitch_limit - 1e-7,
        "yaw_saturated": abs(yaw) >= yaw_limit - 1e-7,
    }


def build_shadow_row(event: dict[str, Any], record_sequence: int) -> dict[str, Any]:
    """Build one counterfactual row without changing the production target."""
    capture_pose = tuple(float(value) for value in event["capture_pose_rad"])
    apply_pose = tuple(float(value) for value in event["apply_pose_rad"])
    aligned_target = tuple(float(value) for value in event["aligned_target_rad"])
    aligned_point = np.asarray(event["aligned_target_point_m"], dtype=np.float64)
    unaligned_point, unaligned = _shadow_target(event)
    pose_delta = tuple(
        _degrees(apply_pose[index] - capture_pose[index]) for index in range(3)
    )
    target_delta = (
        _degrees(unaligned["pitch"] - aligned_target[0]),
        _degrees(unaligned["yaw"] - aligned_target[1]),
    )
    received_at = event.get("vision_received_monotonic")
    capture_at = float(event["capture_monotonic"])
    apply_at = float(event["apply_monotonic"])
    apply_pose_at = event.get("apply_pose_monotonic")
    match = event.get("capture_pose_match") or {}
    frame_ref = event.get("frame_ref") or {}
    return {
        "schema_version": 1,
        "record_sequence": int(record_sequence),
        "perception_sequence": event.get("perception_sequence", ""),
        "vision_sequence": event.get("vision_sequence", ""),
        "stream_session_id": frame_ref.get("stream_session_id", ""),
        "frame_id": frame_ref.get("frame_id", ""),
        "track_id": event.get("track_id", ""),
        "action": event.get("action", ""),
        "phase": event.get("phase", ""),
        "frame": event.get("frame", ""),
        "capture_timestamp_exact": bool(event.get("capture_timestamp_exact")),
        "capture_timestamp_source": event.get("capture_timestamp_source", ""),
        "capture_pose_match_status": event.get("capture_pose_match_status", ""),
        "camera_coordinate_frame": event["camera_coordinate_frame"],
        "capture_monotonic_ns": _nanoseconds(capture_at),
        "vision_received_monotonic_ns": _nanoseconds(received_at),
        "apply_monotonic_ns": _nanoseconds(apply_at),
        "capture_to_receive_ms": _milliseconds_between(received_at, capture_at),
        "receive_to_apply_ms": _milliseconds_between(apply_at, received_at),
        "capture_to_apply_ms": _milliseconds_between(apply_at, capture_at),
        "apply_pose_monotonic_ns": _nanoseconds(apply_pose_at),
        "apply_pose_age_ms": _milliseconds_between(apply_at, apply_pose_at),
        "actual_feedback_before_ns": _nanoseconds(match.get("before_monotonic_at")),
        "actual_feedback_after_ns": _nanoseconds(match.get("after_monotonic_at")),
        "actual_feedback_gap_ms": (
            float(match["gap_seconds"]) * 1000.0
            if match.get("gap_seconds") is not None else ""
        ),
        "actual_feedback_interpolation_fraction": match.get(
            "interpolation_fraction", ""
        ),
        "camera_ray_pitch_deg": _degrees(event["camera_ray_pitch_rad"]),
        "camera_ray_yaw_deg": _degrees(event["camera_ray_yaw_rad"]),
        "capture_pose_pitch_deg": _degrees(capture_pose[0]),
        "capture_pose_roll_deg": _degrees(capture_pose[1]),
        "capture_pose_yaw_deg": _degrees(capture_pose[2]),
        "apply_pose_pitch_deg": _degrees(apply_pose[0]),
        "apply_pose_roll_deg": _degrees(apply_pose[1]),
        "apply_pose_yaw_deg": _degrees(apply_pose[2]),
        "pose_delta_pitch_deg": pose_delta[0],
        "pose_delta_roll_deg": pose_delta[1],
        "pose_delta_yaw_deg": pose_delta[2],
        "pose_delta_norm_deg": math.sqrt(sum(value * value for value in pose_delta)),
        "aligned_target_pitch_deg": _degrees(aligned_target[0]),
        "aligned_target_yaw_deg": _degrees(aligned_target[1]),
        "unaligned_target_pitch_deg": _degrees(unaligned["pitch"]),
        "unaligned_target_yaw_deg": _degrees(unaligned["yaw"]),
        "alignment_error_pitch_deg": target_delta[0],
        "alignment_error_yaw_deg": target_delta[1],
        "alignment_error_norm_deg": math.hypot(*target_delta),
        "aligned_solution_error_deg": event["aligned_solution_error_deg"],
        "unaligned_solution_error_deg": unaligned["error_degrees"],
        "unaligned_on_aligned_target_error_deg": screen_aim_error_degrees(
            unaligned["pitch"], apply_pose[1], unaligned["yaw"], aligned_point
        ),
        "target_point_displacement_m": float(
            np.linalg.norm(unaligned_point - aligned_point)
        ),
        "aligned_target_reachable": bool(event["aligned_target_reachable"]),
        "aligned_target_pitch_saturated": bool(
            event["aligned_target_pitch_saturated"]
        ),
        "aligned_target_yaw_saturated": bool(
            event["aligned_target_yaw_saturated"]
        ),
        "unaligned_target_reachable": bool(unaligned["reachable"]),
        "unaligned_target_pitch_saturated": bool(unaligned["pitch_saturated"]),
        "unaligned_target_yaw_saturated": bool(unaligned["yaw_saturated"]),
    }


class BufferedFaceAlignmentRecorder:
    """Compute the shadow branch off-thread and write CSV once on shutdown."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_samples: int = 200_000,
        queue_size: int = 512,
        background_cpu: int | None = None,
        background_nice: int = 10,
    ) -> None:
        self.path = Path(path)
        self.summary_path = self.path.with_suffix(".summary.json")
        self.max_samples = max(1, int(max_samples))
        self._items: queue.Queue[dict[str, Any]] = queue.Queue(
            maxsize=max(1, int(queue_size))
        )
        self._records: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._submitted = 0
        self._queue_dropped = 0
        self._capacity_dropped = 0
        self._invalid = 0
        self._background_cpu = background_cpu
        self._background_nice = int(background_nice)
        self._thread = threading.Thread(
            target=self._run, name="face-align-shadow", daemon=True
        )
        self._thread.start()

    def submit(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._submitted += 1
        try:
            self._items.put_nowait(dict(event))
        except queue.Full:
            with self._lock:
                self._queue_dropped += 1

    def _run(self) -> None:
        set_current_thread_name("face-align")
        if self._background_cpu is not None:
            apply_current_thread_schedule(
                "face-alignment-shadow",
                cpu=int(self._background_cpu),
                policy="other",
                priority=0,
                nice=self._background_nice,
                strict=False,
            )
        while not self._stop.is_set() or not self._items.empty():
            try:
                event = self._items.get(timeout=0.2)
            except queue.Empty:
                continue
            if len(self._records) >= self.max_samples:
                with self._lock:
                    self._capacity_dropped += 1
                continue
            try:
                compute_started = time.perf_counter_ns()
                row = build_shadow_row(event, len(self._records) + 1)
                row["shadow_compute_us"] = (
                    time.perf_counter_ns() - compute_started
                ) / 1000.0
                self._records.append(row)
            except Exception:
                # Diagnostics must never terminate the background worker or
                # affect the production face target.
                with self._lock:
                    self._invalid += 1

    def snapshot(self) -> dict[str, int | str]:
        with self._lock:
            return {
                "path": str(self.path),
                "submitted": self._submitted,
                "samples": len(self._records),
                "queue_dropped": self._queue_dropped,
                "capacity_dropped": self._capacity_dropped,
                "invalid": self._invalid,
            }

    def close(self) -> dict[str, int | str]:
        self._stop.set()
        self._thread.join(timeout=3.0)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(self._records)
        temporary.replace(self.path)
        summary = {"schema_version": 1, **self.snapshot()}
        summary_temporary = self.summary_path.with_suffix(
            self.summary_path.suffix + ".tmp"
        )
        summary_temporary.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        summary_temporary.replace(self.summary_path)
        return summary
