#!/usr/bin/env python3
"""Summarize the full-load capture-time versus receive-time shadow CSV."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import statistics


METRICS = (
    "capture_to_receive_ms",
    "receive_to_apply_ms",
    "capture_to_apply_ms",
    "apply_pose_age_ms",
    "actual_feedback_gap_ms",
    "pose_delta_pitch_deg",
    "pose_delta_roll_deg",
    "pose_delta_yaw_deg",
    "pose_delta_norm_deg",
    "alignment_error_pitch_deg",
    "alignment_error_yaw_deg",
    "alignment_error_norm_deg",
    "unaligned_on_aligned_target_error_deg",
    "target_point_displacement_m",
    "shadow_compute_us",
)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def numeric(rows: list[dict[str, str]], name: str) -> list[float]:
    result = []
    for row in rows:
        try:
            value = float(row.get(name, ""))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            result.append(value)
    return result


def main() -> int:
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=str(
            project / "runtime/logs/face-alignment-full-load-latest.csv"
        ),
    )
    args = parser.parse_args()
    path = Path(args.csv_path)
    if not path.is_file():
        parser.error(f"shadow CSV does not exist: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    print(f"file={path}")
    print(f"samples={len(rows)}")
    if not rows:
        return 0
    exact = sum(row.get("capture_timestamp_exact", "").lower() == "true" for row in rows)
    print(f"exact_capture_timestamps={exact}/{len(rows)}")
    print("metric                                      avg        p50        p95        p99        max")
    for name in METRICS:
        values = numeric(rows, name)
        if not values:
            continue
        numbers = (
            statistics.fmean(values),
            percentile(values, 0.50),
            percentile(values, 0.95),
            percentile(values, 0.99),
            max(values),
        )
        print(f"{name:<40}" + "".join(f"{value:11.4f}" for value in numbers))
    large = numeric(rows, "alignment_error_norm_deg")
    for threshold in (1.0, 3.0, 5.0, 10.0):
        count = sum(value > threshold for value in large)
        print(
            f"alignment_error_gt_{threshold:g}_deg={count}/{len(large)} "
            f"({100.0 * count / max(1, len(large)):.3f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
