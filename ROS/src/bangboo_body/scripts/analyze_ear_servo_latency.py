#!/usr/bin/env python3
"""Summarize the T0-T9 latency CSV emitted by ear_servo_control_node."""

import argparse
import csv
import math
from pathlib import Path


METRICS = (
    "wake_jitter_us",
    "read_tx_us",
    "first_byte_wait_us",
    "response_collection_us",
    "feedback_wait_us",
    "read_total_us",
    "compute_us",
    "current_write_us",
    "feedback_to_write_us",
    "cycle_us",
    "deadline_slack_us",
    "target_age_at_write_us",
)


def percentile(values, fraction):
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", nargs="?", default="/tmp/ear_servo_latency.csv")
    parser.add_argument(
        "--include-startup",
        action="store_true",
        help="include startup_home cycles in latency percentiles",
    )
    args = parser.parse_args()

    path = Path(args.csv_path)
    if not path.is_file():
        parser.error(f"latency CSV does not exist: {path}")

    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    selected = [
        row
        for row in rows
        if args.include_startup or row.get("startup_homing") != "1"
    ]
    successful = [row for row in selected if row.get("success") == "1"]
    failures = len(selected) - len(successful)
    deadline_misses = sum(
        1
        for row in selected
        if float(row.get("deadline_slack_us", "-1")) < 0
    )

    print(f"file={path}")
    print(
        f"samples={len(selected)} success={len(successful)} failures={failures} "
        f"deadline_misses={deadline_misses} startup_included={args.include_startup}"
    )
    print("metric                         avg_ms   p50_ms   p95_ms   p99_ms  p99.9_ms   max_ms")
    for metric in METRICS:
        values = [
            float(row[metric])
            for row in successful
            if row.get(metric) not in (None, "", "-1")
        ]
        if not values:
            continue
        average = sum(values) / len(values)
        numbers = (
            average,
            percentile(values, 0.50),
            percentile(values, 0.95),
            percentile(values, 0.99),
            percentile(values, 0.999),
            max(values),
        )
        print(f"{metric:<29}" + "".join(f"{value / 1000:9.3f}" for value in numbers))

    if failures:
        print("failure samples:")
        for row in [row for row in selected if row.get("success") != "1"][:10]:
            print(f"  sequence={row.get('sequence')} error={row.get('error', '')}")
        if failures > 10:
            print(f"  ... {failures - 10} more")


if __name__ == "__main__":
    main()
