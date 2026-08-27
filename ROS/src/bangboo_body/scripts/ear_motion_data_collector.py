#!/usr/bin/env python3
"""Collect aligned production ear targets and feedback without runtime disk writes."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String


AXES = ("left_roll", "left_pitch", "right_roll", "right_pitch")
BASE_FIELDS = (
    "sample_index",
    "received_wall_ns",
    "received_wall_utc",
    "received_monotonic_ns",
    "controller_steady_timestamp_ns",
    "feedback_sequence",
    "stream_sequence",
    "source_timestamp_ns",
    "source_age_ms",
    "action",
    "phase",
    "frame",
    "mode",
    "armed",
    "fault_latched",
    "auto_recovery_pending",
    "serial_recovery_hold",
    "startup_home_complete",
    "mailbox_applied",
    "mailbox_dropped",
    "status_snapshot_dropped",
    "controller_error",
)
AXIS_FIELDS = (
    "target_deg",
    "target_velocity_deg_s",
    "target_acceleration_deg_s2",
    "actual_deg",
    "tracking_error_deg",
    "abs_tracking_error_deg",
    "command_current_ma",
    "feedback_current_ma",
    "temperature_c",
    "current_limited",
    "protection",
    "faulted",
)
CSV_FIELDS = BASE_FIELDS + tuple(
    f"{axis}_{field}" for axis in AXES for field in AXIS_FIELDS
)


def utc_from_ns(value: int) -> str:
    return datetime.fromtimestamp(value / 1e9, timezone.utc).isoformat(
        timespec="microseconds"
    )


def parse_key_values(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for token in text.split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        if key:
            result[key] = value
    return result


def finite_float(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def integer(value: object) -> int | None:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def parse_status(
    payload: str,
    sample_index: int,
    received_wall_ns: int,
    received_monotonic_ns: int,
) -> dict[str, object]:
    values = parse_key_values(payload)
    steady_ns = integer(values.get("steady_timestamp_ns"))
    source_ns = integer(values.get("source_timestamp_ns"))
    source_age_ms = None
    if steady_ns is not None and source_ns is not None and source_ns > 0:
        source_age_ms = (steady_ns - source_ns) / 1e6
    row: dict[str, object] = {
        "sample_index": sample_index,
        "received_wall_ns": received_wall_ns,
        "received_wall_utc": utc_from_ns(received_wall_ns),
        "received_monotonic_ns": received_monotonic_ns,
        "controller_steady_timestamp_ns": steady_ns,
        "feedback_sequence": integer(values.get("feedback_sequence")),
        "stream_sequence": integer(values.get("stream_sequence")),
        "source_timestamp_ns": source_ns,
        "source_age_ms": source_age_ms,
        "action": values.get("action", ""),
        "phase": values.get("phase", ""),
        "frame": integer(values.get("frame")),
        "mode": values.get("mode", ""),
        "armed": values.get("armed", ""),
        "fault_latched": values.get("fault_latched", ""),
        "auto_recovery_pending": values.get("auto_recovery_pending", ""),
        "serial_recovery_hold": values.get("serial_recovery_hold", ""),
        "startup_home_complete": values.get("startup_home_complete", ""),
        "mailbox_applied": integer(values.get("mailbox_applied")),
        "mailbox_dropped": integer(values.get("mailbox_dropped")),
        "status_snapshot_dropped": integer(values.get("status_snapshot_dropped")),
        "controller_error": values.get("error", ""),
    }
    for axis in AXES:
        target = finite_float(values.get(f"{axis}_target"))
        actual = finite_float(values.get(f"{axis}_position"))
        error = target - actual if target is not None and actual is not None else None
        row.update(
            {
                f"{axis}_target_deg": target,
                f"{axis}_target_velocity_deg_s": finite_float(
                    values.get(f"{axis}_target_velocity")
                ),
                f"{axis}_target_acceleration_deg_s2": finite_float(
                    values.get(f"{axis}_target_acceleration")
                ),
                f"{axis}_actual_deg": actual,
                f"{axis}_tracking_error_deg": error,
                f"{axis}_abs_tracking_error_deg": abs(error) if error is not None else None,
                f"{axis}_command_current_ma": finite_float(
                    values.get(f"{axis}_command_current_ma")
                ),
                f"{axis}_feedback_current_ma": finite_float(
                    values.get(f"{axis}_feedback_current_ma")
                ),
                f"{axis}_temperature_c": finite_float(
                    values.get(f"{axis}_temperature_c")
                ),
                f"{axis}_current_limited": values.get(
                    f"{axis}_current_limited", ""
                ),
                f"{axis}_protection": values.get(f"{axis}_protection", ""),
                f"{axis}_faulted": values.get(f"{axis}_faulted", ""),
            }
        )
    return row


def is_ready(row: dict[str, object]) -> bool:
    return row.get("armed") == "true" and all(
        row.get(f"{axis}_target_deg") is not None
        and row.get(f"{axis}_actual_deg") is not None
        for axis in AXES
    )


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "rms": None,
            "min": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values),
        "rms": math.sqrt(statistics.fmean(value * value for value in values)),
        "min": min(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values),
    }


def numeric(rows: list[dict[str, object]], field: str) -> list[float]:
    return [
        float(row[field])
        for row in rows
        if row.get(field) is not None and math.isfinite(float(row[field]))
    ]


def movement_range(values: list[float]) -> float | None:
    return max(values) - min(values) if values else None


def build_summary(
    rows: list[dict[str, object]],
    requested_duration: float,
    notes: str,
    topic: str,
    interrupted: bool,
) -> dict[str, object]:
    steady = [
        int(row["controller_steady_timestamp_ns"])
        for row in rows
        if row.get("controller_steady_timestamp_ns") is not None
    ]
    intervals_ms = [
        (current - previous) / 1e6
        for previous, current in zip(steady, steady[1:])
        if current > previous
    ]
    elapsed = (
        (int(rows[-1]["received_monotonic_ns"]) - int(rows[0]["received_monotonic_ns"]))
        / 1e9
        if len(rows) > 1
        else 0.0
    )
    axes: dict[str, object] = {}
    movement_detected = False
    for axis in AXES:
        targets = numeric(rows, f"{axis}_target_deg")
        actual = numeric(rows, f"{axis}_actual_deg")
        errors = numeric(rows, f"{axis}_tracking_error_deg")
        absolute_errors = numeric(rows, f"{axis}_abs_tracking_error_deg")
        actual_range = movement_range(actual)
        movement_detected = movement_detected or (
            actual_range is not None and actual_range >= 1.0
        )
        worst = max(
            (
                row
                for row in rows
                if row.get(f"{axis}_abs_tracking_error_deg") is not None
            ),
            key=lambda row: float(row[f"{axis}_abs_tracking_error_deg"]),
            default=None,
        )
        axes[axis] = {
            "target_deg": {
                "min": min(targets) if targets else None,
                "max": max(targets) if targets else None,
                "range": movement_range(targets),
            },
            "actual_deg": {
                "min": min(actual) if actual else None,
                "max": max(actual) if actual else None,
                "range": actual_range,
            },
            "signed_tracking_error_deg": distribution(errors),
            "absolute_tracking_error_deg": distribution(absolute_errors),
            "target_velocity_deg_s": distribution(
                numeric(rows, f"{axis}_target_velocity_deg_s")
            ),
            "target_acceleration_deg_s2": distribution(
                numeric(rows, f"{axis}_target_acceleration_deg_s2")
            ),
            "command_current_ma": distribution(
                numeric(rows, f"{axis}_command_current_ma")
            ),
            "feedback_current_ma": distribution(
                numeric(rows, f"{axis}_feedback_current_ma")
            ),
            "temperature_c": distribution(numeric(rows, f"{axis}_temperature_c")),
            "worst_tracking_sample": (
                {
                    "sample_index": worst.get("sample_index"),
                    "received_wall_utc": worst.get("received_wall_utc"),
                    "action": worst.get("action"),
                    "phase": worst.get("phase"),
                    "frame": worst.get("frame"),
                    "target_deg": worst.get(f"{axis}_target_deg"),
                    "actual_deg": worst.get(f"{axis}_actual_deg"),
                    "tracking_error_deg": worst.get(f"{axis}_tracking_error_deg"),
                    "command_current_ma": worst.get(f"{axis}_command_current_ma"),
                }
                if worst is not None
                else None
            ),
        }
    actions = sorted(
        {str(row["action"]) for row in rows if str(row.get("action", ""))}
    )
    return {
        "schema_version": 1,
        "result": "partial" if interrupted else "complete",
        "topic": topic,
        "notes": notes,
        "requested_duration_seconds": requested_duration,
        "observed_duration_seconds": elapsed,
        "samples": len(rows),
        "movement_detected": movement_detected,
        "actions": actions,
        "status_period_ms": distribution(intervals_ms),
        "source_age_ms": distribution(numeric(rows, "source_age_ms")),
        "fault_latched_samples": sum(
            row.get("fault_latched") == "true" for row in rows
        ),
        "current_limited_samples": {
            axis: sum(row.get(f"{axis}_current_limited") == "true" for row in rows)
            for axis in AXES
        },
        "protection_states": {
            axis: sorted(
                {
                    str(row[f"{axis}_protection"])
                    for row in rows
                    if str(row.get(f"{axis}_protection", ""))
                }
            )
            for axis in AXES
        },
        "axes": axes,
    }


def fmt(value: object, digits: int = 3) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def report_markdown(summary: dict[str, object]) -> str:
    period = summary["status_period_ms"]
    lines = [
        "# 真机耳朵运动数据采集报告",
        "",
        f"- 结果：`{summary['result']}`",
        f"- 样本数：{summary['samples']}",
        f"- 实际窗口：{fmt(summary['observed_duration_seconds'])} s",
        f"- 检测到运动：{'是' if summary['movement_detected'] else '否'}",
        f"- 状态周期：平均 {fmt(period['mean'])} ms，p99 {fmt(period['p99'])} ms，最大 {fmt(period['max'])} ms",
        f"- 动作：{', '.join(summary['actions']) or '未标记'}",
        "",
        "|轴|目标范围°|实际范围°|平均绝对误差°|RMS误差°|p95°|p99°|最大误差°|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for axis in AXES:
        item = summary["axes"][axis]
        error = item["absolute_tracking_error_deg"]
        lines.append(
            f"|{axis}|{fmt(item['target_deg']['range'])}|"
            f"{fmt(item['actual_deg']['range'])}|{fmt(error['mean'])}|"
            f"{fmt(error['rms'])}|{fmt(error['p95'])}|{fmt(error['p99'])}|"
            f"{fmt(error['max'])}|"
        )
    lines.extend(
        [
            "",
            "跟踪误差定义为`控制器目标角 - 实际反馈角`。CSV中的目标与反馈来自同一控制器状态快照，适合直接对齐分析。采集期间样本只保存在内存，结束或按Ctrl+C后一次性落盘。",
            "",
        ]
    )
    return "\n".join(lines)


class EarMotionCollector(Node):
    def __init__(self, topic: str, duration: float, wait_timeout: float) -> None:
        super().__init__("ear_motion_data_collector")
        self.topic = topic
        self.duration = duration
        self.wait_timeout = wait_timeout
        self.created_at = time.monotonic()
        self.started_at: float | None = None
        self.rows: list[dict[str, object]] = []
        self.messages_seen = 0
        self.failure_reason = ""
        self.completed = False
        self.create_subscription(String, topic, self.on_status, 100)
        self.create_timer(0.05, self.check_state)
        self.get_logger().info(
            f"waiting for armed four-axis status on {topic}; duration={duration:.3f}s"
        )

    def on_status(self, message: String) -> None:
        self.messages_seen += 1
        wall_ns = time.time_ns()
        monotonic_ns = time.monotonic_ns()
        row = parse_status(message.data, len(self.rows), wall_ns, monotonic_ns)
        if self.started_at is None:
            if not is_ready(row):
                return
            self.started_at = time.monotonic()
            self.get_logger().info(
                "four axes armed; in-memory production ear motion capture started"
            )
        row["sample_index"] = len(self.rows)
        self.rows.append(row)

    def check_state(self) -> None:
        now = time.monotonic()
        if self.started_at is None:
            if now - self.created_at >= self.wait_timeout:
                self.failure_reason = (
                    f"{self.wait_timeout:.1f}秒内未收到四轴已使能的完整状态；"
                    f"messages_seen={self.messages_seen}"
                )
                self.get_logger().error(self.failure_reason)
                rclpy.shutdown()
            return
        if now - self.started_at >= self.duration:
            self.completed = True
            self.get_logger().info("requested motion capture duration reached")
            rclpy.shutdown()


def write_outputs(
    output_dir: Path,
    rows: list[dict[str, object]],
    summary: dict[str, object],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: "" if value is None else value for key, value in row.items()}
            )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "report.md").write_text(
        report_markdown(summary), encoding="utf-8"
    )


def self_test() -> int:
    axis_fields = " ".join(
        f"{axis}_target=10 {axis}_target_velocity=20 "
        f"{axis}_target_acceleration=-30 {axis}_position=8 "
        f"{axis}_command_current_ma=40 {axis}_feedback_current_ma=30 "
        f"{axis}_temperature_c=35 {axis}_current_limited=false "
        f"{axis}_protection=NORMAL {axis}_faulted=false"
        for axis in AXES
    )
    payload = (
        "mode=TRACKING armed=true fault_latched=false steady_timestamp_ns=2000000000 "
        "feedback_sequence=1 stream_sequence=2 source_timestamp_ns=1990000000 "
        "action=M2U0I1E1 phase=loop frame=3 " + axis_fields
    )
    row = parse_status(payload, 0, 1_800_000_000_000_000_000, 2_000_000_000)
    assert is_ready(row)
    assert row["right_pitch_tracking_error_deg"] == 2.0
    assert row["source_age_ms"] == 10.0
    summary = build_summary([row, dict(row, received_monotonic_ns=2_020_000_000)], 0.02, "", "/test", False)
    assert summary["axes"]["left_roll"]["absolute_tracking_error_deg"]["max"] == 2.0
    print("self-test passed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="内存缓冲采集真机耳朵目标、实际角度、误差、电流和动作上下文"
    )
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--wait-timeout", type=float, default=15.0)
    parser.add_argument("--topic", default="/ear_servo/status")
    parser.add_argument("--output-dir", type=Path, required=False)
    parser.add_argument("--notes", default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.output_dir is None:
        parser.error("--output-dir is required")
    if not 1.0 <= args.duration <= 3600.0:
        parser.error("--duration必须在1..3600秒之间")
    if not 1.0 <= args.wait_timeout <= 120.0:
        parser.error("--wait-timeout必须在1..120秒之间")

    rclpy.init()
    node = EarMotionCollector(args.topic, args.duration, args.wait_timeout)
    interrupted = False
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        interrupted = True
    except ExternalShutdownException:
        interrupted = not node.completed
    finally:
        rows = list(node.rows)
        failure_reason = node.failure_reason
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if not rows:
        print(f"采集失败：{failure_reason or '没有有效样本'}", flush=True)
        return 1
    summary = build_summary(
        rows, args.duration, args.notes, args.topic, interrupted
    )
    write_outputs(args.output_dir.expanduser().resolve(), rows, summary)
    print(f"CSV: {args.output_dir / 'samples.csv'}")
    print(f"摘要: {args.output_dir / 'summary.json'}")
    print(f"报告: {args.output_dir / 'report.md'}")
    if not summary["movement_detected"]:
        print("[WARN] 四轴实际角度变化均小于1°；本轮可能没有发生有效运动。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
