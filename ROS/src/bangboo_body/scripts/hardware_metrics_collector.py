#!/usr/bin/env python3
# Copyright 2026 zero
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Collect DM motor and ear-servo telemetry from a running Bangboo robot."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

from bangboo_body.msg import BodyMotorState
from hardware_metrics_core import (
    add_metrics,
    DM_AXES,
    EAR_AXES,
    finite_float,
    parse_key_value_status,
    RunningStats,
)
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from std_msgs.msg import String


SAMPLE_FIELDS = (
    "wall_time_utc",
    "elapsed_s",
    "source",
    "axis",
    "source_sequence",
    "source_timestamp_ns",
    "online",
    "torque_nm",
    "estimated_phase_current_a",
    "feedback_current_ma",
    "command_current_ma",
    "position",
    "velocity",
    "mos_temperature_c",
    "coil_temperature_c",
    "temperature_c",
)


def default_output_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path.cwd() / "runtime" / "logs" / f"hardware-metrics-{stamp}"


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="采集 DM 扭矩/估算相电流和耳朵舵机实测电流，生成原始 CSV 与统计汇总"
    )
    parser.add_argument("--output-dir", type=Path, default=default_output_dir())
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="采集秒数；0 表示运行到 Ctrl+C/项目停止",
    )
    parser.add_argument(
        "--report-period",
        type=float,
        default=10.0,
        help="终端滚动统计周期（秒）；0 表示关闭",
    )
    parser.add_argument(
        "--dm-current-a-per-nm",
        type=float,
        default=3.75,
        help=(
            "DM 输出扭矩到相电流的估算系数，默认 3.75 A/Nm（DM-J3507 "
            "额定 3 A / 0.8 Nm）；设为 0 可禁用估算"
        ),
    )
    args = parser.parse_args(argv)
    if args.duration < 0 or args.report_period < 0 or args.dm_current_a_per_nm < 0:
        parser.error("duration、report-period 和 dm-current-a-per-nm 不能为负数")
    return args


class HardwareMetricsCollector(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("hardware_metrics_collector")
        self.args = args
        self.output_dir = args.output_dir.expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.started_wall = datetime.now(timezone.utc)
        self.started_monotonic = time.monotonic()
        self.stats: dict[str, RunningStats] = {}
        self.last_dm_feedback_ns: list[int | None] = [None] * len(DM_AXES)
        self.last_ear_feedback_sequence: int | None = None
        self.dm_messages = 0
        self.ear_messages = 0
        self.dm_samples = 0
        self.ear_samples = 0
        self.ear_schema_warning_emitted = False
        self.closed = False

        self.samples_file = (self.output_dir / "samples.csv").open(
            "x", encoding="utf-8", newline="", buffering=1
        )
        self.samples_writer = csv.DictWriter(self.samples_file, fieldnames=SAMPLE_FIELDS)
        self.samples_writer.writeheader()

        self.create_subscription(
            BodyMotorState,
            "/body_motors/state",
            self.on_dm_state,
            qos_profile_sensor_data,
        )
        self.create_subscription(String, "/ear_servo/status", self.on_ear_status, 20)
        if args.report_period > 0:
            self.create_timer(args.report_period, self.report_progress)
        if args.duration > 0:
            self.create_timer(0.1, self.check_duration)
        self.get_logger().info(
            f"hardware metrics recording started: {self.output_dir}"
        )

    def elapsed(self) -> float:
        return time.monotonic() - self.started_monotonic

    @staticmethod
    def wall_time() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

    def write_sample(self, values: dict[str, object]) -> None:
        row = {field: "" for field in SAMPLE_FIELDS}
        row.update(values)
        self.samples_writer.writerow(row)

    def on_dm_state(self, message: BodyMotorState) -> None:
        self.dm_messages += 1
        wall_time = self.wall_time()
        elapsed = self.elapsed()
        for index, axis in enumerate(DM_AXES):
            stamp = message.feedback_stamp[index]
            stamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
            if stamp_ns == self.last_dm_feedback_ns[index]:
                continue
            self.last_dm_feedback_ns[index] = stamp_ns
            online = bool(message.online[index]) and stamp_ns > 0
            torque = finite_float(message.torque[index]) if online else None
            current = None
            if torque is not None and self.args.dm_current_a_per_nm > 0:
                current = torque * self.args.dm_current_a_per_nm
            position = finite_float(message.position[index]) if online else None
            velocity = finite_float(message.velocity[index]) if online else None
            mos_temp = finite_float(message.mos_temperature[index]) if online else None
            coil_temp = finite_float(message.coil_temperature[index]) if online else None
            prefix = f"dm.{axis}"
            add_metrics(
                self.stats,
                (
                    (f"{prefix}.torque_nm", torque),
                    (f"{prefix}.estimated_phase_current_a", current),
                    (f"{prefix}.position_rad", position),
                    (f"{prefix}.velocity_rad_s", velocity),
                    (f"{prefix}.mos_temperature_c", mos_temp),
                    (f"{prefix}.coil_temperature_c", coil_temp),
                ),
            )
            self.write_sample(
                {
                    "wall_time_utc": wall_time,
                    "elapsed_s": f"{elapsed:.9f}",
                    "source": "dm",
                    "axis": axis,
                    "source_sequence": int(message.sequence),
                    "source_timestamp_ns": stamp_ns,
                    "online": str(online).lower(),
                    "torque_nm": torque,
                    "estimated_phase_current_a": current,
                    "position": position,
                    "velocity": velocity,
                    "mos_temperature_c": mos_temp,
                    "coil_temperature_c": coil_temp,
                }
            )
            self.dm_samples += 1

    def on_ear_status(self, message: String) -> None:
        self.ear_messages += 1
        status = parse_key_value_status(message.data)
        try:
            feedback_sequence = int(status["feedback_sequence"])
        except (KeyError, ValueError):
            if not self.ear_schema_warning_emitted:
                self.get_logger().error(
                    "ear status has no feedback_sequence; rebuild bangboo_body before collecting"
                )
                self.ear_schema_warning_emitted = True
            return
        if feedback_sequence == self.last_ear_feedback_sequence:
            return
        self.last_ear_feedback_sequence = feedback_sequence
        source_timestamp_ns = status.get("steady_timestamp_ns", "")
        wall_time = self.wall_time()
        elapsed = self.elapsed()
        armed = status.get("armed", "false") == "true"
        for axis in EAR_AXES:
            feedback_ma = finite_float(status.get(f"{axis}_feedback_current_ma"))
            command_ma = finite_float(status.get(f"{axis}_command_current_ma"))
            position_deg = finite_float(status.get(f"{axis}_position"))
            temperature = finite_float(status.get(f"{axis}_temperature_c"))
            if feedback_ma is None:
                continue
            prefix = f"ear.{axis}"
            add_metrics(
                self.stats,
                (
                    (f"{prefix}.feedback_current_ma", feedback_ma),
                    (f"{prefix}.feedback_current_a", feedback_ma / 1000.0),
                    (f"{prefix}.command_current_ma", command_ma),
                    (f"{prefix}.position_deg", position_deg),
                    (f"{prefix}.temperature_c", temperature),
                ),
            )
            self.write_sample(
                {
                    "wall_time_utc": wall_time,
                    "elapsed_s": f"{elapsed:.9f}",
                    "source": "ear",
                    "axis": axis,
                    "source_sequence": feedback_sequence,
                    "source_timestamp_ns": source_timestamp_ns,
                    "online": str(armed).lower(),
                    "feedback_current_ma": feedback_ma,
                    "command_current_ma": command_ma,
                    "position": position_deg,
                    "temperature_c": temperature,
                }
            )
            self.ear_samples += 1

    def check_duration(self) -> None:
        if self.elapsed() >= self.args.duration:
            self.get_logger().info("requested collection duration reached")
            rclpy.shutdown()

    def report_progress(self) -> None:
        parts = [
            f"elapsed={self.elapsed():.1f}s",
            f"dm_samples={self.dm_samples}",
            f"ear_samples={self.ear_samples}",
        ]
        for metric in (
            "dm.yaw.torque_nm",
            "dm.roll.torque_nm",
            "dm.pitch.torque_nm",
            "ear.left_roll.feedback_current_ma",
            "ear.left_pitch.feedback_current_ma",
            "ear.right_roll.feedback_current_ma",
            "ear.right_pitch.feedback_current_ma",
        ):
            value = self.stats.get(metric)
            if value and value.count:
                summary = value.summary()
                parts.append(
                    f"{metric}:mean_abs={summary['mean_abs']:.3f},"
                    f"peak_abs={summary['peak_abs']:.3f}"
                )
        self.get_logger().info(" | ".join(parts))

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        ended_wall = datetime.now(timezone.utc)
        summaries = {
            name: stat.summary() for name, stat in sorted(self.stats.items())
        }
        metadata = {
            "schema_version": 1,
            "started_at_utc": self.started_wall.isoformat(),
            "ended_at_utc": ended_wall.isoformat(),
            "elapsed_s": self.elapsed(),
            "topics": {
                "dm": "/body_motors/state",
                "ear": "/ear_servo/status",
            },
            "sample_counts": {
                "dm_messages": self.dm_messages,
                "ear_messages": self.ear_messages,
                "dm_axis_samples": self.dm_samples,
                "ear_axis_samples": self.ear_samples,
            },
            "dm_current_estimation": {
                "enabled": self.args.dm_current_a_per_nm > 0,
                "a_per_nm": self.args.dm_current_a_per_nm,
                "method": "estimated_phase_current_a = feedback_torque_nm * a_per_nm",
                "basis": "DM-J3507 rated phase current 3 A / rated output torque 0.8 Nm",
                "warning": (
                    "DM MIT feedback contains torque but no directly measured current; "
                    "this is an engineering estimate, not driver current telemetry"
                ),
            },
        }
        self.samples_file.flush()
        self.samples_file.close()
        with (self.output_dir / "summary.json").open("x", encoding="utf-8") as stream:
            json.dump(
                {"metadata": metadata, "metrics": summaries},
                stream,
                ensure_ascii=False,
                indent=2,
            )
            stream.write("\n")
        with (self.output_dir / "summary.csv").open(
            "x", encoding="utf-8", newline=""
        ) as stream:
            fields = ("metric", "count", "mean", "mean_abs", "rms", "min", "max", "peak_abs")
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for metric, summary in summaries.items():
                writer.writerow({"metric": metric, **summary})
        if rclpy.ok():
            self.get_logger().info(
                f"hardware metrics summary written: {self.output_dir / 'summary.csv'}"
            )


def main() -> int:
    full_argv = sys.argv
    args = parse_args(remove_ros_args(args=full_argv)[1:])
    rclpy.init(args=full_argv)
    node: HardwareMetricsCollector | None = None
    try:
        node = HardwareMetricsCollector(args)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
