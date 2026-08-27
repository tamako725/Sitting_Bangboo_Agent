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
"""Record analysis-ready three-axis DM state and command telemetry to CSV."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any

from bangboo_body.msg import BodyMotorCommand, BodyMotorState
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.utilities import remove_ros_args


AXES = ("yaw", "roll", "pitch")
CONDITIONS = ("static", "sine", "agent-full-load")
SCHEMA_VERSION = 1


def axis_fields(axis: str) -> tuple[str, ...]:
    return (
        f"{axis}_feedback_stamp_sec",
        f"{axis}_feedback_stamp_nanosec",
        f"{axis}_feedback_stamp_ns",
        f"{axis}_position_rad",
        f"{axis}_velocity_rad_s",
        f"{axis}_torque_nm",
        f"{axis}_online",
        f"{axis}_motor_state",
        f"{axis}_mos_temperature_c",
        f"{axis}_coil_temperature_c",
        f"{axis}_feedback_max_gap_ns",
        f"{axis}_feedback_gap_over_50ms_count",
        f"{axis}_feedback_gap_over_100ms_count",
        f"{axis}_feedback_processing_max_delay_ns",
        f"{axis}_command_position_rad",
        f"{axis}_command_velocity_rad_s",
        f"{axis}_command_kp",
        f"{axis}_command_kd",
        f"{axis}_command_torque_nm",
    )


CSV_FIELDS = (
    "schema_version",
    "condition",
    "sample_index",
    "receive_wall_time_utc",
    "receive_monotonic_ns",
    "elapsed_s",
    "state_header_stamp_sec",
    "state_header_stamp_nanosec",
    "state_header_stamp_ns",
    "state_sequence",
    "feedback_sync_span_ns",
    "can_tx_count",
    "can_rx_count",
    "can_tx_drop_count",
    "can_error_count",
    "can_rx_overflow_count",
    "state_snapshot_drop_count",
    "command_snapshot_drop_count",
    "control_cycle_overrun_count",
    "control_max_lateness_ns",
    "control_max_execution_ns",
    "command_seen",
    "command_receive_monotonic_ns",
    "command_header_stamp_ns",
    "command_sequence",
    "command_axis_mask",
    "command_age_ms",
    *(field for axis in AXES for field in axis_fields(axis)),
)

COMMAND_CSV_FIELDS = (
    "schema_version",
    "condition",
    "command_sample_index",
    "receive_wall_time_utc",
    "receive_monotonic_ns",
    "elapsed_s",
    "header_stamp_sec",
    "header_stamp_nanosec",
    "header_stamp_ns",
    "sequence",
    "axis_mask",
    *(
        field
        for axis in AXES
        for field in (
            f"{axis}_position_rad",
            f"{axis}_velocity_rad_s",
            f"{axis}_kp",
            f"{axis}_kd",
            f"{axis}_torque_nm",
        )
    ),
)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "订阅/body_motors/state并按三轴同帧格式保存CSV；采集器只读，不会向电机发命令"
        )
    )
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--duration", type=float, default=60.0, help="正式采集秒数")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--state-topic", default="/body_motors/state")
    parser.add_argument("--command-topic", default="/body_motors/command")
    parser.add_argument("--can-interface", default="can0")
    parser.add_argument("--can-service", default="bangboo-can0.service")
    parser.add_argument(
        "--can-bitrate-bps",
        type=int,
        default=1_000_000,
        help="本次测试操作员确认的CAN总线波特率",
    )
    parser.add_argument(
        "--expected-state-rate-hz",
        type=float,
        default=150.0,
        help="用于元数据解释，不用于重采样",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=15.0,
        help="等待三轴在线且时间戳有效的最长秒数",
    )
    parser.add_argument("--notes", default="")
    args = parser.parse_args(argv)
    if not math.isfinite(args.duration) or args.duration <= 0 or args.duration > 3600:
        parser.error("duration必须在(0, 3600]秒内")
    if (
        not math.isfinite(args.expected_state_rate_hz)
        or args.expected_state_rate_hz <= 0
    ):
        parser.error("expected-state-rate-hz必须大于0")
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
        parser.error("startup-timeout必须大于0")
    if args.can_bitrate_bps <= 0:
        parser.error("can-bitrate-bps必须大于0")
    return args


def project_root() -> Path:
    configured = os.environ.get("BANGBOO_PROJECT_ROOT")
    return Path(configured).expanduser().resolve() if configured else Path.cwd().resolve()


def default_output_dir(condition: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return project_root() / "runtime" / "logs" / f"body-motor-{condition}-{stamp}"


def stamp_parts(stamp: Any) -> tuple[int, int, int]:
    sec = int(stamp.sec)
    nanosec = int(stamp.nanosec)
    return sec, nanosec, sec * 1_000_000_000 + nanosec


def run_command(argv: list[str], timeout: float = 5.0) -> dict[str, Any]:
    try:
        result = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "command": shlex.join(argv),
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    except (OSError, subprocess.TimeoutExpired) as error:
        return {
            "command": shlex.join(argv),
            "returncode": None,
            "stdout": "",
            "stderr": str(error),
        }


def dm_thread_snapshot() -> dict[str, Any]:
    result = run_command(["ps", "-eLo", "pid,tid,comm,cls,rtprio"])
    lines = result["stdout"].splitlines()
    header = lines[:1]
    matches = [line for line in lines[1:] if "dm_" in line]
    result["stdout"] = "\n".join([*header, *matches]) + ("\n" if header else "")
    result["parsed_threads"] = []
    for line in matches:
        columns = line.split()
        if len(columns) < 5:
            continue
        result["parsed_threads"].append(
            {
                "pid": int(columns[0]),
                "tid": int(columns[1]),
                "comm": columns[2],
                "class": columns[3],
                "rtprio": columns[4],
            }
        )
    return result


def environment_snapshot(can_interface: str, can_service: str) -> dict[str, Any]:
    top_processes = run_command(
        ["ps", "-eo", "pid,comm,%cpu,%mem,cls,rtprio,args", "--sort=-%cpu"]
    )
    top_process_lines = top_processes["stdout"].splitlines()
    top_processes["stdout"] = "\n".join(top_process_lines[:51]) + (
        "\n" if top_process_lines else ""
    )
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "can_interface": run_command(
            ["ip", "-details", "-statistics", "link", "show", can_interface]
        ),
        "can_service": run_command(
            [
                "systemctl",
                "show",
                can_service,
                "--property=ActiveState,SubState,FragmentPath,ExecStart",
            ]
        ),
        "realtime_threads": dm_thread_snapshot(),
        "load_average": run_command(["cat", "/proc/loadavg"]),
        "memory": run_command(["cat", "/proc/meminfo"]),
        "top_processes": top_processes,
    }


def write_environment_files(output_dir: Path, label: str, snapshot: dict[str, Any]) -> None:
    (output_dir / f"can-interface-{label}.txt").write_text(
        snapshot["can_interface"]["stdout"] + snapshot["can_interface"]["stderr"],
        encoding="utf-8",
    )
    (output_dir / f"can-service-{label}.txt").write_text(
        snapshot["can_service"]["stdout"] + snapshot["can_service"]["stderr"],
        encoding="utf-8",
    )
    (output_dir / f"realtime-threads-{label}.txt").write_text(
        snapshot["realtime_threads"]["stdout"]
        + snapshot["realtime_threads"]["stderr"],
        encoding="utf-8",
    )
    (output_dir / f"top-processes-{label}.txt").write_text(
        snapshot["top_processes"]["stdout"] + snapshot["top_processes"]["stderr"],
        encoding="utf-8",
    )


class BodyMotorDataCollector(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("body_motor_data_collector")
        self.args = args
        self.output_dir = (
            args.output_dir.expanduser().resolve()
            if args.output_dir
            else default_output_dir(args.condition)
        )
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.samples_path = self.output_dir / "samples.csv"
        self.samples_file = self.samples_path.open(
            "x", encoding="utf-8", newline="", buffering=1
        )
        self.writer = csv.DictWriter(self.samples_file, fieldnames=CSV_FIELDS)
        self.writer.writeheader()
        self.commands_path = self.output_dir / "commands.csv"
        self.commands_file = self.commands_path.open(
            "x", encoding="utf-8", newline="", buffering=1
        )
        self.commands_writer = csv.DictWriter(
            self.commands_file, fieldnames=COMMAND_CSV_FIELDS
        )
        self.commands_writer.writeheader()

        self.created_wall = datetime.now(timezone.utc)
        self.capture_start_wall: datetime | None = None
        self.capture_start_monotonic_ns: int | None = None
        self.capture_end_wall: datetime | None = None
        self.last_elapsed_s = 0.0
        self.last_state_receive_monotonic_ns: int | None = None
        self.sample_count = 0
        self.state_message_count = 0
        self.prestart_state_message_count = 0
        self.command_message_count = 0
        self.command_message_count_during_capture = 0
        self.all_online_sample_count = 0
        self.invalid_feedback_stamp_sample_count = 0
        self.online_false_counts = {axis: 0 for axis in AXES}
        self.duplicate_feedback_counts = {axis: 0 for axis in AXES}
        self.last_feedback_stamp_ns: list[int | None] = [None] * len(AXES)
        self.counter_first: dict[str, int] | None = None
        self.counter_last: dict[str, int] | None = None
        self.latest_command: dict[str, Any] | None = None
        self.command_position_min = [math.inf] * len(AXES)
        self.command_position_max = [-math.inf] * len(AXES)
        self.result = "waiting-for-online-feedback"
        self.failure_reason = ""
        self.result_code = 0
        self.closed = False
        self.start_environment = environment_snapshot(
            args.can_interface, args.can_service
        )
        write_environment_files(self.output_dir, "start", self.start_environment)
        self.created_monotonic_ns = time.monotonic_ns()

        self.create_subscription(
            BodyMotorState,
            args.state_topic,
            self.on_state,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            BodyMotorCommand,
            args.command_topic,
            self.on_command,
            QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE),
        )
        self.create_timer(0.05, self.check_deadlines)
        self.get_logger().info(
            f"waiting for three online axes on {args.state_topic}; output={self.output_dir}"
        )

    def on_command(self, message: BodyMotorCommand) -> None:
        received_ns = time.monotonic_ns()
        self.command_message_count += 1
        if self.capture_start_monotonic_ns is not None:
            self.command_message_count_during_capture += 1
        header_sec, header_nanosec, header_ns = stamp_parts(message.header.stamp)
        self.latest_command = {
            "received_monotonic_ns": received_ns,
            "header_stamp_ns": header_ns,
            "sequence": int(message.sequence),
            "axis_mask": int(message.axis_mask),
            "position": [float(value) for value in message.position],
            "velocity": [float(value) for value in message.velocity],
            "kp": [float(value) for value in message.kp],
            "kd": [float(value) for value in message.kd],
            "torque": [float(value) for value in message.torque],
        }
        if self.capture_start_monotonic_ns is not None:
            command_row: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "condition": self.args.condition,
                "command_sample_index": self.command_message_count_during_capture - 1,
                "receive_wall_time_utc": datetime.now(timezone.utc).isoformat(
                    timespec="microseconds"
                ),
                "receive_monotonic_ns": received_ns,
                "elapsed_s": (
                    f"{(received_ns - self.capture_start_monotonic_ns) / 1_000_000_000.0:.9f}"
                ),
                "header_stamp_sec": header_sec,
                "header_stamp_nanosec": header_nanosec,
                "header_stamp_ns": header_ns,
                "sequence": int(message.sequence),
                "axis_mask": int(message.axis_mask),
            }
            for index, axis in enumerate(AXES):
                command_row.update(
                    {
                        f"{axis}_position_rad": float(message.position[index]),
                        f"{axis}_velocity_rad_s": float(message.velocity[index]),
                        f"{axis}_kp": float(message.kp[index]),
                        f"{axis}_kd": float(message.kd[index]),
                        f"{axis}_torque_nm": float(message.torque[index]),
                    }
                )
            self.commands_writer.writerow(command_row)
        for index in range(len(AXES)):
            if not (int(message.axis_mask) & (1 << index)):
                continue
            position = float(message.position[index])
            if self.capture_start_monotonic_ns is not None and math.isfinite(position):
                self.command_position_min[index] = min(
                    self.command_position_min[index], position
                )
                self.command_position_max[index] = max(
                    self.command_position_max[index], position
                )

    @staticmethod
    def feedback_ready(message: BodyMotorState) -> bool:
        return all(bool(value) for value in message.online) and all(
            stamp_parts(stamp)[2] > 0 for stamp in message.feedback_stamp
        )

    def begin_capture(self, received_ns: int) -> None:
        self.capture_start_monotonic_ns = received_ns
        self.capture_start_wall = datetime.now(timezone.utc)
        self.result = "recording"
        self.get_logger().info(
            f"all axes online; recording {self.args.condition} for {self.args.duration:.3f}s"
        )

    def on_state(self, message: BodyMotorState) -> None:
        received_ns = time.monotonic_ns()
        self.state_message_count += 1
        if self.capture_start_monotonic_ns is None:
            self.prestart_state_message_count += 1
            if not self.feedback_ready(message):
                return
            self.begin_capture(received_ns)

        elapsed_s = (received_ns - self.capture_start_monotonic_ns) / 1_000_000_000.0
        if elapsed_s > self.args.duration:
            self.finish_successfully()
            return

        wall_time = datetime.now(timezone.utc)
        header_sec, header_nanosec, header_ns = stamp_parts(message.header.stamp)
        feedback_parts = [stamp_parts(stamp) for stamp in message.feedback_stamp]
        feedback_ns = [parts[2] for parts in feedback_parts]
        positive_stamps = [value for value in feedback_ns if value > 0]
        sync_span_ns: int | str = ""
        if len(positive_stamps) == len(AXES):
            sync_span_ns = max(positive_stamps) - min(positive_stamps)
        else:
            self.invalid_feedback_stamp_sample_count += 1

        counters = {
            "can_tx_count": int(message.can_tx_count),
            "can_rx_count": int(message.can_rx_count),
            "can_tx_drop_count": int(message.can_tx_drop_count),
            "can_error_count": int(message.can_error_count),
            "can_rx_overflow_count": int(message.can_rx_overflow_count),
            "state_snapshot_drop_count": int(message.state_snapshot_drop_count),
            "command_snapshot_drop_count": int(message.command_snapshot_drop_count),
            "control_cycle_overrun_count": int(message.control_cycle_overrun_count),
            "control_max_lateness_ns": int(message.control_max_lateness_ns),
            "control_max_execution_ns": int(message.control_max_execution_ns),
        }
        if self.counter_first is None:
            self.counter_first = dict(counters)
        self.counter_last = dict(counters)

        command = self.latest_command
        row: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "condition": self.args.condition,
            "sample_index": self.sample_count,
            "receive_wall_time_utc": wall_time.isoformat(timespec="microseconds"),
            "receive_monotonic_ns": received_ns,
            "elapsed_s": f"{elapsed_s:.9f}",
            "state_header_stamp_sec": header_sec,
            "state_header_stamp_nanosec": header_nanosec,
            "state_header_stamp_ns": header_ns,
            "state_sequence": int(message.sequence),
            "feedback_sync_span_ns": sync_span_ns,
            **counters,
            "command_seen": str(command is not None).lower(),
            "command_receive_monotonic_ns": (
                command["received_monotonic_ns"] if command else ""
            ),
            "command_header_stamp_ns": command["header_stamp_ns"] if command else "",
            "command_sequence": command["sequence"] if command else "",
            "command_axis_mask": command["axis_mask"] if command else "",
            "command_age_ms": (
                f"{(received_ns - command['received_monotonic_ns']) / 1_000_000.0:.6f}"
                if command
                else ""
            ),
        }
        for index, axis in enumerate(AXES):
            stamp_sec, stamp_nanosec, stamp_ns = feedback_parts[index]
            online = bool(message.online[index])
            if not online:
                self.online_false_counts[axis] += 1
            if self.last_feedback_stamp_ns[index] == stamp_ns:
                self.duplicate_feedback_counts[axis] += 1
            self.last_feedback_stamp_ns[index] = stamp_ns
            row.update(
                {
                    f"{axis}_feedback_stamp_sec": stamp_sec,
                    f"{axis}_feedback_stamp_nanosec": stamp_nanosec,
                    f"{axis}_feedback_stamp_ns": stamp_ns,
                    f"{axis}_position_rad": float(message.position[index]),
                    f"{axis}_velocity_rad_s": float(message.velocity[index]),
                    f"{axis}_torque_nm": float(message.torque[index]),
                    f"{axis}_online": str(online).lower(),
                    f"{axis}_motor_state": int(message.state[index]),
                    f"{axis}_mos_temperature_c": float(message.mos_temperature[index]),
                    f"{axis}_coil_temperature_c": float(message.coil_temperature[index]),
                    f"{axis}_feedback_max_gap_ns": int(
                        message.feedback_max_gap_ns[index]
                    ),
                    f"{axis}_feedback_gap_over_50ms_count": int(
                        message.feedback_gap_over_50ms_count[index]
                    ),
                    f"{axis}_feedback_gap_over_100ms_count": int(
                        message.feedback_gap_over_100ms_count[index]
                    ),
                    f"{axis}_feedback_processing_max_delay_ns": int(
                        message.feedback_processing_max_delay_ns[index]
                    ),
                    f"{axis}_command_position_rad": (
                        command["position"][index] if command else ""
                    ),
                    f"{axis}_command_velocity_rad_s": (
                        command["velocity"][index] if command else ""
                    ),
                    f"{axis}_command_kp": command["kp"][index] if command else "",
                    f"{axis}_command_kd": command["kd"][index] if command else "",
                    f"{axis}_command_torque_nm": (
                        command["torque"][index] if command else ""
                    ),
                }
            )
        if all(bool(value) for value in message.online):
            self.all_online_sample_count += 1
        self.writer.writerow(row)
        self.sample_count += 1
        self.last_elapsed_s = elapsed_s
        self.last_state_receive_monotonic_ns = received_ns

    def check_deadlines(self) -> None:
        now_ns = time.monotonic_ns()
        if self.capture_start_monotonic_ns is None:
            waited_s = (now_ns - self.created_monotonic_ns) / 1_000_000_000.0
            if waited_s >= self.args.startup_timeout:
                self.fail(
                    f"等待三轴在线反馈超过{self.args.startup_timeout:.3f}秒",
                    result_code=2,
                )
            return
        elapsed_s = (now_ns - self.capture_start_monotonic_ns) / 1_000_000_000.0
        if elapsed_s >= self.args.duration:
            self.finish_successfully()

    def finish_successfully(self) -> None:
        if self.result != "recording":
            return
        self.result = "complete"
        self.capture_end_wall = datetime.now(timezone.utc)
        self.get_logger().info(
            f"recording complete: samples={self.sample_count} output={self.output_dir}"
        )
        if rclpy.ok():
            rclpy.shutdown()

    def fail(self, reason: str, result_code: int) -> None:
        if self.result in ("complete", "failed"):
            return
        self.result = "failed"
        self.failure_reason = reason
        self.result_code = result_code
        self.capture_end_wall = datetime.now(timezone.utc)
        self.get_logger().error(reason)
        if rclpy.ok():
            rclpy.shutdown()

    def command_position_spans(self) -> dict[str, float | None]:
        result: dict[str, float | None] = {}
        for index, axis in enumerate(AXES):
            minimum = self.command_position_min[index]
            maximum = self.command_position_max[index]
            result[axis] = (
                maximum - minimum
                if math.isfinite(minimum) and math.isfinite(maximum)
                else None
            )
        return result

    def counter_summary(self) -> dict[str, Any]:
        if self.counter_first is None or self.counter_last is None:
            return {"first": None, "last": None, "delta": None}
        return {
            "first": self.counter_first,
            "last": self.counter_last,
            "delta": {
                key: self.counter_last[key] - self.counter_first[key]
                for key in self.counter_first
            },
        }

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.result == "recording":
            self.result = "interrupted"
            self.result_code = 130
        self.capture_end_wall = self.capture_end_wall or datetime.now(timezone.utc)
        self.samples_file.flush()
        self.samples_file.close()
        self.commands_file.flush()
        self.commands_file.close()
        end_environment = environment_snapshot(
            self.args.can_interface, self.args.can_service
        )
        write_environment_files(self.output_dir, "end", end_environment)
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "result": self.result,
            "failure_reason": self.failure_reason,
            "condition": self.args.condition,
            "notes": self.args.notes,
            "topics": {
                "state": self.args.state_topic,
                "command": self.args.command_topic,
            },
            "axis_order": list(AXES),
            "requested_duration_s": self.args.duration,
            "recorded_elapsed_s": self.last_elapsed_s,
            "expected_state_rate_hz": self.args.expected_state_rate_hz,
            "created_at_utc": self.created_wall.isoformat(),
            "capture_started_at_utc": (
                self.capture_start_wall.isoformat() if self.capture_start_wall else None
            ),
            "capture_ended_at_utc": self.capture_end_wall.isoformat(),
            "sample_counts": {
                "state_messages_total": self.state_message_count,
                "state_messages_before_capture": self.prestart_state_message_count,
                "recorded_state_messages": self.sample_count,
                "all_online_samples": self.all_online_sample_count,
                "invalid_feedback_stamp_samples": self.invalid_feedback_stamp_sample_count,
                "online_false_by_axis": self.online_false_counts,
                "duplicate_feedback_stamp_by_axis": self.duplicate_feedback_counts,
                "command_messages_total": self.command_message_count,
                "command_messages_during_capture": self.command_message_count_during_capture,
            },
            "can": {
                "interface": self.args.can_interface,
                "service": self.args.can_service,
                "bitrate_bps_operator_confirmed": self.args.can_bitrate_bps,
                "counters": self.counter_summary(),
            },
            "command_position_span_rad": self.command_position_spans(),
            "files": {
                "samples": self.samples_path.name,
                "commands": self.commands_path.name,
                "can_interface_start": "can-interface-start.txt",
                "can_interface_end": "can-interface-end.txt",
                "can_service_start": "can-service-start.txt",
                "can_service_end": "can-service-end.txt",
                "realtime_threads_start": "realtime-threads-start.txt",
                "realtime_threads_end": "realtime-threads-end.txt",
                "top_processes_start": "top-processes-start.txt",
                "top_processes_end": "top-processes-end.txt",
            },
            "environment": {"start": self.start_environment, "end": end_environment},
            "field_mapping": {
                "feedback_stamp[3]": [
                    f"{axis}_feedback_stamp_ns" for axis in AXES
                ],
                "position[3]": [f"{axis}_position_rad" for axis in AXES],
                "velocity[3]": [f"{axis}_velocity_rad_s" for axis in AXES],
                "torque[3]": [f"{axis}_torque_nm" for axis in AXES],
                "online[3]": [f"{axis}_online" for axis in AXES],
                "mos_temperature[3]": [
                    f"{axis}_mos_temperature_c" for axis in AXES
                ],
            },
        }
        (self.output_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def main() -> int:
    full_argv = sys.argv
    args = parse_args(remove_ros_args(args=full_argv)[1:])
    rclpy.init(args=full_argv)
    node: BodyMotorDataCollector | None = None
    exit_code = 1
    try:
        node = BodyMotorDataCollector(args)
        rclpy.spin(node)
        exit_code = node.result_code
    except KeyboardInterrupt:
        if node is not None and node.result not in ("complete", "failed"):
            node.result = "interrupted"
            node.result_code = 130
            exit_code = node.result_code
    except ExternalShutdownException:
        if node is not None:
            if node.result == "recording":
                node.result = "interrupted"
                node.result_code = 130
            exit_code = node.result_code
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
            print(f"CSV: {node.samples_path}")
            print(f"metadata: {node.output_dir / 'metadata.json'}")
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
