#!/usr/bin/env python3
# Copyright 2026 zero
# Licensed under the Apache License, Version 2.0.
"""Low-write event recorder for hardware feedback and SocketCAN delivery stalls."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any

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


PCAP_LINKTYPE_CAN_SOCKETCAN = 227
CAN_ERR_MASK = 0x1FFFFFFF
CAN_RAW_FILTER = 1
CAN_RAW_ERR_FILTER = 2
SO_RXQ_OVFL = 40
CAN_FRAME = struct.Struct("=IB3x8s")


def default_output_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    root = Path(os.environ.get("BANGBOO_PROJECT_ROOT", Path.cwd()))
    return root / "runtime" / "logs" / f"hardware-events-{stamp}"


def parse_can_ids(text: str) -> tuple[int, ...]:
    values: list[int] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token, 16)
        if value < 0 or value > 0x7FF:
            raise ValueError(f"CAN ID超出标准帧范围: {token}")
        values.append(value)
    if not values:
        raise ValueError("至少需要一个CAN ID")
    return tuple(dict.fromkeys(values))


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="低写盘硬件事件采集：平时内存统计，仅在异常和周期摘要时落盘"
    )
    parser.add_argument("--output-dir", type=Path, default=default_output_dir())
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--report-period", type=float, default=10.0)
    parser.add_argument("--system-sample-period", type=float, default=1.0)
    parser.add_argument("--metric-sample-period", type=float, default=0.1)
    parser.add_argument("--feedback-gap-ms", type=float, default=50.0)
    parser.add_argument("--can-capture-gap-ms", type=float, default=100.0)
    parser.add_argument("--can-interface", default="can0")
    parser.add_argument(
        "--can-ids",
        default="001,002,003,011,012,013",
        help="保存到事件pcap的标准CAN ID，十六进制逗号分隔",
    )
    parser.add_argument("--can-pre-event-seconds", type=float, default=5.0)
    parser.add_argument("--can-post-event-seconds", type=float, default=2.0)
    parser.add_argument("--can-ring-seconds", type=float, default=10.0)
    parser.add_argument("--disable-can-ring", action="store_true")
    parser.add_argument("--dm-current-a-per-nm", type=float, default=3.75)
    args = parser.parse_args(argv)
    if args.duration < 0 or args.duration > 3600:
        parser.error("duration必须在[0, 3600]秒内")
    if (
        args.report_period <= 0
        or args.system_sample_period <= 0
        or args.metric_sample_period <= 0
    ):
        parser.error("report、system和metric采样周期必须大于0")
    if args.feedback_gap_ms <= 0:
        parser.error("feedback-gap-ms必须大于0")
    if args.can_capture_gap_ms < args.feedback_gap_ms:
        parser.error("can-capture-gap-ms不能小于feedback-gap-ms")
    if args.can_pre_event_seconds < 0 or args.can_post_event_seconds < 0:
        parser.error("CAN事件前后窗口不能为负数")
    minimum_ring = args.can_pre_event_seconds + args.can_post_event_seconds + 1.0
    if args.can_ring_seconds < minimum_ring:
        parser.error(f"can-ring-seconds必须至少为{minimum_ring:.1f}")
    if args.dm_current_a_per_nm < 0:
        parser.error("dm-current-a-per-nm不能为负数")
    try:
        args.parsed_can_ids = parse_can_ids(args.can_ids)
    except ValueError as error:
        parser.error(str(error))
    return args


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def run_command(command: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        return {
            "command": command,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "returncode": -1, "stdout": "", "stderr": str(error)}


def environment_snapshot(can_interface: str) -> dict[str, Any]:
    return {
        "captured_at_utc": utc_now(),
        "can_interface": run_command(
            ["ip", "-details", "-statistics", "link", "show", can_interface]
        ),
        "realtime_threads": run_command(
            ["ps", "-eLo", "pid,tid,comm,cls,rtprio"]
        ),
    }


def read_key_values(path: str, wanted: set[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                key, separator, value = line.partition(":")
                if separator and key in wanted:
                    result[key] = value.strip()
    except OSError:
        pass
    return result


def read_system_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "wall_time_utc": utc_now(),
        "monotonic_ns": time.monotonic_ns(),
    }
    try:
        snapshot["loadavg"] = Path("/proc/loadavg").read_text(encoding="utf-8").strip()
    except OSError:
        snapshot["loadavg"] = ""
    snapshot["memory"] = read_key_values(
        "/proc/meminfo",
        {"MemAvailable", "SwapFree", "Dirty", "Writeback", "AnonPages", "Slab"},
    )
    pressure: dict[str, str] = {}
    for resource in ("cpu", "io", "memory"):
        try:
            pressure[resource] = Path(f"/proc/pressure/{resource}").read_text(
                encoding="utf-8"
            ).strip()
        except OSError:
            pressure[resource] = ""
    snapshot["pressure"] = pressure
    try:
        with open("/proc/diskstats", encoding="utf-8") as stream:
            snapshot["diskstats"] = [
                line.strip()
                for line in stream
                if any(name in line.split() for name in ("mmcblk0", "nvme0n1", "sda"))
            ]
    except OSError:
        snapshot["diskstats"] = []
    return snapshot


@dataclass(frozen=True)
class CanRecord:
    monotonic_ns: int
    wall_ns: int
    raw_frame: bytes


class CanRingRecorder:
    def __init__(self, interface: str, can_ids: tuple[int, ...], seconds: float) -> None:
        self.interface = interface
        self.can_ids = can_ids
        self.seconds_ns = int(seconds * 1_000_000_000)
        self.records: deque[CanRecord] = deque()
        self.lock = threading.Lock()
        self.running = threading.Event()
        self.thread: threading.Thread | None = None
        self.socket: socket.socket | None = None
        self.start_error = ""
        self.frames_received = 0
        self.kernel_drop_count = 0

    def start(self) -> bool:
        try:
            can_socket = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
            can_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1_048_576)
            try:
                can_socket.setsockopt(socket.SOL_SOCKET, SO_RXQ_OVFL, 1)
            except OSError:
                pass
            filters = b"".join(
                struct.pack("=II", can_id, 0x7FF) for can_id in self.can_ids
            )
            can_socket.setsockopt(socket.SOL_CAN_RAW, CAN_RAW_FILTER, filters)
            can_socket.setsockopt(
                socket.SOL_CAN_RAW,
                CAN_RAW_ERR_FILTER,
                struct.pack("=I", CAN_ERR_MASK),
            )
            can_socket.settimeout(0.2)
            can_socket.bind((self.interface,))
            self.socket = can_socket
        except OSError as error:
            self.start_error = str(error)
            return False
        self.running.set()
        self.thread = threading.Thread(target=self._receive_loop, name="can_event_ring")
        self.thread.start()
        return True

    def _receive_loop(self) -> None:
        assert self.socket is not None
        ancillary_size = socket.CMSG_SPACE(struct.calcsize("=I"))
        while self.running.is_set():
            try:
                raw_frame, ancillary, _flags, _address = self.socket.recvmsg(
                    CAN_FRAME.size, ancillary_size
                )
            except socket.timeout:
                continue
            except OSError:
                if self.running.is_set():
                    self.start_error = "SocketCAN接收线程异常退出"
                break
            if len(raw_frame) != CAN_FRAME.size:
                continue
            record = CanRecord(time.monotonic_ns(), time.time_ns(), raw_frame)
            with self.lock:
                self.records.append(record)
                cutoff = record.monotonic_ns - self.seconds_ns
                while self.records and self.records[0].monotonic_ns < cutoff:
                    self.records.popleft()
                self.frames_received += 1
                for level, kind, data in ancillary:
                    if level == socket.SOL_SOCKET and kind == SO_RXQ_OVFL and len(data) >= 4:
                        self.kernel_drop_count = max(
                            self.kernel_drop_count, struct.unpack("=I", data[:4])[0]
                        )

    def snapshot(self, start_ns: int, end_ns: int) -> list[CanRecord]:
        with self.lock:
            return [
                record
                for record in self.records
                if start_ns <= record.monotonic_ns <= end_ns
            ]

    def stop(self) -> None:
        self.running.clear()
        if self.socket is not None:
            self.socket.close()
        if self.thread is not None:
            self.thread.join(timeout=1.0)


def write_socketcan_pcap(path: Path, records: list[CanRecord]) -> None:
    payload = bytearray(
        struct.pack(
            "<IHHIIII",
            0xA1B23C4D,
            2,
            4,
            0,
            0,
            CAN_FRAME.size,
            PCAP_LINKTYPE_CAN_SOCKETCAN,
        )
    )
    for record in records:
        seconds, nanoseconds = divmod(record.wall_ns, 1_000_000_000)
        can_id, length, data = CAN_FRAME.unpack(record.raw_frame)
        packet = struct.pack(">I", can_id) + bytes((length, 0, 0, 0)) + data
        payload.extend(
            struct.pack("<IIII", seconds, nanoseconds, len(packet), len(packet))
        )
        payload.extend(packet)
    with path.open("xb") as stream:
        stream.write(payload)


class HardwareEventCollector(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("hardware_event_collector")
        self.args = args
        self.output_dir = args.output_dir.expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.events_path = self.output_dir / "events.jsonl"
        self.events_file = self.events_path.open("x", encoding="utf-8", buffering=1)
        self.started_wall = utc_now()
        self.started_monotonic = time.monotonic()
        self.closed = False
        self.dm_messages = 0
        self.ear_messages = 0
        self.stats: dict[str, RunningStats] = {}
        self.gap_threshold_seconds = args.feedback_gap_ms / 1000.0
        self.can_capture_gap_seconds = args.can_capture_gap_ms / 1000.0
        self.last_feedback_ns: list[int | None] = [None] * len(DM_AXES)
        self.gap_counts = {
            axis: {"over_50ms": 0, "over_100ms": 0, "over_500ms": 0, "over_1s": 0}
            for axis in DM_AXES
        }
        self.gap_max_seconds = {axis: 0.0 for axis in DM_AXES}
        self.last_online: list[bool | None] = [None] * len(DM_AXES)
        self.last_state: list[int | None] = [None] * len(DM_AXES)
        self.last_counters: dict[str, int] | None = None
        self.last_internal_gap_50ms: list[int | None] = [None] * len(DM_AXES)
        self.last_internal_gap_100ms: list[int | None] = [None] * len(DM_AXES)
        self.latest_dm: dict[str, Any] = {}
        self.latest_ear: dict[str, Any] = {}
        self.latest_dm_message: BodyMotorState | None = None
        self.next_dm_metric_sample_ns = 0
        self.next_ear_metric_sample_ns = 0
        self.system_ring: deque[dict[str, Any]] = deque(maxlen=30)
        self.pending_can_captures: list[dict[str, Any]] = []
        self.next_capture_id = 1
        self.environment_start = environment_snapshot(args.can_interface)

        self.can_ring: CanRingRecorder | None = None
        if not args.disable_can_ring:
            self.can_ring = CanRingRecorder(
                args.can_interface, args.parsed_can_ids, args.can_ring_seconds
            )
            if not self.can_ring.start():
                self.emit(
                    "collector_warning",
                    {"component": "can_ring", "message": self.can_ring.start_error},
                )
                self.can_ring = None

        self.create_subscription(
            BodyMotorState,
            "/body_motors/state",
            self.on_dm_state,
            qos_profile_sensor_data,
        )
        self.create_subscription(String, "/ear_servo/status", self.on_ear_status, 20)
        self.create_timer(args.system_sample_period, self.sample_system)
        self.create_timer(args.report_period, self.report_progress)
        self.create_timer(0.1, self.finalize_due_can_captures)
        if args.duration > 0:
            self.create_timer(0.1, self.check_duration)
        self.emit(
            "collector_started",
            {
                "can_interface": args.can_interface,
                "feedback_gap_ms": args.feedback_gap_ms,
                "can_capture_gap_ms": args.can_capture_gap_ms,
                "can_ring_enabled": self.can_ring is not None,
                "can_ids": [f"0x{value:03X}" for value in args.parsed_can_ids],
            },
        )
        self.get_logger().info(
            f"low-write hardware event recording started: {self.output_dir}"
        )

    def elapsed(self) -> float:
        return time.monotonic() - self.started_monotonic

    def emit(self, event_type: str, details: dict[str, Any]) -> None:
        event = {
            "schema_version": 1,
            "event": event_type,
            "wall_time_utc": utc_now(),
            "monotonic_ns": time.monotonic_ns(),
            "elapsed_s": self.elapsed(),
            **details,
        }
        self.events_file.write(json.dumps(event, ensure_ascii=False) + "\n")

    def schedule_can_capture(self, reason: str, trigger_ns: int) -> None:
        if self.can_ring is None:
            return
        if self.pending_can_captures and (
            trigger_ns - self.pending_can_captures[-1]["trigger_ns"] < 500_000_000
        ):
            self.pending_can_captures[-1]["reasons"].append(reason)
            return
        capture = {
            "capture_id": self.next_capture_id,
            "trigger_ns": trigger_ns,
            "due_ns": trigger_ns + int(self.args.can_post_event_seconds * 1e9),
            "reasons": [reason],
            "system_context": list(self.system_ring),
        }
        self.next_capture_id += 1
        self.pending_can_captures.append(capture)

    def finalize_due_can_captures(self, force: bool = False) -> None:
        if self.can_ring is None:
            self.pending_can_captures.clear()
            return
        now_ns = time.monotonic_ns()
        remaining: list[dict[str, Any]] = []
        for capture in self.pending_can_captures:
            if not force and now_ns < capture["due_ns"]:
                remaining.append(capture)
                continue
            trigger_ns = capture["trigger_ns"]
            records = self.can_ring.snapshot(
                trigger_ns - int(self.args.can_pre_event_seconds * 1e9),
                min(now_ns, trigger_ns + int(self.args.can_post_event_seconds * 1e9)),
            )
            filename = f"can-event-{capture['capture_id']:04d}.pcap"
            context_filename = f"can-event-{capture['capture_id']:04d}-context.json"
            write_socketcan_pcap(self.output_dir / filename, records)
            (self.output_dir / context_filename).write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "capture_id": capture["capture_id"],
                        "trigger_monotonic_ns": trigger_ns,
                        "reasons": capture["reasons"],
                        "system_context": capture["system_context"],
                    },
                    ensure_ascii=False,
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            self.emit(
                "can_context_saved",
                {
                    "capture_id": capture["capture_id"],
                    "reasons": capture["reasons"],
                    "file": filename,
                    "context_file": context_filename,
                    "frame_count": len(records),
                    "timestamp_mode": "software_receive_time",
                },
            )
        self.pending_can_captures = remaining

    @staticmethod
    def dm_snapshot(message: BodyMotorState) -> dict[str, Any]:
        return {
            "source_sequence": int(message.sequence),
            "counters": {
                "can_tx_count": int(message.can_tx_count),
                "can_rx_count": int(message.can_rx_count),
                "can_tx_drop_count": int(message.can_tx_drop_count),
                "can_error_count": int(message.can_error_count),
                "can_rx_overflow_count": int(message.can_rx_overflow_count),
                "state_snapshot_drop_count": int(message.state_snapshot_drop_count),
                "command_snapshot_drop_count": int(message.command_snapshot_drop_count),
                "control_cycle_overrun_count": int(message.control_cycle_overrun_count),
            },
            "realtime_diagnostics": {
                "control_max_lateness_ns": int(message.control_max_lateness_ns),
                "control_max_execution_ns": int(message.control_max_execution_ns),
                "feedback_max_gap_ns": [
                    int(value) for value in message.feedback_max_gap_ns
                ],
                "feedback_gap_over_50ms_count": [
                    int(value) for value in message.feedback_gap_over_50ms_count
                ],
                "feedback_gap_over_100ms_count": [
                    int(value) for value in message.feedback_gap_over_100ms_count
                ],
                "feedback_processing_max_delay_ns": [
                    int(value)
                    for value in message.feedback_processing_max_delay_ns
                ],
            },
            "online": [bool(value) for value in message.online],
            "state": [int(value) for value in message.state],
            "feedback_stamp_ns": [
                int(value.sec) * 1_000_000_000 + int(value.nanosec)
                for value in message.feedback_stamp
            ],
            "position": [float(value) for value in message.position],
            "velocity": [float(value) for value in message.velocity],
            "torque": [float(value) for value in message.torque],
            "mos_temperature": [float(value) for value in message.mos_temperature],
        }

    def on_dm_state(self, message: BodyMotorState) -> None:
        self.dm_messages += 1
        now_ns = time.monotonic_ns()
        sample_metrics = now_ns >= self.next_dm_metric_sample_ns
        if sample_metrics:
            self.next_dm_metric_sample_ns = now_ns + int(
                self.args.metric_sample_period * 1e9
            )
        gap_axes: list[dict[str, Any]] = []
        internal_gap_axes: list[dict[str, Any]] = []
        transitions: list[dict[str, Any]] = []
        for index, axis in enumerate(DM_AXES):
            stamp = message.feedback_stamp[index]
            stamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
            previous_stamp = self.last_feedback_ns[index]
            if stamp_ns > 0 and stamp_ns != previous_stamp:
                if previous_stamp is not None:
                    gap_seconds = (stamp_ns - previous_stamp) / 1e9
                    self.gap_max_seconds[axis] = max(
                        self.gap_max_seconds[axis], gap_seconds
                    )
                    for threshold, key in (
                        (0.05, "over_50ms"),
                        (0.1, "over_100ms"),
                        (0.5, "over_500ms"),
                        (1.0, "over_1s"),
                    ):
                        if gap_seconds > threshold:
                            self.gap_counts[axis][key] += 1
                    if gap_seconds > self.gap_threshold_seconds:
                        gap_axes.append(
                            {
                                "axis": axis,
                                "gap_seconds": gap_seconds,
                                "previous_feedback_ns": previous_stamp,
                                "current_feedback_ns": stamp_ns,
                            }
                        )
            self.last_feedback_ns[index] = stamp_ns

            internal_over_50ms = int(message.feedback_gap_over_50ms_count[index])
            internal_over_100ms = int(message.feedback_gap_over_100ms_count[index])
            previous_internal_50ms = self.last_internal_gap_50ms[index]
            previous_internal_100ms = self.last_internal_gap_100ms[index]
            baseline_internal_50ms = previous_internal_50ms or 0
            baseline_internal_100ms = previous_internal_100ms or 0
            if internal_over_50ms > baseline_internal_50ms:
                internal_gap_axes.append(
                    {
                        "axis": axis,
                        "max_gap_ns": int(message.feedback_max_gap_ns[index]),
                        "over_50ms_delta": internal_over_50ms
                        - baseline_internal_50ms,
                        "over_100ms_delta": internal_over_100ms
                        - baseline_internal_100ms,
                        "processing_max_delay_ns": int(
                            message.feedback_processing_max_delay_ns[index]
                        ),
                    }
                )
            self.last_internal_gap_50ms[index] = internal_over_50ms
            self.last_internal_gap_100ms[index] = internal_over_100ms

            online = bool(message.online[index])
            state = int(message.state[index])
            if self.last_online[index] is None:
                transitions.append(
                    {"axis": axis, "kind": "initial", "online": online, "state": state}
                )
            else:
                if online != self.last_online[index]:
                    transitions.append(
                        {
                            "axis": axis,
                            "kind": "online",
                            "from": self.last_online[index],
                            "to": online,
                            "state": state,
                        }
                    )
                if state != self.last_state[index]:
                    transitions.append(
                        {
                            "axis": axis,
                            "kind": "state",
                            "from": self.last_state[index],
                            "to": state,
                            "online": online,
                        }
                    )
            self.last_online[index] = online
            self.last_state[index] = state

            if sample_metrics and stamp_ns > 0 and stamp_ns != previous_stamp:
                torque = finite_float(message.torque[index]) if online else None
                current = None
                if torque is not None and self.args.dm_current_a_per_nm > 0:
                    current = torque * self.args.dm_current_a_per_nm
                add_metrics(
                    self.stats,
                    (
                        (f"dm.{axis}.torque_nm", torque),
                        (f"dm.{axis}.estimated_phase_current_a", current),
                        (f"dm.{axis}.position_rad", finite_float(message.position[index])),
                        (f"dm.{axis}.velocity_rad_s", finite_float(message.velocity[index])),
                        (
                            f"dm.{axis}.mos_temperature_c",
                            finite_float(message.mos_temperature[index]),
                        ),
                        (
                            f"dm.{axis}.coil_temperature_c",
                            finite_float(message.coil_temperature[index]),
                        ),
                    ),
                )

        counters = {
            "can_tx_count": int(message.can_tx_count),
            "can_rx_count": int(message.can_rx_count),
            "can_tx_drop_count": int(message.can_tx_drop_count),
            "can_error_count": int(message.can_error_count),
            "can_rx_overflow_count": int(message.can_rx_overflow_count),
            "state_snapshot_drop_count": int(message.state_snapshot_drop_count),
            "command_snapshot_drop_count": int(message.command_snapshot_drop_count),
            "control_cycle_overrun_count": int(message.control_cycle_overrun_count),
        }
        if self.last_counters is not None:
            abnormal = {
                key: counters[key] - self.last_counters[key]
                for key in (
                    "can_tx_drop_count",
                    "can_error_count",
                    "can_rx_overflow_count",
                    "command_snapshot_drop_count",
                    "control_cycle_overrun_count",
                )
                if counters[key] != self.last_counters[key]
            }
            regressions = {
                key: {"from": self.last_counters[key], "to": value}
                for key, value in counters.items()
                if value < self.last_counters[key]
            }
            if abnormal or regressions:
                self.emit(
                    "can_counter_change",
                    {"delta": abnormal, "regressions": regressions, "counters": counters},
                )
                self.schedule_can_capture("can_counter_change", now_ns)
        self.last_counters = counters
        self.latest_dm_message = message
        if internal_gap_axes:
            self.latest_dm = self.dm_snapshot(message)
            self.emit(
                "dm_internal_feedback_gap",
                {"axes": internal_gap_axes, "snapshot": self.latest_dm},
            )
            if any(item["over_100ms_delta"] > 0 for item in internal_gap_axes):
                self.schedule_can_capture("dm_internal_feedback_gap", now_ns)
        if transitions:
            self.latest_dm = self.dm_snapshot(message)
            self.emit(
                "axis_transition",
                {"transitions": transitions, "snapshot": self.latest_dm},
            )
            if any(item["kind"] != "initial" for item in transitions):
                self.schedule_can_capture("axis_transition", now_ns)
        if gap_axes:
            self.latest_dm = self.dm_snapshot(message)
            self.emit(
                "feedback_gap",
                {
                    "threshold_seconds": self.gap_threshold_seconds,
                    "axes": gap_axes,
                    "snapshot": self.latest_dm,
                },
            )
            if (
                max(item["gap_seconds"] for item in gap_axes)
                >= self.can_capture_gap_seconds
            ):
                self.schedule_can_capture("feedback_gap_capture_threshold", now_ns)

    def on_ear_status(self, message: String) -> None:
        self.ear_messages += 1
        now_ns = time.monotonic_ns()
        if now_ns < self.next_ear_metric_sample_ns:
            return
        self.next_ear_metric_sample_ns = now_ns + int(
            self.args.metric_sample_period * 1e9
        )
        status = parse_key_value_status(message.data)
        for axis in EAR_AXES:
            feedback = finite_float(status.get(f"{axis}_feedback_current_ma"))
            command = finite_float(status.get(f"{axis}_command_current_ma"))
            temperature = finite_float(status.get(f"{axis}_temperature_c"))
            add_metrics(
                self.stats,
                (
                    (f"ear.{axis}.feedback_current_ma", feedback),
                    (f"ear.{axis}.command_current_ma", command),
                    (f"ear.{axis}.temperature_c", temperature),
                ),
            )
        self.latest_ear = {
            key: status.get(key)
            for key in ("armed", "mode", "feedback_sequence", "steady_timestamp_ns")
            if key in status
        }

    def sample_system(self) -> None:
        self.system_ring.append(read_system_snapshot())

    def report_progress(self) -> None:
        if self.latest_dm_message is not None:
            self.latest_dm = self.dm_snapshot(self.latest_dm_message)
        summary = {
            "dm_messages": self.dm_messages,
            "ear_messages": self.ear_messages,
            "gap_max_seconds": self.gap_max_seconds,
            "gap_counts": self.gap_counts,
            "latest_dm": self.latest_dm,
            "latest_ear": self.latest_ear,
            "system": self.system_ring[-1] if self.system_ring else {},
        }
        if self.can_ring is not None:
            summary["can_ring"] = {
                "frames_received": self.can_ring.frames_received,
                "kernel_drop_count": self.can_ring.kernel_drop_count,
            }
        self.emit("periodic_summary", summary)
        maximum_gaps = "/".join(
            f"{self.gap_max_seconds[axis] * 1000:.1f}" for axis in DM_AXES
        )
        self.get_logger().info(
            f"event recorder elapsed={self.elapsed():.1f}s "
            f"dm_messages={self.dm_messages} max_gap_ms={maximum_gaps}"
        )

    def check_duration(self) -> None:
        if self.elapsed() >= self.args.duration:
            self.get_logger().info("requested event collection duration reached")
            rclpy.shutdown()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.finalize_due_can_captures(force=True)
        if self.can_ring is not None:
            self.can_ring.stop()
        environment_end = environment_snapshot(self.args.can_interface)
        if self.latest_dm_message is not None:
            self.latest_dm = self.dm_snapshot(self.latest_dm_message)
        summaries = {name: stat.summary() for name, stat in sorted(self.stats.items())}
        summary = {
            "schema_version": 1,
            "mode": "low-write-event-recording",
            "started_at_utc": self.started_wall,
            "ended_at_utc": utc_now(),
            "elapsed_s": self.elapsed(),
            "configuration": {
                "feedback_gap_ms": self.args.feedback_gap_ms,
                "can_capture_gap_ms": self.args.can_capture_gap_ms,
                "report_period": self.args.report_period,
                "system_sample_period": self.args.system_sample_period,
                "metric_sample_period": self.args.metric_sample_period,
                "can_interface": self.args.can_interface,
                "can_ring_seconds": self.args.can_ring_seconds,
                "can_pre_event_seconds": self.args.can_pre_event_seconds,
                "can_post_event_seconds": self.args.can_post_event_seconds,
                "can_ids": [f"0x{value:03X}" for value in self.args.parsed_can_ids],
            },
            "message_counts": {"dm": self.dm_messages, "ear": self.ear_messages},
            "feedback_gaps": {
                axis: {
                    "max_seconds": self.gap_max_seconds[axis],
                    **self.gap_counts[axis],
                }
                for axis in DM_AXES
            },
            "last_dm_snapshot": self.latest_dm,
            "last_ear_snapshot": self.latest_ear,
            "metric_summaries": summaries,
            "can_ring": (
                {
                    "enabled": True,
                    "frames_received": self.can_ring.frames_received,
                    "kernel_drop_count": self.can_ring.kernel_drop_count,
                    "error": self.can_ring.start_error,
                    "timestamp_mode": "software_receive_time",
                }
                if self.can_ring is not None
                else {"enabled": False}
            ),
            "environment": {"start": self.environment_start, "end": environment_end},
            "files": {
                "events": self.events_path.name,
                "can_event_pattern": "can-event-*.pcap",
                "can_context_pattern": "can-event-*-context.json",
            },
        }
        (self.output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        self.events_file.flush()
        self.events_file.close()


def main() -> int:
    full_argv = sys.argv
    args = parse_args(remove_ros_args(args=full_argv)[1:])
    rclpy.init(args=full_argv)
    node: HardwareEventCollector | None = None
    try:
        node = HardwareEventCollector(args)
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
