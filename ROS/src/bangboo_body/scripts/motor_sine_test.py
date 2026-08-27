#!/usr/bin/env python3
"""Run a bounded MIT position sine test through the unified motor interface."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import statistics
import time

import rclpy
from bangboo_body.msg import BodyMotorCommand, BodyMotorControl, BodyMotorState
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


AXIS_INDEX = {"yaw": 0, "roll": 1, "pitch": 2}
CSV_FIELDS = (
    "sample_index",
    "axis",
    "feedback_rx_elapsed_s",
    "feedback_interval_s",
    "fresh_feedback",
    "state_sequence",
    "feedback_stamp_ns",
    "command_sequence",
    "command_elapsed_s",
    "command_period_s",
    "command_lateness_s",
    "command_age_s",
    "center_rad",
    "amplitude_rad",
    "frequency_hz",
    "publish_rate_hz",
    "trajectory_position_rad",
    "trajectory_velocity_rad_s",
    "trajectory_acceleration_rad_s2",
    "command_position_rad",
    "command_position_step_rad",
    "mit_velocity_command_rad_s",
    "kp",
    "kd",
    "actual_position_rad",
    "actual_position_step_rad",
    "tracking_error_rad",
    "tracking_error_deg",
    "actual_velocity_rad_s",
    "actual_torque_nm",
    "motor_state",
    "online",
    "mos_temperature_c",
    "coil_temperature_c",
    "can_tx_count",
    "can_rx_count",
    "can_tx_drop_count",
    "can_error_count",
    "can_rx_overflow_count",
    "control_cycle_overrun_count",
    "control_max_lateness_ns",
    "control_max_execution_ns",
    "feedback_internal_max_gap_ns",
    "feedback_internal_gap_over_50ms_count",
    "feedback_internal_gap_over_100ms_count",
    "feedback_processing_max_delay_ns",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", choices=AXIS_INDEX, default="pitch")
    parser.add_argument(
        "--center",
        type=float,
        help=(
            "fixed absolute trajectory center in rad; default: the first online "
            "feedback position"
        ),
    )
    parser.add_argument("--amplitude", type=float, default=0.05, help="rad, max 0.20")
    parser.add_argument("--frequency", type=float, default=0.20, help="Hz, max 1.0")
    parser.add_argument("--rate", type=float, default=200.0, help="command publish rate in Hz")
    parser.add_argument("--kp", type=float, default=3.0, help="MIT position gain, max 20")
    parser.add_argument("--kd", type=float, default=0.20, help="MIT damping gain, max 2")
    parser.add_argument("--duration", type=float, default=10.0, help="seconds, max 60")
    parser.add_argument("--feedback-timeout", type=float, default=3.0)
    parser.add_argument(
        "--max-center-offset",
        type=float,
        default=0.05,
        help=(
            "maximum allowed difference between current position and a fixed "
            "--center in rad; max 0.20 (default: 0.05)"
        ),
    )
    parser.add_argument(
        "--center-ramp-duration",
        type=float,
        default=2.0,
        help=(
            "smooth move duration to a fixed --center before logging in seconds; "
            "max 10 (default: 2.0)"
        ),
    )
    parser.add_argument(
        "--log",
        type=Path,
        help="CSV output path; default: runtime/logs/dm-sine-<axis>-<timestamp>.csv",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    limits = (
        ("amplitude", args.amplitude, 0.0, 0.20),
        ("frequency", args.frequency, 0.0, 1.0),
        ("rate", args.rate, 1.0, 500.0),
        ("kp", args.kp, 0.0, 20.0),
        ("kd", args.kd, 0.0, 2.0),
        ("duration", args.duration, 0.0, 60.0),
        ("feedback-timeout", args.feedback_timeout, 0.0, 10.0),
        ("max-center-offset", args.max_center_offset, 0.0, 0.20),
        ("center-ramp-duration", args.center_ramp_duration, 0.0, 10.0),
    )
    for name, value, minimum, maximum in limits:
        if not math.isfinite(value) or value <= minimum or value > maximum:
            raise SystemExit(f"{name} must be finite and in ({minimum}, {maximum}]")
    if args.center is not None:
        if not math.isfinite(args.center) or abs(args.center) > 12.5:
            raise SystemExit("center must be finite and in [-12.5, 12.5] rad")
        if abs(args.center) + args.amplitude > 12.5:
            raise SystemExit("center +/- amplitude must remain in [-12.5, 12.5] rad")


class MotorSineTest(Node):
    def __init__(self, axis: str, args: argparse.Namespace) -> None:
        super().__init__("motor_sine_test")
        self.axis = axis
        self.args = args
        self.index = AXIS_INDEX[axis]
        self.mask = 1 << self.index
        self.sequence = 0
        self.center: float | None = args.center
        self.initial_feedback_position: float | None = None
        self.current_position: float | None = None
        self.pretest_position: float | None = None
        self.online = False
        self.test_start: float | None = None
        self.latest_command: dict[str, float | int] | None = None
        self.last_feedback_stamp_ns: int | None = None
        self.last_fresh_feedback_rx: float | None = None
        self.last_actual_position: float | None = None
        self.rows: list[dict[str, float | int | str | bool]] = []
        self.command_periods: list[float] = []
        self.command_lateness: list[float] = []
        self.command_publisher = self.create_publisher(
            BodyMotorCommand, "/body_motors/command", 10)
        self.control_publisher = self.create_publisher(
            BodyMotorControl, "/body_motors/control", 10)
        self.create_subscription(
            BodyMotorState,
            "/body_motors/state",
            self.on_state,
            qos_profile_sensor_data,
        )

    def on_state(self, message: BodyMotorState) -> None:
        received_at = time.monotonic()
        self.online = bool(message.online[self.index])
        position = float(message.position[self.index])
        if self.online and math.isfinite(position):
            self.current_position = position
            if self.initial_feedback_position is None:
                self.initial_feedback_position = position
            if self.center is None:
                self.center = position
        if self.test_start is None or self.latest_command is None or self.center is None:
            return

        feedback_stamp = message.feedback_stamp[self.index]
        feedback_stamp_ns = int(feedback_stamp.sec) * 1_000_000_000 + int(
            feedback_stamp.nanosec)
        fresh_feedback = feedback_stamp_ns != self.last_feedback_stamp_ns
        feedback_interval = math.nan
        actual_position_step = math.nan
        if fresh_feedback:
            if self.last_fresh_feedback_rx is not None:
                feedback_interval = received_at - self.last_fresh_feedback_rx
            if self.last_actual_position is not None:
                actual_position_step = position - self.last_actual_position
            self.last_feedback_stamp_ns = feedback_stamp_ns
            self.last_fresh_feedback_rx = received_at
            self.last_actual_position = position

        command = self.latest_command
        tracking_error = float(command["position"]) - position
        self.rows.append({
            "sample_index": len(self.rows),
            "axis": self.axis,
            "feedback_rx_elapsed_s": received_at - self.test_start,
            "feedback_interval_s": feedback_interval,
            "fresh_feedback": fresh_feedback,
            "state_sequence": int(message.sequence),
            "feedback_stamp_ns": feedback_stamp_ns,
            "command_sequence": int(command["sequence"]),
            "command_elapsed_s": float(command["elapsed"]),
            "command_period_s": float(command["period"]),
            "command_lateness_s": float(command["lateness"]),
            "command_age_s": received_at - float(command["sent_at"]),
            "center_rad": self.center,
            "amplitude_rad": self.args.amplitude,
            "frequency_hz": self.args.frequency,
            "publish_rate_hz": self.args.rate,
            "trajectory_position_rad": float(command["position"]),
            "trajectory_velocity_rad_s": float(command["trajectory_velocity"]),
            "trajectory_acceleration_rad_s2": float(command["trajectory_acceleration"]),
            "command_position_rad": float(command["position"]),
            "command_position_step_rad": float(command["position_step"]),
            # This diagnostic intentionally isolates the MIT position loop.
            "mit_velocity_command_rad_s": 0.0,
            "kp": self.args.kp,
            "kd": self.args.kd,
            "actual_position_rad": position,
            "actual_position_step_rad": actual_position_step,
            "tracking_error_rad": tracking_error,
            "tracking_error_deg": math.degrees(tracking_error),
            "actual_velocity_rad_s": float(message.velocity[self.index]),
            "actual_torque_nm": float(message.torque[self.index]),
            "motor_state": int(message.state[self.index]),
            "online": self.online,
            "mos_temperature_c": float(message.mos_temperature[self.index]),
            "coil_temperature_c": float(message.coil_temperature[self.index]),
            "can_tx_count": int(message.can_tx_count),
            "can_rx_count": int(message.can_rx_count),
            "can_tx_drop_count": int(message.can_tx_drop_count),
            "can_error_count": int(message.can_error_count),
            "can_rx_overflow_count": int(message.can_rx_overflow_count),
            "control_cycle_overrun_count": int(message.control_cycle_overrun_count),
            "control_max_lateness_ns": int(message.control_max_lateness_ns),
            "control_max_execution_ns": int(message.control_max_execution_ns),
            "feedback_internal_max_gap_ns": int(
                message.feedback_max_gap_ns[self.index]
            ),
            "feedback_internal_gap_over_50ms_count": int(
                message.feedback_gap_over_50ms_count[self.index]
            ),
            "feedback_internal_gap_over_100ms_count": int(
                message.feedback_gap_over_100ms_count[self.index]
            ),
            "feedback_processing_max_delay_ns": int(
                message.feedback_processing_max_delay_ns[self.index]
            ),
        })

    def next_sequence(self) -> int:
        self.sequence += 1
        return self.sequence

    def send_control(self, command: int) -> None:
        message = BodyMotorControl()
        message.header.stamp = self.get_clock().now().to_msg()
        message.sequence = self.next_sequence()
        message.command = command
        message.axis_mask = self.mask
        self.control_publisher.publish(message)

    def send_mit(
        self,
        position: float,
        kp: float,
        kd: float,
        telemetry: dict[str, float] | None = None,
    ) -> None:
        message = BodyMotorCommand()
        message.header.stamp = self.get_clock().now().to_msg()
        message.sequence = self.next_sequence()
        message.axis_mask = self.mask
        message.position[self.index] = position
        message.velocity[self.index] = 0.0
        message.kp[self.index] = kp
        message.kd[self.index] = kd
        message.torque[self.index] = 0.0
        if telemetry is not None:
            self.latest_command = {
                **telemetry,
                "sequence": message.sequence,
                "position": position,
            }
            period = float(telemetry["period"])
            if math.isfinite(period):
                self.command_periods.append(period)
            self.command_lateness.append(float(telemetry["lateness"]))
        self.command_publisher.publish(message)

    def disable(self) -> None:
        self.send_control(BodyMotorControl.DISABLE)
        rclpy.spin_once(self, timeout_sec=0.05)

    def connected(self) -> bool:
        return (
            self.command_publisher.get_subscription_count() > 0
            and self.control_publisher.get_subscription_count() > 0
        )

    def start_recording(self, started_at: float) -> None:
        self.test_start = started_at
        self.last_feedback_stamp_ns = None
        self.last_fresh_feedback_rx = None
        self.last_actual_position = None

    def stop_recording(self) -> None:
        self.test_start = None

    @staticmethod
    def percentile(values: list[float], ratio: float) -> float:
        ordered = sorted(values)
        return ordered[round((len(ordered) - 1) * ratio)]

    def write_log(self, path: Path) -> None:
        if not self.rows:
            print("no sine-test samples were recorded")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)

        fresh_rows = [row for row in self.rows if bool(row["fresh_feedback"])]
        error_degrees = [abs(float(row["tracking_error_deg"])) for row in fresh_rows]
        signed_error_radians = [float(row["tracking_error_rad"]) for row in fresh_rows]
        feedback_intervals = [
            float(row["feedback_interval_s"])
            for row in fresh_rows
            if math.isfinite(float(row["feedback_interval_s"]))
        ]
        if not fresh_rows or not feedback_intervals or not self.command_periods:
            print(f"CSV log: {path}")
            print("not enough fresh samples to create a summary")
            return
        actual_positions = [float(row["actual_position_rad"]) for row in fresh_rows]
        actual_steps_degrees = [
            abs(math.degrees(float(row["actual_position_step_rad"])))
            for row in fresh_rows
            if math.isfinite(float(row["actual_position_step_rad"]))
        ]
        actual_torques = [float(row["actual_torque_nm"]) for row in fresh_rows]
        first_row, last_row = self.rows[0], self.rows[-1]
        summary_path = path.with_suffix(".summary.txt")
        rms_error_degrees = math.degrees(math.sqrt(statistics.mean(
            error * error for error in signed_error_radians)))
        summary_lines = [
            f"axis={self.axis}",
            f"samples={len(self.rows)}",
            f"fresh_feedback_samples={len(fresh_rows)}",
            f"center_source={'fixed' if self.args.center is not None else 'feedback'}",
            f"center_rad={self.center:.9f}",
            "initial_feedback_position_rad="
            f"{self.initial_feedback_position:.9f}",
            f"pretest_position_rad={self.pretest_position:.9f}",
            "pretest_center_error_rad="
            f"{self.center - self.pretest_position:.9f}",
            f"amplitude_rad={self.args.amplitude:.9f}",
            f"frequency_hz={self.args.frequency:.6f}",
            f"requested_publish_rate_hz={self.args.rate:.3f}",
            f"kp={self.args.kp:.6f}",
            f"kd={self.args.kd:.6f}",
            f"rms_tracking_error_deg={rms_error_degrees:.6f}",
            f"p95_abs_tracking_error_deg={self.percentile(error_degrees, 0.95):.6f}",
            f"max_abs_tracking_error_deg={max(error_degrees):.6f}",
            "actual_position_range_deg="
            f"{math.degrees(max(actual_positions) - min(actual_positions)):.6f}",
            "p95_abs_actual_position_step_deg="
            f"{self.percentile(actual_steps_degrees, 0.95):.6f}",
            f"max_abs_actual_position_step_deg={max(actual_steps_degrees):.6f}",
            "rms_actual_torque_nm="
            f"{math.sqrt(statistics.mean(value * value for value in actual_torques)):.6f}",
            f"max_abs_actual_torque_nm={max(map(abs, actual_torques)):.6f}",
            "measured_command_rate_hz="
            f"{1.0 / statistics.mean(self.command_periods):.3f}",
            f"mean_command_period_ms={statistics.mean(self.command_periods) * 1000.0:.6f}",
            f"max_command_period_ms={max(self.command_periods) * 1000.0:.6f}",
            f"max_command_lateness_ms={max(self.command_lateness) * 1000.0:.6f}",
            "mean_feedback_interval_ms="
            f"{statistics.mean(feedback_intervals) * 1000.0:.6f}",
            "measured_fresh_feedback_rate_hz="
            f"{1.0 / statistics.mean(feedback_intervals):.3f}",
            f"max_feedback_interval_ms={max(feedback_intervals) * 1000.0:.6f}",
            "can_tx_drop_delta=" + str(
                int(last_row["can_tx_drop_count"]) - int(first_row["can_tx_drop_count"])),
            "can_error_delta=" + str(
                int(last_row["can_error_count"]) - int(first_row["can_error_count"])),
        ]
        summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
        print(f"CSV log: {path}")
        print(f"summary: {summary_path}")


def default_log_path(axis: str) -> Path:
    project_root = Path(__file__).resolve().parents[4]
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    return project_root / "runtime" / "logs" / f"dm-sine-{axis}-{timestamp}.csv"


def move_to_fixed_center(
    node: MotorSineTest,
    center: float,
    args: argparse.Namespace,
) -> None:
    """Move smoothly to an explicitly requested center before recording."""
    if node.current_position is None:
        raise RuntimeError(f"no finite position feedback from {args.axis} axis")
    start_position = node.current_position
    center_offset = center - start_position
    if abs(center_offset) > args.max_center_offset:
        raise RuntimeError(
            f"fixed center is {abs(center_offset):.6f}rad "
            f"({abs(math.degrees(center_offset)):.3f}deg) from the current position; "
            f"limit is {args.max_center_offset:.6f}rad. Move the joint closer or "
            "increase --max-center-offset deliberately"
        )

    print(
        f"moving from {start_position:.6f}rad to fixed center {center:.6f}rad "
        f"over {args.center_ramp_duration:.2f}s"
    )
    started_at = time.monotonic()
    next_cycle = started_at
    while rclpy.ok():
        now = time.monotonic()
        progress = min(1.0, (now - started_at) / args.center_ramp_duration)
        # Cubic smoothstep keeps commanded velocity continuous at both ends.
        blend = progress * progress * (3.0 - 2.0 * progress)
        position = start_position + center_offset * blend
        node.send_mit(position, args.kp, args.kd)
        rclpy.spin_once(node, timeout_sec=0.0)
        if not node.online:
            raise RuntimeError(f"{args.axis} feedback went offline while moving to center")
        if progress >= 1.0:
            break
        next_cycle += 1.0 / args.rate
        while rclpy.ok() and time.monotonic() < next_cycle:
            remaining = next_cycle - time.monotonic()
            rclpy.spin_once(node, timeout_sec=min(remaining, 0.002))

    # Hold briefly so the first logged sample is not part of the pre-position move.
    hold_until = time.monotonic() + 0.25
    while rclpy.ok() and time.monotonic() < hold_until:
        rclpy.spin_once(node, timeout_sec=min(hold_until - time.monotonic(), 0.01))


def main() -> int:
    args = parse_args()
    validate_args(args)
    rclpy.init()
    node = MotorSineTest(args.axis, args)
    log_path = args.log.expanduser().resolve() if args.log else default_log_path(args.axis)
    exit_code = 0
    try:
        deadline = time.monotonic() + args.feedback_timeout
        while rclpy.ok() and not node.connected() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
        if not node.connected():
            raise RuntimeError(
                "dm_motors_node is not connected; verify that can0 is UP, then run "
                "'ros2 launch bangboo_body dm_motor.launch.py' in another terminal")

        # The motor only reports after receiving a MIT frame. Start with an enabled,
        # zero-gain probe so feedback can establish the safe position centre without
        # producing commanded torque.
        deadline = time.monotonic() + args.feedback_timeout
        next_probe = 0.0
        while (
            rclpy.ok()
            and node.initial_feedback_position is None
            and time.monotonic() < deadline
        ):
            now = time.monotonic()
            if now >= next_probe:
                node.send_control(BodyMotorControl.ENABLE)
                node.send_mit(0.0, 0.0, 0.0)
                next_probe = now + 0.2
            rclpy.spin_once(node, timeout_sec=0.05)
        if node.initial_feedback_position is None or node.center is None:
            raise RuntimeError(f"no online feedback from {args.axis} axis")

        center = node.center
        if args.center is not None:
            move_to_fixed_center(node, center, args)
        if node.current_position is None:
            raise RuntimeError(f"no finite position feedback from {args.axis} axis")
        node.pretest_position = node.current_position
        print(
            f"axis={args.axis} center={center:.6f}rad "
            f"center_source={'fixed' if args.center is not None else 'feedback'} "
            f"pretest_position={node.pretest_position:.6f}rad "
            f"amplitude={args.amplitude:.4f}rad "
            f"frequency={args.frequency:.3f}Hz rate={args.rate:.1f}Hz "
            f"kp={args.kp:.3f} kd={args.kd:.3f} duration={args.duration:.1f}s"
        )

        start = time.monotonic()
        node.start_recording(start)
        next_cycle = start
        last_command_at: float | None = None
        last_position: float | None = None
        while rclpy.ok():
            now = time.monotonic()
            elapsed = now - start
            if elapsed >= args.duration:
                break
            if not node.online:
                raise RuntimeError(f"{args.axis} feedback went offline")
            angular_frequency = 2.0 * math.pi * args.frequency
            phase = angular_frequency * elapsed
            position = center + args.amplitude * math.sin(phase)
            trajectory_velocity = args.amplitude * angular_frequency * math.cos(phase)
            trajectory_acceleration = (
                -args.amplitude * angular_frequency ** 2 * math.sin(phase))
            command_period = math.nan if last_command_at is None else now - last_command_at
            position_step = 0.0 if last_position is None else position - last_position
            node.send_mit(position, args.kp, args.kd, {
                "elapsed": elapsed,
                "period": command_period,
                "lateness": max(0.0, now - next_cycle),
                "sent_at": now,
                "trajectory_velocity": trajectory_velocity,
                "trajectory_acceleration": trajectory_acceleration,
                "position_step": position_step,
            })
            last_command_at = now
            last_position = position
            next_cycle += 1.0 / args.rate
            while rclpy.ok() and time.monotonic() < next_cycle:
                remaining = next_cycle - time.monotonic()
                rclpy.spin_once(node, timeout_sec=min(remaining, 0.002))
            if time.monotonic() > next_cycle + 1.0 / args.rate:
                next_cycle = time.monotonic()
    except KeyboardInterrupt:
        print("interrupted")
    except RuntimeError as error:
        exit_code = 1
        print(f"sine test refused safely: {error}")
    finally:
        node.stop_recording()
        node.disable()
        if node.rows:
            try:
                node.write_log(log_path)
            except Exception as error:
                exit_code = 1
                print(f"failed to write sine-test log: {error}")
        elif exit_code == 0:
            print("no sine-test samples were recorded")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print("motor disabled")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
