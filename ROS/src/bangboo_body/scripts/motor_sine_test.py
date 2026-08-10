#!/usr/bin/env python3
"""Run a bounded MIT position sine test through the unified motor interface."""

from __future__ import annotations

import argparse
import math
import time

import rclpy
from bangboo_body.msg import BodyMotorCommand, BodyMotorControl, BodyMotorState
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


AXIS_INDEX = {"yaw": 0, "roll": 1, "pitch": 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", choices=AXIS_INDEX, default="pitch")
    parser.add_argument("--amplitude", type=float, default=0.05, help="rad, max 0.20")
    parser.add_argument("--frequency", type=float, default=0.20, help="Hz, max 1.0")
    parser.add_argument("--rate", type=float, default=200.0, help="command publish rate in Hz")
    parser.add_argument("--kp", type=float, default=3.0, help="MIT position gain, max 20")
    parser.add_argument("--kd", type=float, default=0.20, help="MIT damping gain, max 2")
    parser.add_argument("--duration", type=float, default=10.0, help="seconds, max 60")
    parser.add_argument("--feedback-timeout", type=float, default=3.0)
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
    )
    for name, value, minimum, maximum in limits:
        if not math.isfinite(value) or value <= minimum or value > maximum:
            raise SystemExit(f"{name} must be finite and in ({minimum}, {maximum}]")


class MotorSineTest(Node):
    def __init__(self, axis: str) -> None:
        super().__init__("motor_sine_test")
        self.axis = axis
        self.index = AXIS_INDEX[axis]
        self.mask = 1 << self.index
        self.sequence = 0
        self.center: float | None = None
        self.online = False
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
        self.online = bool(message.online[self.index])
        position = float(message.position[self.index])
        if self.center is None and self.online and math.isfinite(position):
            self.center = position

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

    def send_mit(self, position: float, kp: float, kd: float) -> None:
        message = BodyMotorCommand()
        message.header.stamp = self.get_clock().now().to_msg()
        message.sequence = self.next_sequence()
        message.axis_mask = self.mask
        message.position[self.index] = position
        message.kp[self.index] = kp
        message.kd[self.index] = kd
        self.command_publisher.publish(message)

    def disable(self) -> None:
        self.send_control(BodyMotorControl.DISABLE)
        rclpy.spin_once(self, timeout_sec=0.05)

    def connected(self) -> bool:
        return (
            self.command_publisher.get_subscription_count() > 0
            and self.control_publisher.get_subscription_count() > 0
        )


def main() -> int:
    args = parse_args()
    validate_args(args)
    rclpy.init()
    node = MotorSineTest(args.axis)
    try:
        deadline = time.monotonic() + args.feedback_timeout
        while rclpy.ok() and not node.connected() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
        if not node.connected():
            raise RuntimeError("dm_motors_node command/control subscriptions are not connected")

        # The motor only reports after receiving a MIT frame. Start with an enabled,
        # zero-gain probe so feedback can establish the safe position centre without
        # producing commanded torque.
        deadline = time.monotonic() + args.feedback_timeout
        next_probe = 0.0
        while rclpy.ok() and node.center is None and time.monotonic() < deadline:
            now = time.monotonic()
            if now >= next_probe:
                node.send_control(BodyMotorControl.ENABLE)
                node.send_mit(0.0, 0.0, 0.0)
                next_probe = now + 0.2
            rclpy.spin_once(node, timeout_sec=0.05)
        if node.center is None:
            raise RuntimeError(f"no online feedback from {args.axis} axis")

        center = node.center
        print(
            f"axis={args.axis} center={center:.6f}rad amplitude={args.amplitude:.4f}rad "
            f"frequency={args.frequency:.3f}Hz rate={args.rate:.1f}Hz "
            f"kp={args.kp:.3f} kd={args.kd:.3f} duration={args.duration:.1f}s"
        )

        start = time.monotonic()
        next_cycle = start
        while rclpy.ok():
            now = time.monotonic()
            elapsed = now - start
            if elapsed >= args.duration:
                break
            if not node.online:
                raise RuntimeError(f"{args.axis} feedback went offline")
            position = center + args.amplitude * math.sin(
                2.0 * math.pi * args.frequency * elapsed)
            node.send_mit(position, args.kp, args.kd)
            rclpy.spin_once(node, timeout_sec=0.0)
            next_cycle += 1.0 / args.rate
            delay = next_cycle - time.monotonic()
            if delay > 0.0:
                time.sleep(delay)
            else:
                next_cycle = time.monotonic()
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        node.disable()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print("motor disabled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
