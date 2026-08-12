#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import time

import rclpy
from bangboo_body.msg import BodyMotorCommand, BodyMotorControl, BodyMotorState
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish a gentle MIT yaw sine trajectory")
    parser.add_argument("--rate", type=float, default=50.0, help="command rate in Hz")
    parser.add_argument("--frequency", type=float, default=0.2, help="sine frequency in Hz")
    parser.add_argument("--amplitude", type=float, default=0.05, help="sine amplitude in rad")
    parser.add_argument("--kp", type=float, default=3.6)
    parser.add_argument("--kd", type=float, default=0.24)
    parser.add_argument("--duration", type=float, default=0.0, help="seconds; 0 runs until Ctrl+C")
    parser.add_argument("--feedback-timeout", type=float, default=3.0)
    return parser.parse_args()


class YawSineTest(Node):
    def __init__(self) -> None:
        super().__init__("yaw_sine_test")
        self.center: float | None = None
        self.sequence = 0
        self.publisher = self.create_publisher(
            BodyMotorCommand, "/body_motors/command", 10)
        self.control_publisher = self.create_publisher(
            BodyMotorControl, "/body_motors/control", 10)
        self.subscription = self.create_subscription(
            BodyMotorState, "/body_motors/state", self.on_feedback, qos_profile_sensor_data)

    def on_feedback(self, message: BodyMotorState) -> None:
        if self.center is None and message.online[0]:
            self.center = float(message.position[0])

    def send(self, position: float, kp: float, kd: float) -> None:
        self.sequence += 1
        message = BodyMotorCommand()
        message.header.stamp = self.get_clock().now().to_msg()
        message.sequence = self.sequence
        message.axis_mask = 0x01
        message.position[0] = position
        message.kp[0] = kp
        message.kd[0] = kd
        self.publisher.publish(message)

    def control(self, command: int) -> None:
        self.sequence += 1
        message = BodyMotorControl()
        message.header.stamp = self.get_clock().now().to_msg()
        message.sequence = self.sequence
        message.command = command
        message.axis_mask = 0x01
        self.control_publisher.publish(message)

    def stop(self) -> None:
        self.control(BodyMotorControl.DISABLE)
        rclpy.spin_once(self, timeout_sec=0.05)


def main() -> int:
    args = parse_args()
    if args.rate <= 0 or args.frequency <= 0 or args.amplitude <= 0:
        raise SystemExit("rate, frequency and amplitude must be positive")

    rclpy.init()
    node = YawSineTest()
    deadline = time.monotonic() + args.feedback_timeout
    try:
        while node.center is None and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
        if node.center is None:
            raise RuntimeError("no yaw feedback; motor command was not started")

        center = node.center
        node.control(BodyMotorControl.ENABLE)
        print(
            f"yaw center={center:.4f}rad amplitude={args.amplitude:.4f}rad "
            f"sine={args.frequency:.3f}Hz publish={args.rate:.1f}Hz "
            f"kp={args.kp:.3f} kd={args.kd:.3f}"
        )
        start = time.monotonic()
        period = 1.0 / args.rate
        while rclpy.ok():
            cycle_start = time.monotonic()
            elapsed = cycle_start - start
            if args.duration > 0 and elapsed >= args.duration:
                break
            position = center + args.amplitude * math.sin(
                2.0 * math.pi * args.frequency * elapsed)
            node.send(position, args.kp, args.kd)
            rclpy.spin_once(node, timeout_sec=0.0)
            delay = period - (time.monotonic() - cycle_start)
            if delay > 0:
                time.sleep(delay)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print("yaw sine stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
