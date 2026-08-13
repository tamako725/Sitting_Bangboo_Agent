#!/usr/bin/env python3
"""Run the full ear controller through a symmetric +/-5 degree sine test."""

import argparse
import math
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


RATE_HZ = 50.0
DEFAULT_DURATION_SECONDS = 60.0
FREQUENCY_HZ = 0.5
AMPLITUDE_DEG = 5.0
TRAJECTORY_SECONDS = 1.0 / RATE_HZ

LEFT_ROLL_NEUTRAL = 0.09
LEFT_PITCH_NEUTRAL = -3.31
RIGHT_ROLL_NEUTRAL = 2.20
RIGHT_PITCH_NEUTRAL = -5.80

class EarMotionTest(Node):
    def __init__(self) -> None:
        super().__init__("ear_agent_motion_simulator")
        self.target_publisher = self.create_publisher(
            String, "/ear_servo/test_target", 10
        )
        self.command_publisher = self.create_publisher(
            String, "/ear_servo/test_command", 10
        )
        self.status_subscription = self.create_subscription(
            String, "/ear_servo/test_status", self._status_callback, 10
        )
        self.latest_status = ""
        self.startup_home_complete = False
        self.fault_latched = False

    def _status_callback(self, message: String) -> None:
        self.latest_status = message.data
        self.startup_home_complete = "startup_home_complete=true" in message.data
        self.fault_latched = "fault_latched=true" in message.data

    def publish_target(
        self,
        left_roll: float,
        left_pitch: float,
        right_roll: float,
        right_pitch: float,
        trajectory_seconds: float = TRAJECTORY_SECONDS,
    ) -> None:
        message = String()
        message.data = (
            f"{left_roll:.2f} {left_pitch:.2f} "
            f"{right_roll:.2f} {right_pitch:.2f} "
            f"{trajectory_seconds:.2f}"
        )
        self.target_publisher.publish(message)
        rclpy.spin_once(self, timeout_sec=0.0)

    def publish_neutral(self) -> None:
        self.publish_target(
            LEFT_ROLL_NEUTRAL,
            LEFT_PITCH_NEUTRAL,
            RIGHT_ROLL_NEUTRAL,
            RIGHT_PITCH_NEUTRAL,
        )

    def publish_command(self, command: str) -> None:
        message = String()
        message.data = command
        self.command_publisher.publish(message)
        rclpy.spin_once(self, timeout_sec=0.0)

    def disable(self) -> None:
        message = String()
        message.data = "off"
        for _ in range(3):
            self.command_publisher.publish(message)
            rclpy.spin_once(self, timeout_sec=0.05)
            time.sleep(0.1)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the complete four-ear-servo controller with a +/-5 degree sine."
    )
    parser.add_argument(
        "--duration-seconds", type=float, default=DEFAULT_DURATION_SECONDS
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.duration_seconds <= 0:
        raise SystemExit("--duration-seconds must be positive")
    rclpy.init()
    node = EarMotionTest()
    completed = False
    exit_code = 0

    try:
        # DDS discovery may take more than one second on the desktop. Process
        # graph events while waiting, but never publish a physical command
        # until both isolated test subscriptions have been discovered.
        discovery_deadline = time.monotonic() + 5.0
        while time.monotonic() < discovery_deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if (
                node.target_publisher.get_subscription_count() >= 1
                and node.command_publisher.get_subscription_count() >= 1
            ):
                break
        else:
            raise RuntimeError(
                "5秒内没有发现耳朵测试话题订阅者；请确认 "
                "ear_servo_control_node 正在运行，且两个终端的 ROS_DOMAIN_ID 相同"
            )

        node.publish_command("startup_home 3.0")
        home_deadline = time.monotonic() + 20.0
        while time.monotonic() < home_deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.fault_latched:
                raise RuntimeError(
                    "同步回中期间发生故障：" + (node.latest_status or "无状态详情")
                )
            if node.startup_home_complete:
                break
        else:
            raise RuntimeError(
                "20秒内同步回中未完成：" + (node.latest_status or "未收到状态")
            )

        print(
            f"开始 {args.duration_seconds:.1f} 秒完整控制测试："
            f"50 Hz、{FREQUENCY_HZ:.2f} Hz正弦、各轴严格±{AMPLITUDE_DEG:.1f}°；"
            "按 Ctrl+C 可随时失能。"
        )
        started_at = time.monotonic()
        next_publish = started_at
        while True:
            elapsed = time.monotonic() - started_at
            if elapsed >= args.duration_seconds:
                completed = True
                break

            phase = 2.0 * math.pi * FREQUENCY_HZ * elapsed
            offset = AMPLITUDE_DEG * math.sin(phase)
            node.publish_target(
                LEFT_ROLL_NEUTRAL + offset,
                LEFT_PITCH_NEUTRAL + offset,
                RIGHT_ROLL_NEUTRAL - offset,
                RIGHT_PITCH_NEUTRAL + offset,
            )
            if node.fault_latched:
                raise RuntimeError(
                    "正弦测试期间发生故障：" + (node.latest_status or "无状态详情")
                )
            next_publish += 1.0 / RATE_HZ
            delay = next_publish - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_publish = time.monotonic()
    except KeyboardInterrupt:
        print("\n测试被中断，正在失能耳朵舵机……")
        exit_code = 130
    except Exception as error:
        print(f"测试未运行：{error}")
        exit_code = 1
    finally:
        if completed:
            # Give the controller one uninterrupted trajectory to return to
            # neutral, then disable before the normal 1.5 second watchdog.
            node.publish_target(
                LEFT_ROLL_NEUTRAL,
                LEFT_PITCH_NEUTRAL,
                RIGHT_ROLL_NEUTRAL,
                RIGHT_PITCH_NEUTRAL,
                trajectory_seconds=1.0,
            )
            time.sleep(1.2)
        node.disable()
        node.destroy_node()
        rclpy.shutdown()
        print("连续动作测试结束，已发送 off。")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
