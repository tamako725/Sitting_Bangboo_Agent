#!/usr/bin/env python3
"""Publish a conservative, smooth ear-motion sequence on isolated test topics."""

import math
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


RATE_HZ = 10.0
DURATION_SECONDS = 16.0
TRAJECTORY_SECONDS = 0.08

LEFT_ROLL_NEUTRAL = 0.09
LEFT_PITCH_NEUTRAL = -3.31
RIGHT_ROLL_NEUTRAL = 4.74
RIGHT_PITCH_NEUTRAL = -5.80

PITCH_AMPLITUDE_DEG = 6.0


class EarMotionTest(Node):
    def __init__(self) -> None:
        super().__init__("ear_agent_motion_simulator")
        self.target_publisher = self.create_publisher(
            String, "/ear_servo/test_target", 10
        )
        self.command_publisher = self.create_publisher(
            String, "/ear_servo/test_command", 10
        )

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

    def disable(self) -> None:
        message = String()
        message.data = "off"
        for _ in range(3):
            self.command_publisher.publish(message)
            rclpy.spin_once(self, timeout_sec=0.05)
            time.sleep(0.1)


def main() -> None:
    rclpy.init()
    node = EarMotionTest()
    completed = False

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

        print("开始12秒连续耳朵动作测试；按 Ctrl+C 可随时失能。")
        started_at = time.monotonic()
        while True:
            elapsed = time.monotonic() - started_at
            if elapsed >= DURATION_SECONDS:
                completed = True
                break

            phase = 2.0 * math.pi * elapsed / 2.0
            # Start/end at neutral while sweeping from 3 degrees inward to
            # 8 degrees outward. Right roll uses the mirrored target below.
            roll_center = 2.5
            roll_amplitude = 5.5
            roll_phase_offset = math.asin(-roll_center / roll_amplitude)
            roll = roll_center + roll_amplitude * math.sin(
                phase + roll_phase_offset
            )
            # Positive pitch moves both ears forward.
            pitch = PITCH_AMPLITUDE_DEG * math.sin(phase)
            node.publish_target(
                LEFT_ROLL_NEUTRAL + roll,
                LEFT_PITCH_NEUTRAL + pitch,
                RIGHT_ROLL_NEUTRAL - roll,
                RIGHT_PITCH_NEUTRAL + pitch,
            )
            time.sleep(1.0 / RATE_HZ)
    except KeyboardInterrupt:
        print("\n测试被中断，正在失能耳朵舵机……")
    except Exception as error:
        print(f"测试未运行：{error}")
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


if __name__ == "__main__":
    main()
