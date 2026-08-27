#!/usr/bin/env python3
"""Measure four-ear command-to-arrival latency and synchronization."""

from __future__ import annotations

import argparse
from collections import deque
import csv
import json
import math
from pathlib import Path
import statistics
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


AXES = ("left_roll", "left_pitch", "right_roll", "right_pitch")
NEUTRAL = (0.09, -3.31, 2.20, -5.80)
OFFSET = (4.0, 4.0, -4.0, 4.0)
STEP_FIELDS = (
    "step",
    "sent_ns",
    "target_left_roll_deg",
    "target_left_pitch_deg",
    "target_right_roll_deg",
    "target_right_pitch_deg",
    "left_roll_arrival_ns",
    "left_pitch_arrival_ns",
    "right_roll_arrival_ns",
    "right_pitch_arrival_ns",
    "left_roll_delay_ms",
    "left_pitch_delay_ms",
    "right_roll_delay_ms",
    "right_pitch_delay_ms",
    "four_axis_sync_error_ms",
    "all_settled_ns",
    "all_settled_delay_ms",
    "settle_samples",
    "success",
    "error",
)
SAMPLE_FIELDS = (
    "step",
    "sent_ns",
    "status_steady_ns",
    "feedback_sequence",
    "status_receive_ns",
    "left_roll_target_deg",
    "left_pitch_target_deg",
    "right_roll_target_deg",
    "right_pitch_target_deg",
    "left_roll_position_deg",
    "left_pitch_position_deg",
    "right_roll_position_deg",
    "right_pitch_position_deg",
    "left_roll_error_deg",
    "left_pitch_error_deg",
    "right_roll_error_deg",
    "right_pitch_error_deg",
)


def parse_status(text: str) -> dict[str, str]:
    """Parse the stable key=value fields from the status String message."""
    result = {}
    for token in text.split():
        if "=" in token:
            key, value = token.split("=", 1)
            result[key] = value
    return result


def nearest_rank(values: list[float], fraction: float) -> float:
    """Return a nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def distribution(values: list[float]) -> dict[str, float | int] | None:
    """Summarize a possibly empty series."""
    if not values:
        return None
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values),
        "p50": nearest_rank(values, 0.50),
        "p95": nearest_rank(values, 0.95),
        "p99": nearest_rank(values, 0.99),
        "max": max(values),
    }


class StepResponseNode(Node):
    """Own the isolated test publishers and collect status snapshots."""

    def __init__(self) -> None:
        super().__init__("ear_servo_step_response")
        self.target_publisher = self.create_publisher(
            String, "/ear_servo/test_target", 10
        )
        self.command_publisher = self.create_publisher(
            String, "/ear_servo/test_command", 10
        )
        self.status_subscription = self.create_subscription(
            String, "/ear_servo/test_status", self.on_status, 20
        )
        self.status_queue: deque[tuple[int, dict[str, str]]] = deque()
        self.latest_status: dict[str, str] = {}

    def on_status(self, message: String) -> None:
        """Buffer parsed status with local reception time."""
        parsed = parse_status(message.data)
        self.latest_status = parsed
        self.status_queue.append((time.monotonic_ns(), parsed))

    def publish_command(self, text: str) -> int:
        """Publish one isolated management command."""
        message = String()
        message.data = text
        sent_ns = time.monotonic_ns()
        self.command_publisher.publish(message)
        return sent_ns

    def publish_target(self, target: tuple[float, ...], duration: float) -> int:
        """Publish one simultaneous four-axis target and return local time."""
        message = String()
        message.data = " ".join(
            [*(f"{value:.3f}" for value in target), f"{duration:.3f}"]
        )
        sent_ns = time.monotonic_ns()
        self.target_publisher.publish(message)
        return sent_ns

    def disable(self) -> None:
        """Request zero current and torque-off redundantly."""
        for _attempt in range(3):
            self.publish_command("off")
            rclpy.spin_once(self, timeout_sec=0.05)
            time.sleep(0.1)


def wait_for_discovery(node: StepResponseNode, timeout_seconds: float = 5.0) -> None:
    """Wait for both isolated command subscriptions."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        if (
            node.target_publisher.get_subscription_count() >= 1
            and node.command_publisher.get_subscription_count() >= 1
        ):
            return
    raise RuntimeError("5秒内未发现耳朵测试节点的target/command订阅者")


def home(node: StepResponseNode) -> None:
    """Execute the production startup-home state machine before measurement."""
    node.publish_command("startup_home 3.0")
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        status = node.latest_status
        if status.get("fault_latched") == "true":
            raise RuntimeError("回中期间故障：" + str(status))
        if status.get("startup_home_complete") == "true":
            node.status_queue.clear()
            return
    raise RuntimeError("20秒内回中未完成：" + str(node.latest_status))


def run_step(
    node: StepResponseNode,
    step: int,
    target: tuple[float, ...],
    duration: float,
    tolerance: float,
    consecutive_required: int,
    timeout_seconds: float,
    samples: list[dict[str, object]],
) -> dict[str, object]:
    """Measure first per-axis threshold crossings and stable all-axis arrival."""
    node.status_queue.clear()
    sent_ns = node.publish_target(target, duration)
    arrivals: list[int | None] = [None] * 4
    settled_count = 0
    settle_samples = 0
    deadline = time.monotonic() + timeout_seconds
    all_settled_ns: int | None = None
    last_feedback_sequence: int | None = None
    error_text = ""
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
        while node.status_queue:
            receive_ns, status = node.status_queue.popleft()
            if status.get("fault_latched") == "true":
                raise RuntimeError(f"step {step}: fault_latched=true")
            try:
                status_ns = int(status["steady_timestamp_ns"])
                feedback_sequence = int(status["feedback_sequence"])
                positions = [float(status[f"{axis}_position"]) for axis in AXES]
                reported_targets = [float(status[f"{axis}_target"]) for axis in AXES]
            except (KeyError, ValueError) as error:
                error_text = f"invalid status: {error}"
                continue
            if last_feedback_sequence == feedback_sequence:
                continue
            last_feedback_sequence = feedback_sequence
            errors = [target[index] - positions[index] for index in range(4)]
            samples.append(
                {
                    "step": step,
                    "sent_ns": sent_ns,
                    "status_steady_ns": status_ns,
                    "feedback_sequence": feedback_sequence,
                    "status_receive_ns": receive_ns,
                    **{
                        f"{axis}_target_deg": reported_targets[index]
                        for index, axis in enumerate(AXES)
                    },
                    **{
                        f"{axis}_position_deg": positions[index]
                        for index, axis in enumerate(AXES)
                    },
                    **{
                        f"{axis}_error_deg": errors[index]
                        for index, axis in enumerate(AXES)
                    },
                }
            )
            for index, error in enumerate(errors):
                if arrivals[index] is None and abs(error) <= tolerance:
                    arrivals[index] = status_ns
            if all(abs(error) <= tolerance for error in errors):
                settled_count += 1
                settle_samples += 1
                if settled_count >= consecutive_required:
                    all_settled_ns = status_ns
                    break
            else:
                settled_count = 0
        if all_settled_ns is not None:
            break
    success = all_settled_ns is not None and all(value is not None for value in arrivals)
    if not success and not error_text:
        error_text = f"not settled within {timeout_seconds:.3f}s"
    numeric_arrivals = [value for value in arrivals if value is not None]
    sync_error_ms = (
        (max(numeric_arrivals) - min(numeric_arrivals)) / 1e6
        if len(numeric_arrivals) == 4
        else -1.0
    )
    row: dict[str, object] = {
        "step": step,
        "sent_ns": sent_ns,
        "settle_samples": settle_samples,
        "success": int(success),
        "error": error_text,
        "four_axis_sync_error_ms": sync_error_ms,
        "all_settled_ns": all_settled_ns or -1,
        "all_settled_delay_ms": (
            (all_settled_ns - sent_ns) / 1e6 if all_settled_ns else -1.0
        ),
    }
    for index, axis in enumerate(AXES):
        arrival = arrivals[index]
        row[f"target_{axis}_deg"] = target[index]
        row[f"{axis}_arrival_ns"] = arrival or -1
        row[f"{axis}_delay_ms"] = (
            (arrival - sent_ns) / 1e6 if arrival is not None else -1.0
        )
    return row


def parse_args() -> argparse.Namespace:
    """Parse a bounded safe test plan."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--trajectory-seconds", type=float, default=0.25)
    parser.add_argument("--settle-timeout-seconds", type=float, default=2.0)
    parser.add_argument("--tolerance-deg", type=float, default=1.0)
    parser.add_argument("--consecutive-samples", type=int, default=3)
    args = parser.parse_args()
    if args.steps <= 0 or args.steps > 1000:
        parser.error("--steps must be in 1..1000")
    if not 0.05 <= args.trajectory_seconds <= 5.0:
        parser.error("--trajectory-seconds must be in 0.05..5.0")
    if args.settle_timeout_seconds <= args.trajectory_seconds:
        parser.error("settle timeout must exceed trajectory duration")
    if not 0.1 <= args.tolerance_deg <= 5.0:
        parser.error("--tolerance-deg must be in 0.1..5.0")
    if args.consecutive_samples <= 0:
        parser.error("--consecutive-samples must be positive")
    return args


def main() -> int:
    """Run alternating four-axis steps and persist buffered evidence."""
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    steps: list[dict[str, object]] = []
    samples: list[dict[str, object]] = []
    rclpy.init()
    node = StepResponseNode()
    exit_code = 0
    try:
        wait_for_discovery(node)
        home(node)
        target_a = tuple(NEUTRAL[index] + OFFSET[index] for index in range(4))
        target_b = tuple(NEUTRAL[index] - OFFSET[index] for index in range(4))
        for step in range(1, args.steps + 1):
            target = target_a if step % 2 else target_b
            row = run_step(
                node,
                step,
                target,
                args.trajectory_seconds,
                args.tolerance_deg,
                args.consecutive_samples,
                args.settle_timeout_seconds,
                samples,
            )
            steps.append(row)
            print(
                f"step={step}/{args.steps} success={row['success']} "
                f"settled_ms={float(row['all_settled_delay_ms']):.3f} "
                f"sync_ms={float(row['four_axis_sync_error_ms']):.3f}",
                flush=True,
            )
            if not row["success"]:
                raise RuntimeError(f"step {step} failed: {row['error']}")
    except KeyboardInterrupt:
        print("测试被中断，正在失能耳朵。", flush=True)
        exit_code = 130
    except Exception as error:
        print(f"测试失败：{error}", flush=True)
        exit_code = 1
    finally:
        try:
            node.publish_target(NEUTRAL, 1.0)
            time.sleep(1.2)
        except Exception:
            pass
        node.disable()
        node.destroy_node()
        rclpy.shutdown()

    with (output_dir / "steps.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=STEP_FIELDS)
        writer.writeheader()
        writer.writerows(steps)
    with (output_dir / "samples.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=SAMPLE_FIELDS)
        writer.writeheader()
        writer.writerows(samples)

    successful_steps = [row for row in steps if row["success"]]
    feedback_period_ms = [
        (int(current["status_steady_ns"]) - int(previous["status_steady_ns"])) / 1e6
        for previous, current in zip(samples, samples[1:])
        if int(current["feedback_sequence"]) > int(previous["feedback_sequence"])
    ]
    per_axis_error = {
        axis: [abs(float(row[f"{axis}_error_deg"])) for row in samples]
        for axis in AXES
    }
    result = {
        "schema_version": 1,
        "definition": {
            "command_time": "publisher time.monotonic_ns immediately before publish",
            "axis_arrival": f"first status within {args.tolerance_deg} degree of final target",
            "all_settled": (
                f"all four axes within tolerance for {args.consecutive_samples} "
                "consecutive 20 ms status samples"
            ),
            "four_axis_sync_error": "max(axis first-arrival time)-min(axis first-arrival time)",
        },
        "test": {
            "attempted_steps": len(steps),
            "successful_steps": len(successful_steps),
            "trajectory_seconds": args.trajectory_seconds,
            "tolerance_deg": args.tolerance_deg,
            "consecutive_samples": args.consecutive_samples,
            "target_a_deg": [NEUTRAL[index] + OFFSET[index] for index in range(4)],
            "target_b_deg": [NEUTRAL[index] - OFFSET[index] for index in range(4)],
        },
        "all_settled_delay_ms": distribution(
            [float(row["all_settled_delay_ms"]) for row in successful_steps]
        ),
        "four_axis_sync_error_ms": distribution(
            [float(row["four_axis_sync_error_ms"]) for row in successful_steps]
        ),
        "feedback_status_period_ms": distribution(feedback_period_ms),
        "absolute_tracking_error_deg": {
            axis: distribution(values) for axis, values in per_axis_error.items()
        },
        "files": {"steps": "steps.csv", "samples": "samples.csv"},
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
