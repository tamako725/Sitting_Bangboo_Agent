#!/usr/bin/env python3
"""Replay one production ear action through the isolated four-servo controller."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import statistics
import time

from bangboo_agent.config import load_config
from bangboo_agent.motion import ACTION_PATTERN, ActionLibrary, IDLE_MOTION_CODE
from bangboo_agent.output_service import (
    EarTrajectoryLowPass,
    build_motion_player,
    EAR_NEUTRALS,
    ear_stream_payload,
    physical_targets,
)
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


AXES = ("left_roll", "left_pitch", "right_roll", "right_pitch")
NEUTRAL = tuple(float(EAR_NEUTRALS[axis]) for axis in AXES)
TARGET_FIELDS = (
    "iteration", "sequence", "sent_ns", "source_timestamp_ns", "action", "phase",
    "frame", "left_roll_q_deg", "left_pitch_q_deg", "right_roll_q_deg",
    "right_pitch_q_deg", "left_roll_v_deg_s", "left_pitch_v_deg_s",
    "right_roll_v_deg_s", "right_pitch_v_deg_s", "left_roll_a_deg_s2",
    "left_pitch_a_deg_s2", "right_roll_a_deg_s2", "right_pitch_a_deg_s2",
    "left_roll_raw_q_deg", "left_pitch_raw_q_deg", "right_roll_raw_q_deg",
    "right_pitch_raw_q_deg",
)
STATUS_FIELDS = (
    "iteration", "receive_ns", "steady_timestamp_ns", "feedback_sequence",
    "stream_sequence", "action", "phase", "frame", "mode", "armed",
    "fault_latched", "serial_recovery_hold",
    *(
        f"{axis}_{suffix}"
        for axis in AXES
        for suffix in (
            "target", "target_velocity", "target_acceleration", "position",
            "error", "command_current_ma", "feedback_current_ma", "temperature_c",
            "current_limited", "protection", "faulted",
        )
    ),
)


def parse_status(text: str) -> dict[str, str]:
    """Parse the controller's stable key=value status contract."""
    result = {}
    for token in text.split():
        if "=" in token:
            key, value = token.split("=", 1)
            result[key] = value
    return result


def percentile(values: list[float], percent: float) -> float:
    """Return a linearly interpolated percentile."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def distribution(values: list[float]) -> dict[str, float | int] | None:
    """Summarize a possibly empty numeric series."""
    if not values:
        return None
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values),
    }


def make_library_and_validate(config: dict, action: str) -> ActionLibrary:
    """Load the production action assets and require entry/loop/exit phases."""
    output_config = config["output"]
    library = ActionLibrary(
        config["paths"]["action_library"],
        motion_shaping=output_config,
        validate_catalog=False,
    )
    assets = library.actions.get(action)
    if assets is None:
        raise ValueError(f"动作库中不存在 {action}")
    if tuple(assets.phases)[:3] != ("entry", "loop", "exit"):
        raise ValueError(
            f"{action}不是entry/loop/exit三段动作：phases={assets.phases}"
        )
    for code in (action, IDLE_MOTION_CODE):
        preload = library.actions.get(code)
        if preload is None:
            continue
        for path in preload.motions:
            library.motion(path)
    return library


class ProductionActionPlayback:
    """Advance one production MotionPlayer instance on its native phase clock."""

    def __init__(
        self,
        library: ActionLibrary,
        output_config: dict,
        action: str,
        loop_count: int,
        update_period: float,
    ) -> None:
        self.library = library
        self.output_config = output_config
        self.action = action
        self.loop_count = loop_count
        self.update_period = update_period
        self.player = build_motion_player(library, output_config)
        self.filter = EarTrajectoryLowPass(
            float(output_config.get("ear_filter_seconds", 0.04)),
            (
                float(output_config.get("ear_max_velocity_deg_s", 120.0))
                if output_config.get("ear_velocity_limit_enabled", False)
                else None
            ),
            (
                float(output_config.get("ear_max_acceleration_deg_s2", 600.0))
                if output_config.get("ear_acceleration_limit_enabled", False)
                else None
            ),
        )
        assets = library.actions[action]
        loop_index = assets.phases.index("loop")
        self.loop_duration = float(library.motion(assets.motions[loop_index])["duration"])
        self.started = False
        self.exit_requested = False
        self.phase_counts: Counter[str] = Counter()

    def update(self, now: float) -> tuple[dict[str, object] | None, bool]:
        """Return the newest production-shaped ear target and completion state."""
        if not self.started:
            self.player.request(self.action, now)
            self.started = True
        sample = self.player.sample(now)
        if self.exit_requested and sample.get("code") != self.action:
            return None, True

        self.phase_counts[str(sample.get("phase"))] += 1
        self.player.commit_output_pose(sample["joints"], now)
        targets = physical_targets(
            sample["joints"],
            float(self.output_config["ear_transition_seconds"]),
            sample["joint_velocity"],
            sample["joint_acceleration"],
        )
        raw_ears = dict(targets["ears"])
        ears, velocities, accelerations = self.filter.update(
            raw_ears,
            targets["ear_velocities_deg_s"],
            targets["ear_accelerations_deg_s2"],
            now,
        )
        if (
            not self.exit_requested
            and sample.get("phase") == "loop"
            and float(sample.get("phase_elapsed_seconds", 0.0))
            >= self.loop_count * self.loop_duration - self.update_period * 0.5
        ):
            self.player.request(IDLE_MOTION_CODE, now)
            self.exit_requested = True
        return {
            "ears": ears,
            "velocities": velocities,
            "accelerations": accelerations,
            "raw_ears": raw_ears,
            "action": sample.get("code"),
            "phase": sample.get("phase"),
            "frame": int(sample.get("frame", 0)),
        }, False


class IsolatedActionNode(Node):
    """Own isolated test publishers and capture high-rate controller status."""

    def __init__(self) -> None:
        super().__init__("ear_servo_action_repeat")
        self.target_publisher = self.create_publisher(String, "/ear_servo/test_target", 10)
        self.command_publisher = self.create_publisher(String, "/ear_servo/test_command", 10)
        self.status_subscription = self.create_subscription(
            String, "/ear_servo/test_status", self.on_status, 50
        )
        self.latest_status: dict[str, str] = {}
        self.status_rows: list[dict[str, object]] = []
        self.iteration = 0

    def on_status(self, message: String) -> None:
        parsed = parse_status(message.data)
        self.latest_status = parsed
        row: dict[str, object] = {
            "iteration": self.iteration,
            "receive_ns": time.monotonic_ns(),
        }
        for field in STATUS_FIELDS:
            if field in row:
                continue
            if field.endswith("_error"):
                axis = field.removesuffix("_error")
                try:
                    row[field] = float(parsed[f"{axis}_target"]) - float(
                        parsed[f"{axis}_position"]
                    )
                except (KeyError, ValueError):
                    row[field] = ""
            else:
                row[field] = parsed.get(field, "")
        self.status_rows.append(row)

    def publish_command(self, value: str) -> None:
        message = String()
        message.data = value
        self.command_publisher.publish(message)

    def publish_legacy_target(self, values: tuple[float, ...], duration: float) -> None:
        message = String()
        message.data = " ".join(
            [*(f"{value:.3f}" for value in values), f"{duration:.3f}"]
        )
        self.target_publisher.publish(message)

    def publish_stream(self, payload: str) -> int:
        message = String()
        message.data = payload
        sent_ns = time.monotonic_ns()
        self.target_publisher.publish(message)
        return sent_ns

    def disable(self) -> None:
        for _attempt in range(3):
            self.publish_command("off")
            rclpy.spin_once(self, timeout_sec=0.05)
            time.sleep(0.1)


def wait_for_discovery(node: IsolatedActionNode, timeout_seconds: float = 5.0) -> None:
    """Wait until both isolated controller subscriptions are visible."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        if (
            node.target_publisher.get_subscription_count() >= 1
            and node.command_publisher.get_subscription_count() >= 1
        ):
            return
    raise RuntimeError("5秒内未发现隔离耳朵target/command订阅者")


def reject_unsafe_status(node: IsolatedActionNode) -> None:
    """Abort on faults, recovery holds, current limiting, or abnormal protection."""
    status = node.latest_status
    if not status:
        return
    if status.get("fault_latched") == "true":
        raise RuntimeError("耳朵故障锁存：" + str(status))
    if status.get("serial_recovery_hold") == "true":
        raise RuntimeError("串口恢复保持已触发：" + str(status))
    for axis in AXES:
        if status.get(f"{axis}_faulted") == "true":
            raise RuntimeError(f"{axis}故障：" + str(status))
        if status.get(f"{axis}_current_limited") == "true":
            raise RuntimeError(f"{axis}触发电流限制：" + str(status))
        protection = status.get(f"{axis}_protection")
        if protection and protection != "NORMAL":
            raise RuntimeError(f"{axis}保护状态={protection}：" + str(status))


def home(node: IsolatedActionNode) -> None:
    """Execute the production startup-home gate before any action target."""
    node.publish_command("startup_home 3.0")
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        reject_unsafe_status(node)
        if node.latest_status.get("startup_home_complete") == "true":
            return
    raise RuntimeError("20秒内四轴回中未完成：" + str(node.latest_status))


def move_to_neutral(node: IsolatedActionNode, timeout_seconds: float = 15.0) -> None:
    """Return all axes to neutral and require five consecutive settled snapshots."""
    node.publish_legacy_target(NEUTRAL, 1.0)
    settled = 0
    last_sequence = None
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
        reject_unsafe_status(node)
        status = node.latest_status
        sequence = status.get("feedback_sequence")
        if not sequence or sequence == last_sequence:
            continue
        last_sequence = sequence
        try:
            positions = [float(status[f"{axis}_position"]) for axis in AXES]
            velocities = [float(status[f"{axis}_target_velocity"]) for axis in AXES]
        except (KeyError, ValueError):
            settled = 0
            continue
        if all(abs(position - NEUTRAL[index]) <= 2.0 for index, position in enumerate(positions)) \
                and all(abs(velocity) <= 10.0 for velocity in velocities):
            settled += 1
            if settled >= 5:
                return
        else:
            settled = 0
    raise RuntimeError("15秒内未稳定回到中位：" + str(node.latest_status))


def target_row(
    iteration: int,
    sequence: int,
    sent_ns: int,
    source_timestamp_ns: int,
    target: dict[str, object],
) -> dict[str, object]:
    """Flatten one q/v/a/raw stream target for CSV evidence."""
    row: dict[str, object] = {
        "iteration": iteration,
        "sequence": sequence,
        "sent_ns": sent_ns,
        "source_timestamp_ns": source_timestamp_ns,
        "action": target["action"],
        "phase": target["phase"],
        "frame": target["frame"],
    }
    for axis in AXES:
        row[f"{axis}_q_deg"] = target["ears"][axis]
        row[f"{axis}_v_deg_s"] = target["velocities"][axis]
        row[f"{axis}_a_deg_s2"] = target["accelerations"][axis]
        row[f"{axis}_raw_q_deg"] = target["raw_ears"][axis]
    return row


def run_iteration(
    node: IsolatedActionNode,
    library: ActionLibrary,
    output_config: dict,
    action: str,
    iteration: int,
    loop_count: int,
    sequence: int,
    target_rows: list[dict[str, object]],
    timeout_seconds: float,
) -> tuple[int, dict[str, object]]:
    """Run one entry/loop/exit iteration at production update and publish rates."""
    update_period = 1.0 / float(output_config["update_fps"])
    publish_period = 1.0 / float(output_config["ear_publish_fps"])
    playback = ProductionActionPlayback(
        library, output_config, action, loop_count, update_period
    )
    node.iteration = iteration
    started = time.monotonic()
    next_update = started
    next_publish = started
    latest_target: dict[str, object] | None = None
    sent = 0
    while True:
        now = time.monotonic()
        if now - started > timeout_seconds:
            raise RuntimeError(f"第{iteration}轮超过{timeout_seconds:.1f}秒")
        if now < next_update:
            rclpy.spin_once(node, timeout_sec=min(next_update - now, 0.01))
            continue
        reject_unsafe_status(node)
        latest_target, complete = playback.update(now)
        if complete:
            break
        next_update += update_period
        if now > next_update + update_period:
            next_update = now + update_period
        if latest_target is not None and now + update_period * 0.25 >= next_publish:
            sequence += 1
            source_timestamp_ns = time.monotonic_ns()
            payload = ear_stream_payload(
                latest_target["ears"], latest_target["velocities"],
                latest_target["accelerations"], latest_target["raw_ears"],
                sequence, source_timestamp_ns, str(latest_target["action"]),
                str(latest_target["phase"]), int(latest_target["frame"]),
            )
            sent_ns = node.publish_stream(payload)
            target_rows.append(
                target_row(
                    iteration, sequence, sent_ns, source_timestamp_ns, latest_target
                )
            )
            sent += 1
            next_publish += publish_period
            if now > next_publish + publish_period:
                next_publish = now + publish_period
        rclpy.spin_once(node, timeout_sec=0.0)
    return sequence, {
        "iteration": iteration,
        "duration_seconds": time.monotonic() - started,
        "stream_targets_sent": sent,
        "phase_update_counts": dict(playback.phase_counts),
        "success": True,
    }


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    """Write a bounded in-memory result table once after motion stops."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_summary(
    args: argparse.Namespace,
    config: dict,
    iterations: list[dict[str, object]],
    target_rows: list[dict[str, object]],
    status_rows: list[dict[str, object]],
) -> dict[str, object]:
    """Build A/B-comparable target, tracking, current, and temperature summaries."""
    action_status = [
        row for row in status_rows
        if row.get("action") == args.action and int(row.get("iteration") or 0) > 0
    ]
    target_metrics = {}
    status_metrics = {}
    for axis in AXES:
        positions = [float(row[f"{axis}_q_deg"]) for row in target_rows]
        velocities = [abs(float(row[f"{axis}_v_deg_s"])) for row in target_rows]
        accelerations = [abs(float(row[f"{axis}_a_deg_s2"])) for row in target_rows]
        steps = [
            abs(float(current[f"{axis}_q_deg"]) - float(previous[f"{axis}_q_deg"]))
            for previous, current in zip(target_rows, target_rows[1:])
            if current["iteration"] == previous["iteration"]
        ]
        target_metrics[axis] = {
            "position_min_deg": min(positions) if positions else None,
            "position_max_deg": max(positions) if positions else None,
            "position_span_deg": max(positions) - min(positions) if positions else None,
            "absolute_velocity_deg_s": distribution(velocities),
            "absolute_acceleration_deg_s2": distribution(accelerations),
            "absolute_20ms_step_deg": distribution(steps),
        }

        def numbers(suffix: str, absolute: bool = False) -> list[float]:
            values = []
            for row in action_status:
                value = row.get(f"{axis}_{suffix}")
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                values.append(abs(number) if absolute else number)
            return values
        errors = numbers("error", absolute=True)
        command_currents = numbers("command_current_ma", absolute=True)
        feedback_currents = numbers("feedback_current_ma", absolute=True)
        temperatures = numbers("temperature_c")
        status_metrics[axis] = {
            "absolute_tracking_error_deg": distribution(errors),
            "absolute_command_current_ma": distribution(command_currents),
            "absolute_feedback_current_ma": distribution(feedback_currents),
            "temperature_c": distribution(temperatures),
            "current_limited_samples": sum(
                row.get(f"{axis}_current_limited") == "true" for row in action_status
            ),
            "abnormal_protection_samples": sum(
                row.get(f"{axis}_protection") not in ("", "NORMAL")
                for row in action_status
            ),
        }
    return {
        "schema_version": 1,
        "test": {
            "action": args.action,
            "requested_repetitions": args.repetitions,
            "completed_repetitions": len(iterations),
            "loop_count_per_repetition": args.loop_count,
            "update_fps": float(config["output"]["update_fps"]),
            "ear_publish_fps": float(config["output"]["ear_publish_fps"]),
            "inter_iteration_hold_seconds": args.inter_iteration_hold_seconds,
            "success": len(iterations) == args.repetitions,
        },
        "configuration": {
            "trajectory_mode": args.trajectory_mode,
            "ear_trajectory_enabled": bool(
                config["output"].get("ear_trajectory_enabled", False)
            ),
            "agent_velocity_limit_enabled": bool(
                config["output"].get("ear_velocity_limit_enabled", False)
            ),
            "agent_acceleration_limit_enabled": bool(
                config["output"].get("ear_acceleration_limit_enabled", False)
            ),
            "agent_jerk_limit_enabled": bool(
                config["output"].get("ear_jerk_limit_enabled", False)
            ),
        },
        "iterations": iterations,
        "stream_target_count": len(target_rows),
        "status_sample_count": len(status_rows),
        "target_metrics": target_metrics,
        "status_metrics": status_metrics,
        "files": {
            "targets": "targets.csv",
            "status": "status.csv",
        },
    }


def run_plan_only(
    args: argparse.Namespace, config: dict, library: ActionLibrary, output_dir: Path
) -> int:
    """Simulate one action cycle without ROS publishing or physical hardware."""
    update_period = 1.0 / float(config["output"]["update_fps"])
    publish_period = 1.0 / float(config["output"]["ear_publish_fps"])
    playback = ProductionActionPlayback(
        library, config["output"], args.action, args.loop_count, update_period
    )
    target_rows = []
    now = 0.0
    next_publish = 0.0
    sequence = 0
    while now <= args.iteration_timeout_seconds:
        target, complete = playback.update(now)
        if complete:
            break
        if target is not None and now + update_period * 0.25 >= next_publish:
            sequence += 1
            target_rows.append(target_row(1, sequence, int(now * 1e9), int(now * 1e9), target))
            next_publish += publish_period
        now += update_period
    else:
        raise RuntimeError("计划模拟未在迭代超时内结束")
    write_csv(output_dir / "planned-targets.csv", TARGET_FIELDS, target_rows)
    plan = {
        "action": args.action,
        "loop_count": args.loop_count,
        "duration_seconds": now,
        "stream_target_count": len(target_rows),
        "phase_update_counts": dict(playback.phase_counts),
        "first_target": target_rows[0],
        "last_target": target_rows[-1],
    }
    (output_dir / "plan-summary.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0


def parse_args() -> argparse.Namespace:
    """Parse a bounded isolated action test plan."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--action", default="M2U0I1E1")
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--loop-count", type=int, default=1)
    parser.add_argument(
        "--trajectory-mode",
        choices=("config", "hermite", "linear"),
        default="config",
        help=(
            "config keeps agent.toml; hermite enables the production PCHIP/Hermite "
            "trajectory and q/v/a bridges; linear bypasses them without editing config"
        ),
    )
    parser.add_argument("--inter-iteration-hold-seconds", type=float, default=1.0)
    parser.add_argument("--iteration-timeout-seconds", type=float, default=30.0)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if not ACTION_PATTERN.fullmatch(args.action):
        parser.error("--action must be a canonical M[1-4]U[01]I[01]E[01] code")
    if not 1 <= args.repetitions <= 100:
        parser.error("--repetitions must be in 1..100")
    if not 1 <= args.loop_count <= 20:
        parser.error("--loop-count must be in 1..20")
    if not 0.2 <= args.inter_iteration_hold_seconds <= 10.0:
        parser.error("--inter-iteration-hold-seconds must be in 0.2..10")
    if not 5.0 <= args.iteration_timeout_seconds <= 120.0:
        parser.error("--iteration-timeout-seconds must be in 5..120")
    return args


def main() -> int:
    """Run the isolated production-action repetition and persist all evidence."""
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    if args.trajectory_mode != "config":
        config["output"]["ear_trajectory_enabled"] = (
            args.trajectory_mode == "hermite"
        )
    library = make_library_and_validate(config, args.action)
    if args.plan_only:
        return run_plan_only(args, config, library, output_dir)

    iterations: list[dict[str, object]] = []
    target_rows: list[dict[str, object]] = []
    sequence = 0
    exit_code = 0
    error_text = ""
    rclpy.init()
    node = IsolatedActionNode()
    try:
        wait_for_discovery(node)
        home(node)
        for iteration in range(1, args.repetitions + 1):
            sequence, result = run_iteration(
                node, library, config["output"], args.action, iteration,
                args.loop_count, sequence, target_rows,
                args.iteration_timeout_seconds,
            )
            iterations.append(result)
            print(
                f"iteration={iteration}/{args.repetitions} "
                f"duration={result['duration_seconds']:.3f}s "
                f"targets={result['stream_targets_sent']}",
                flush=True,
            )
            node.iteration = 0
            move_to_neutral(node)
            hold_until = time.monotonic() + args.inter_iteration_hold_seconds
            while time.monotonic() < hold_until:
                rclpy.spin_once(node, timeout_sec=0.05)
                reject_unsafe_status(node)
    except KeyboardInterrupt:
        error_text = "operator interrupted"
        print("测试被中断，正在回中并失能耳朵。", flush=True)
        exit_code = 130
    except Exception as error:
        error_text = str(error)
        print(f"测试失败：{error}", flush=True)
        exit_code = 1
    finally:
        try:
            node.iteration = 0
            move_to_neutral(node, timeout_seconds=5.0)
        except Exception:
            pass
        node.disable()
        status_rows = list(node.status_rows)
        node.destroy_node()
        rclpy.shutdown()

    write_csv(output_dir / "targets.csv", TARGET_FIELDS, target_rows)
    write_csv(output_dir / "status.csv", STATUS_FIELDS, status_rows)
    summary = build_summary(args, config, iterations, target_rows, status_rows)
    summary["error"] = error_text
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
