#!/usr/bin/env python3
from __future__ import annotations

import argparse
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import signal
import socket
import subprocess
import threading
from collections import deque
import time
from urllib.parse import parse_qs, urlparse
from urllib.parse import unquote
from urllib.request import Request, urlopen
import webbrowser

from closed_chain_command import task_packet


JOINT_NAMES = (
    "pitch_link", "roll_link", "yaw_link", "leftear_pitch_link",
    "leftear_roll_link", "rightear_pitch_link", "rightear_roll_link",
)
EAR_AXES = ("left_roll", "left_pitch", "right_roll", "right_pitch")
JOINT_LIMITS = {
    "pitch_link": (-0.41887902047863906, 0.41887902047863906),
    "roll_link": (-0.15707963267948966, 0.15707963267948966),
    "yaw_link": (-0.7853981633974483, 0.7853981633974483),
    "leftear_pitch_link": (-0.5235987755982988, 0.5235987755982988),
    "leftear_roll_link": (-0.3490658503988659, 0.2617993877991494),
    "rightear_pitch_link": (-0.5235987755982988, 0.5235987755982988),
    "rightear_roll_link": (-0.3490658503988659, 0.2617993877991494),
}
TOPICS = {
    "body": "/body_control/target",
    "ears": "/ear_servo/target",
    "display": "/esp32/display_command",
    "speaker": "/esp32/speaker_command",
}
EAR_STATUS_TOPIC = "/ear_servo/status"
TOUCH_INPUT_TOPIC = "/bangboo/simulation/physical_input"
SIMULATION_TRAJECTORY_TOPIC = "/bangboo/simulation/animation_trajectory"
ISAAC_LINK_POSES_TOPIC = "/bangboo/isaac/link_poses"
ISAAC_JOINT_STATES_TOPIC = "/bangboo/isaac/joint_states"
ISAAC_TASK_COMMAND_HOST = "127.0.0.1"
COMPLETE_ROBOT_VISUAL_ROOT = (
    Path(__file__).resolve().parents[2]
    / "complete_robot_usd_mjcf_portable" / "assets" / "visual_meshes"
)
TOUCH_AREAS = (
    "cheek_left", "cheek_right", "head_top", "head_back_left", "head_back_right",
    "belly", "butt_left", "butt_right", "hand_left", "hand_right",
)
FORCE_TOUCH_AREAS = {"belly"}
TOUCH_HEARTBEAT_TTL_SECONDS = 0.45
ROS_CHANNEL_FRESH_SECONDS = 1.5
ROS_WATCHDOG_STALE_SECONDS = 3.0
ROS_WATCHDOG_RESTART_COOLDOWN_SECONDS = 5.0
ROS_WATCHDOG_CHECK_INTERVAL_SECONDS = 0.5
AGENT_API_FRESH_SECONDS = 1.5
AGENT_OUTPUT_POLL_SECONDS = 1.0 / 30.0
MAX_LOTTIE_BYTES = 2_000_000
MAX_EXPRESSION_RASTER_BYTES = 1_000_000
EXPRESSION_RASTER_SIZE = (640, 262)
SHARED_LOTTIE_DIRECTORY = "邦布面部表情Lottie动画"


def clamp(value: float, limits: tuple[float, float]) -> float:
    return min(max(float(value), limits[0]), limits[1])


def parse_isaac_link_poses(payload: str) -> dict[str, dict[str, list[float]]]:
    """Validate the resolved body transforms emitted by the Isaac bridge."""
    value = json.loads(payload)
    links = value.get("links") if isinstance(value, dict) else None
    if not isinstance(links, dict):
        raise ValueError("Isaac status message requires a links object")
    parsed: dict[str, dict[str, list[float]]] = {}
    for name, pose in links.items():
        if not isinstance(name, str) or not isinstance(pose, dict):
            raise ValueError("Isaac link pose has an invalid link entry")
        position, quaternion = pose.get("p"), pose.get("q")
        if not (isinstance(position, list) and len(position) == 3
                and isinstance(quaternion, list) and len(quaternion) == 4):
            raise ValueError(f"Isaac link {name!r} must contain p[3] and q[4]")
        numbers = [float(item) for item in (*position, *quaternion)]
        if not all(math.isfinite(item) for item in numbers):
            raise ValueError(f"Isaac link {name!r} contains a non-finite transform")
        length = math.sqrt(sum(item * item for item in numbers[3:]))
        if length < 1e-8:
            raise ValueError(f"Isaac link {name!r} has a zero quaternion")
        parsed[name] = {"p": numbers[:3], "q": [item / length for item in numbers[3:]]}
    return parsed


def parse_numbers(payload: str, count: int) -> list[float]:
    normalized = payload.replace(",", " ").split()
    if normalized and normalized[0] in {"target", "body_target", "servo_target"}:
        normalized = normalized[1:]
    if len(normalized) < count:
        raise ValueError(f"expected at least {count} numbers, received {len(normalized)}")
    values = [float(value) for value in normalized[:count]]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("target contains a non-finite number")
    return values


def body_to_model(payload: str) -> tuple[dict, dict]:
    yaw, roll, pitch = parse_numbers(payload, 3)
    physical = {"yaw": yaw, "roll": roll, "pitch": pitch}
    model = {
        "pitch_link": clamp(-pitch, JOINT_LIMITS["pitch_link"]),
        "roll_link": clamp(-roll, JOINT_LIMITS["roll_link"]),
        "yaw_link": clamp(-yaw, JOINT_LIMITS["yaw_link"]),
    }
    return physical, model


def ears_to_model(payload: str) -> tuple[dict, dict, float | None]:
    values = parse_numbers(payload, 4)
    left_roll, left_pitch, right_roll, right_pitch = values
    tokens = payload.replace(",", " ").split()
    if tokens and tokens[0] in {"target", "servo_target"}:
        tokens = tokens[1:]
    transition = float(tokens[4]) if len(tokens) > 4 else None
    physical = {
        "left_roll": left_roll, "left_pitch": left_pitch,
        "right_roll": right_roll, "right_pitch": right_pitch,
    }
    model = {
        "leftear_pitch_link": clamp(-math.radians(left_pitch), JOINT_LIMITS["leftear_pitch_link"]),
        "leftear_roll_link": clamp(math.radians(left_roll), JOINT_LIMITS["leftear_roll_link"]),
        "rightear_pitch_link": clamp(math.radians(right_pitch), JOINT_LIMITS["rightear_pitch_link"]),
        "rightear_roll_link": clamp(math.radians(right_roll), JOINT_LIMITS["rightear_roll_link"]),
    }
    return physical, model, transition


def parse_ear_target(payload: str) -> tuple[dict, dict, float | None, dict]:
    tokens = payload.replace(",", " ").split()
    if not tokens or tokens[0] != "stream":
        physical, model, transition = ears_to_model(payload)
        return physical, model, transition, {
            "source_sequence": None,
            "source_timestamp_ns": None,
            "action": None,
            "phase": None,
            "frame": None,
            "velocities_degree_s": {axis: 0.0 for axis in EAR_AXES},
            "accelerations_degree_s2": {axis: 0.0 for axis in EAR_AXES},
            "raw_angles_degree": dict(physical),
        }
    if len(tokens) not in {14, 18, 22}:
        raise ValueError(
            "stream target must contain q/v and optional four accelerations and raw positions"
        )
    source_sequence = int(tokens[1])
    source_timestamp_ns = int(tokens[2])
    action, phase, frame = tokens[3], tokens[4], int(tokens[5])
    positions = [float(value) for value in tokens[6:10]]
    velocities = [float(value) for value in tokens[10:14]]
    accelerations = ([float(value) for value in tokens[14:18]]
                     if len(tokens) >= 18 else [0.0] * 4)
    raw_positions = ([float(value) for value in tokens[18:22]]
                     if len(tokens) == 22 else list(positions))
    if not all(math.isfinite(value) for value in
               (*positions, *velocities, *accelerations, *raw_positions)):
        raise ValueError("stream target contains a non-finite number")
    physical, model, _ = ears_to_model(" ".join(map(str, positions)))
    return physical, model, None, {
        "source_sequence": source_sequence,
        "source_timestamp_ns": source_timestamp_ns,
        "action": action,
        "phase": phase,
        "frame": frame,
        "velocities_degree_s": dict(zip(EAR_AXES, velocities)),
        "accelerations_degree_s2": dict(zip(EAR_AXES, accelerations)),
        "raw_angles_degree": dict(zip(EAR_AXES, raw_positions)),
    }


def parse_ear_status(payload: str) -> dict:
    """Parse the ear controller's key=value status without depending on log text."""
    values = {}
    for token in payload.split():
        key, separator, value = token.partition("=")
        if separator and key:
            values[key] = value

    def finite(name: str) -> float | None:
        raw = values.get(name)
        if raw is None:
            return None
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"{name} is not finite")
        return value

    positions = {axis: finite(f"{axis}_position") for axis in EAR_AXES}
    servo_targets = {axis: finite(f"{axis}_target") for axis in EAR_AXES}
    if not any(value is not None for value in positions.values()):
        raise ValueError("status contains no servo positions")
    return {
        "mode": values.get("mode"),
        "armed": values.get("armed") == "true",
        "fault_latched": values.get("fault_latched") == "true",
        "startup_home_complete": values.get("startup_home_complete") == "true",
        "positions_degree": positions,
        "servo_targets_degree": servo_targets,
        "currents_raw": {axis: finite(f"{axis}_current") for axis in EAR_AXES},
        "target_velocities_degree_s": {
            axis: finite(f"{axis}_target_velocity") for axis in EAR_AXES
        },
        "target_accelerations_degree_s2": {
            axis: finite(f"{axis}_target_acceleration") for axis in EAR_AXES
        },
        "steady_timestamp_ns": int(values["steady_timestamp_ns"])
        if values.get("steady_timestamp_ns") else None,
        "source_timestamp_ns": int(values["source_timestamp_ns"])
        if values.get("source_timestamp_ns") else None,
        "stream_sequence": int(values["stream_sequence"])
        if values.get("stream_sequence") else None,
        "action": values.get("action"),
        "phase": values.get("phase"),
        "frame": int(values["frame"]) if values.get("frame") else None,
    }


def resolve_asset(root: Path | tuple[Path, ...], candidate: str, suffix: str) -> Path:
    path = Path(candidate).expanduser().resolve(strict=True)
    roots = (root,) if isinstance(root, Path) else root
    if not any(path.is_relative_to(allowed_root.resolve()) for allowed_root in roots):
        raise ValueError("asset path is outside the configured asset roots")
    if not path.is_file() or path.suffix.lower() != suffix:
        raise ValueError(f"asset must be an existing {suffix} file")
    return path


def load_lottie_metadata(path: Path) -> dict:
    if path.stat().st_size > MAX_LOTTIE_BYTES:
        raise ValueError(f"Lottie JSON exceeds {MAX_LOTTIE_BYTES} bytes")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid Lottie JSON: {error}") from error
    if not isinstance(value, dict):
        raise ValueError("Lottie JSON root must be an object")
    if not isinstance(value.get("layers"), list) or not value["layers"]:
        raise ValueError("Lottie JSON must contain at least one layer")
    if not isinstance(value.get("assets", []), list):
        raise ValueError("Lottie assets must be an array")
    if any(isinstance(asset, dict) and (asset.get("p") or asset.get("u"))
           for asset in value.get("assets", [])):
        raise ValueError("Lottie JSON must be self-contained without external assets")

    numbers = {}
    for name in ("fr", "ip", "op", "w", "h"):
        raw = value.get(name)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
            raise ValueError(f"Lottie field {name!r} must be a finite number")
        numbers[name] = float(raw)
    if numbers["fr"] <= 0 or numbers["fr"] > 240:
        raise ValueError("Lottie frame rate must be between 0 and 240")
    if not numbers["ip"].is_integer() or not numbers["op"].is_integer():
        raise ValueError("Lottie in/out points must be integer frames")
    if numbers["op"] <= numbers["ip"]:
        raise ValueError("Lottie out point must be greater than its in point")
    if numbers["w"] <= 0 or numbers["h"] <= 0 or numbers["w"] > 8192 or numbers["h"] > 8192:
        raise ValueError("Lottie dimensions must be between 1 and 8192 pixels")
    frame_count = int(numbers["op"] - numbers["ip"])
    if frame_count > 100_000:
        raise ValueError("Lottie animation exceeds 100000 frames")
    return {
        "source_fps": numbers["fr"],
        "in_point": int(numbers["ip"]),
        "out_point": int(numbers["op"]),
        "frame_count": frame_count,
        "width": int(numbers["w"]),
        "height": int(numbers["h"]),
    }


class HostAudioPlayer:
    def __init__(self, enabled: bool, device: str | None = None):
        self.enabled = enabled
        self.device = device
        self.process: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
        self.pending: deque[Path] = deque()
        self.error: str | None = None
        self.worker = threading.Thread(
            target=self._playback_loop, name="host-audio-player", daemon=True)
        self.worker.start()

    def play(self, path: Path) -> None:
        with self.condition:
            if not self.enabled:
                return
            # A speaker command is latest-wins. Never accumulate stale prompts.
            self.pending.clear()
            self._stop_locked()
            self.pending.append(path)
            self.condition.notify()

    def stop(self) -> None:
        with self.condition:
            self.pending.clear()
            self._stop_locked()

    def _command(self, path: Path) -> list[str]:
        command = ["gst-play-1.0", "--no-interactive", "--quiet"]
        if self.device:
            command.extend(["--audiosink", f"alsasink device={self.device}"])
        command.append(str(path))
        return command

    def _playback_loop(self) -> None:
        while True:
            with self.condition:
                while not self.pending:
                    self.condition.wait()
                path = self.pending.popleft()
                try:
                    self.process = subprocess.Popen(
                        self._command(path), stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    process = self.process
                    self.error = None
                except OSError as error:
                    self.error = f"{type(error).__name__}: {error}"
                    self.process = None
                    continue
            process.wait()
            with self.condition:
                if self.process is process:
                    self.process = None

    def _stop_locked(self) -> None:
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                self.process.kill(); self.process.wait(timeout=0.5)
        self.process = None


class SimulationState:
    def __init__(self, action_root: Path, audio: HostAudioPlayer):
        self.action_root = action_root.resolve()
        self.shared_lottie_root = (
            self.action_root.parent / SHARED_LOTTIE_DIRECTORY
        ).resolve()
        self.lottie_roots = (self.action_root, self.shared_lottie_root)
        self.audio_player = audio
        self.lock = threading.Lock()
        self.joints = {name: 0.0 for name in JOINT_NAMES}
        self.body_physical = {"yaw": 0.0, "roll": 0.0, "pitch": 0.0}
        self.ears_physical = {name: 0.0 for name in
                              ("left_roll", "left_pitch", "right_roll", "right_pitch")}
        self.ear_transition_seconds = None
        self.ear_target_history = deque(maxlen=12000)
        self.ear_status_history = deque(maxlen=12000)
        self.ear_target_history_sequence = 0
        self.ear_status_history_sequence = 0
        self.ear_feedback = {
            "received": False, "count": 0, "monotonic_at": None,
            "received_at": None, "payload": None, "error": None,
            "positions_degree": {}, "servo_targets_degree": {}, "currents_raw": {},
        }
        self.channels = {name: {"received": False, "count": 0, "monotonic_at": None,
                                "payload": None, "error": None} for name in TOPICS}
        self.expression_path: Path | None = None
        self.expression_type: str | None = None
        self.expression_frame: int | None = None
        self.expression_metadata: dict | None = None
        self.expression_asset_version = 0
        self.expression_frame_sequence = 0
        self.expression_raster: bytes | None = None
        self.expression_raster_content_type: str | None = None
        self.expression_raster_key: str | None = None
        self.expression_raster_sequence = 0
        self.expression_raster_received_at: float | None = None
        self.audio_path: Path | None = None
        self.audio_version = 0
        self.agent_perception: dict | None = None
        self.agent_decision: dict | None = None
        self.agent_output: dict | None = None
        self.agent_api_error: str | None = "waiting for Agent API"
        self.agent_api_updated_at: float | None = None
        self.agent_hardware_output_since: float | None = None
        self.ros_receiver_restart_count = 0
        self.ros_receiver_last_restart_at: float | None = None
        self.ros_receiver_last_restart_reason: str | None = None
        self.isaac_link_poses: dict[str, dict[str, list[float]]] = {}
        self.isaac_joint_positions: dict[str, float] = {}
        self.isaac_joint_velocities: dict[str, float] = {}
        self.isaac_received_at: float | None = None
        self.isaac_error: str | None = None
        self.isaac_controller: dict = {}
        self.isaac_task_context: dict = {}
        self.isaac_task_sent_at: float | None = None
        self.isaac_task_sequence = 0
        self.isaac_neutral_override = False
        self.simulation_trajectory: dict | None = None
        self.simulation_trajectory_received_at: float | None = None
        self.touch_active = False
        self.touch_area = "none"
        self.touch_force = 0.0
        self.touch_started_at: float | None = None
        self.touch_heartbeat_at: float | None = None
        self.touch_sequence = 0

    def update_touch_input(self, value: dict, now: float | None = None) -> None:
        if not isinstance(value, dict) or not isinstance(value.get("active"), bool):
            raise ValueError("active must be a boolean")
        now = time.monotonic() if now is None else now
        active = value["active"]
        area = value.get("area", "none")
        if active and area not in TOUCH_AREAS:
            raise ValueError(f"area must be one of {TOUCH_AREAS}")
        force = float(value.get("force", 0.0))
        if not math.isfinite(force) or force < 0.0 or force > 1.0:
            raise ValueError("force must be between 0 and 1")
        if active and area not in FORCE_TOUCH_AREAS and force:
            raise ValueError("force is unsupported for this touch area")
        with self.lock:
            if active:
                if not self.touch_active or self.touch_area != area:
                    self.touch_started_at = now
                self.touch_active = True
                self.touch_area = area
                self.touch_force = force if area in FORCE_TOUCH_AREAS else 0.0
                self.touch_heartbeat_at = now
            else:
                self.touch_active = False
                self.touch_area = "none"
                self.touch_force = 0.0
                self.touch_started_at = None
                self.touch_heartbeat_at = now

    def _expire_touch_locked(self, now: float) -> None:
        if (self.touch_active and self.touch_heartbeat_at is not None
                and now - self.touch_heartbeat_at > TOUCH_HEARTBEAT_TTL_SECONDS):
            self.touch_active = False
            self.touch_area = "none"
            self.touch_force = 0.0
            self.touch_started_at = None

    def _touch_value_locked(self, now: float) -> dict:
        self._expire_touch_locked(now)
        duration_ms = (int(max(0.0, now - self.touch_started_at) * 1000)
                       if self.touch_active and self.touch_started_at is not None else 0)
        heartbeat_age = (None if self.touch_heartbeat_at is None
                         else round(max(0.0, now - self.touch_heartbeat_at), 3))
        return {
            "active": self.touch_active,
            "area": self.touch_area,
            "type": "stroke" if self.touch_active else "none",
            "duration_ms": duration_ms,
            "force": self.touch_force if self.touch_active else 0.0,
            "force_supported": self.touch_active and self.touch_area in FORCE_TOUCH_AREAS,
            "imu": [0.0] * 6,
            "heartbeat_age_seconds": heartbeat_age,
            "topic": TOUCH_INPUT_TOPIC,
        }

    def physical_input_payload(self, now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        with self.lock:
            value = self._touch_value_locked(now)
            self.touch_sequence += 1
            return {
                "schema_version": 1,
                "source": "web_simulation",
                "sequence": self.touch_sequence,
                "touch": {
                    "detected": value["active"], "type": value["type"],
                    "area": value["area"], "duration_ms": value["duration_ms"],
                    "force": value["force"],
                },
                "imu": list(value["imu"]),
            }

    def _channel(self, name: str, payload: str, error: str | None = None) -> None:
        channel = self.channels[name]
        channel.update({"received": error is None, "count": channel["count"] + 1,
                        "monotonic_at": time.monotonic(), "payload": payload, "error": error})

    def update_body(self, payload: str) -> None:
        try:
            physical, model = body_to_model(payload)
            with self.lock:
                self.body_physical = physical; self.joints.update(model); self._channel("body", payload)
        except Exception as error:
            with self.lock:
                self._channel("body", payload, f"{type(error).__name__}: {error}")

    def update_ears(self, payload: str) -> None:
        try:
            physical, model, transition, metadata = parse_ear_target(payload)
            steady_timestamp_ns = time.monotonic_ns()
            with self.lock:
                self.ears_physical = physical; self.joints.update(model)
                self.ear_transition_seconds = transition; self._channel("ears", payload)
                self.ear_target_history_sequence += 1
                self.ear_target_history.append({
                    "sequence": self.ear_target_history_sequence,
                    "steady_timestamp_ns": steady_timestamp_ns,
                    "source_timestamp_ns": metadata["source_timestamp_ns"],
                    "source_sequence": metadata["source_sequence"],
                    "angles_degree": dict(physical),
                    "velocities_degree_s": metadata["velocities_degree_s"],
                    "accelerations_degree_s2": metadata["accelerations_degree_s2"],
                    "raw_angles_degree": metadata["raw_angles_degree"],
                    "action": metadata["action"],
                    "phase": metadata["phase"],
                    "frame": metadata["frame"],
                })
                self.isaac_task_context = {
                    "action": metadata["action"],
                    "phase": metadata["phase"],
                    "frame": metadata["frame"],
                    "source_sequence": metadata["source_sequence"],
                }
        except Exception as error:
            with self.lock:
                self._channel("ears", payload, f"{type(error).__name__}: {error}")

    def update_ear_status(self, payload: str) -> None:
        try:
            status = parse_ear_status(payload)
            received_ns = time.monotonic_ns()
            with self.lock:
                self.ear_feedback.update(status)
                self.ear_feedback.update({
                    "received": True,
                    "count": self.ear_feedback["count"] + 1,
                    "monotonic_at": time.monotonic(),
                    "received_at": time.time(),
                    "payload": payload,
                    "error": None,
                })
                self.ear_status_history_sequence += 1
                self.ear_status_history.append({
                    "sequence": self.ear_status_history_sequence,
                    "steady_timestamp_ns": status.get("steady_timestamp_ns") or received_ns,
                    "source_timestamp_ns": status.get("source_timestamp_ns"),
                    "stream_sequence": status.get("stream_sequence"),
                    "angles_degree": dict(status["positions_degree"]),
                    "target_angles_degree": dict(status["servo_targets_degree"]),
                    "target_velocities_degree_s": dict(
                        status["target_velocities_degree_s"]
                    ),
                    "target_accelerations_degree_s2": dict(
                        status["target_accelerations_degree_s2"]
                    ),
                    "action": status.get("action"),
                    "phase": status.get("phase"),
                    "frame": status.get("frame"),
                })
        except Exception as error:
            with self.lock:
                self.ear_feedback.update({
                    "count": self.ear_feedback["count"] + 1,
                    "monotonic_at": time.monotonic(),
                    "received_at": time.time(),
                    "payload": payload,
                    "error": f"{type(error).__name__}: {error}",
                })

    def update_isaac_link_poses(self, payload: str) -> None:
        try:
            poses = parse_isaac_link_poses(payload)
            value = json.loads(payload)
            controller = value.get("controller", {}) if isinstance(value, dict) else {}
            if not isinstance(controller, dict):
                raise ValueError("Isaac controller status must be an object")
            with self.lock:
                self.isaac_link_poses = poses
                self.isaac_controller = controller
                self.isaac_received_at = time.monotonic()
                self.isaac_error = controller.get("error")
        except Exception as error:
            with self.lock:
                self.isaac_error = f"{type(error).__name__}: {error}"

    def update_isaac_joint_state(self, names, positions, velocities=()) -> None:
        if len(names) != len(positions):
            raise ValueError("Isaac JointState name and position lengths differ")
        joints, speeds = {}, {}
        for index, (name, position) in enumerate(zip(names, positions)):
            if not isinstance(name, str) or not name or name in joints:
                raise ValueError("Isaac JointState contains an invalid or duplicate joint name")
            value = float(position)
            if not math.isfinite(value):
                raise ValueError(f"Isaac JointState {name!r} is non-finite")
            joints[name] = value
            if index < len(velocities) and math.isfinite(float(velocities[index])):
                speeds[name] = float(velocities[index])
        with self.lock:
            self.isaac_joint_positions = joints
            self.isaac_joint_velocities = speeds

    def update_simulation_trajectory(
        self, names, positions, velocities, accelerations, now: float | None = None
    ) -> None:
        now = time.monotonic() if now is None else float(now)
        if len(names) != len(JOINT_NAMES) or set(names) != set(JOINT_NAMES):
            raise ValueError("simulation trajectory must contain exactly seven known joints")
        index = {name: offset for offset, name in enumerate(names)}

        def ordered(values, label):
            if len(values) != len(JOINT_NAMES):
                raise ValueError(f"simulation trajectory {label} must contain seven values")
            result = {name: float(values[index[name]]) for name in JOINT_NAMES}
            if not all(math.isfinite(value) for value in result.values()):
                raise ValueError(f"simulation trajectory {label} must be finite")
            return result

        trajectory = {
            "positions": ordered(positions, "positions"),
            "velocities": ordered(velocities, "velocities"),
            "accelerations": ordered(accelerations, "accelerations"),
        }
        with self.lock:
            self.simulation_trajectory = trajectory
            self.simulation_trajectory_received_at = now

    def set_isaac_neutral_override(self, active: bool) -> None:
        if not isinstance(active, bool):
            raise ValueError("active must be a boolean")
        with self.lock:
            self.isaac_neutral_override = active

    def isaac_task_packet(self, now: float | None = None) -> bytes:
        """Return the latest animation pose as a complete closed-chain task command."""
        now = time.monotonic() if now is None else now
        with self.lock:
            joints = dict(self.joints)
            velocities = accelerations = None
            source_monotonic = None
            source = "ros2_physical_output"
            body_at = self.channels["body"]["monotonic_at"]
            ears_at = self.channels["ears"]["monotonic_at"]
            ros_fresh = (
                body_at is not None and ears_at is not None
                and now - body_at < ROS_CHANNEL_FRESH_SECONDS
                and now - ears_at < ROS_CHANNEL_FRESH_SECONDS
            )
            simulation_fresh = (
                self.simulation_trajectory is not None
                and self.simulation_trajectory_received_at is not None
                and now - self.simulation_trajectory_received_at < ROS_CHANNEL_FRESH_SECONDS
            )
            if self.isaac_neutral_override:
                joints = {name: 0.0 for name in JOINT_NAMES}
                velocities = {name: 0.0 for name in JOINT_NAMES}
                accelerations = {name: 0.0 for name in JOINT_NAMES}
                source_monotonic = now
                source = "calibration_neutral"
            elif simulation_fresh:
                joints = dict(self.simulation_trajectory["positions"])
                velocities = dict(self.simulation_trajectory["velocities"])
                accelerations = dict(self.simulation_trajectory["accelerations"])
                source_monotonic = self.simulation_trajectory_received_at
                source = "simulation_trajectory"
            elif not ros_fresh:
                fallback = self._agent_fallback_targets_locked(now)
                if fallback is not None:
                    joints = dict(zip(JOINT_NAMES, fallback, strict=True))
                source = "agent_api_fallback"
            context = dict(self.isaac_task_context)
            if source == "simulation_trajectory" and self.agent_output:
                context.update({
                    "action": self.agent_output.get("active_action"),
                    "phase": self.agent_output.get("phase"),
                    "frame": self.agent_output.get("frame"),
                })
            self.isaac_task_sequence += 1
            return task_packet(
                joints,
                self.isaac_task_sequence,
                {**context, "target_source": source},
                velocities=velocities,
                accelerations=accelerations,
                source_monotonic=source_monotonic,
                source=source,
            )

    def mark_isaac_task_sent(self) -> None:
        with self.lock:
            self.isaac_task_sent_at = time.monotonic()

    def ear_history(self, since_target: int = 0, since_status: int = 0) -> dict:
        with self.lock:
            targets = [
                dict(item) for item in self.ear_target_history
                if item["sequence"] > since_target
            ]
            statuses = [
                dict(item) for item in self.ear_status_history
                if item["sequence"] > since_status
            ]
            oldest_target = (
                self.ear_target_history[0]["sequence"]
                if self.ear_target_history else self.ear_target_history_sequence + 1
            )
            oldest_status = (
                self.ear_status_history[0]["sequence"]
                if self.ear_status_history else self.ear_status_history_sequence + 1
            )
            return {
                "schema_version": 1,
                "targets": targets,
                "statuses": statuses,
                "latest_target_sequence": self.ear_target_history_sequence,
                "latest_status_sequence": self.ear_status_history_sequence,
                "target_history_truncated": since_target > 0 and since_target < oldest_target - 1,
                "status_history_truncated": since_status > 0 and since_status < oldest_status - 1,
            }

    def update_display(self, payload: str) -> None:
        try:
            command, _, argument = payload.strip().partition(" ")
            command = command.lower()
            metadata = None
            frame = None
            if command == "clear" and not argument:
                path = None
                expression_type = None
            elif command == "image" and argument:
                path = resolve_asset(self.action_root, argument, ".png")
                expression_type = "image"
            elif command == "lottie" and argument:
                candidate, separator, frame_text = argument.rpartition(" ")
                if not separator or not candidate:
                    raise ValueError("expected 'lottie <json> <frame>'")
                try:
                    frame = int(frame_text)
                except ValueError as error:
                    raise ValueError("Lottie frame must be an integer") from error
                path = resolve_asset(self.lottie_roots, candidate, ".json")
                expression_type = "lottie"
                with self.lock:
                    if self.expression_type == "lottie" and self.expression_path == path:
                        metadata = self.expression_metadata
                metadata = metadata or load_lottie_metadata(path)
                if frame < metadata["in_point"] or frame >= metadata["out_point"]:
                    raise ValueError(
                        "Lottie absolute frame must be between "
                        f"{metadata['in_point']} and {metadata['out_point'] - 1}")
            else:
                raise ValueError("expected 'image <png>', 'lottie <json> <frame>', or 'clear'")
            with self.lock:
                asset_changed = (self.expression_path != path
                                 or self.expression_type != expression_type)
                self.expression_path = path
                self.expression_type = expression_type
                self.expression_frame = frame
                self.expression_metadata = metadata
                if asset_changed:
                    self.expression_asset_version += 1
                self.expression_frame_sequence += 1
                self._channel("display", payload)
        except Exception as error:
            with self.lock:
                self._channel("display", payload, f"{type(error).__name__}: {error}")

    def update_expression_raster(
        self, payload: bytes, content_type: str, key: str | None,
        *, now: float | None = None,
    ) -> int:
        """Cache one browser-rasterized 640x262 expression frame for Isaac."""
        if content_type.partition(";")[0].strip().lower() != "image/png":
            raise ValueError("expression raster must be image/png")
        if not payload or len(payload) > MAX_EXPRESSION_RASTER_BYTES:
            raise ValueError(
                f"expression raster must contain 1-{MAX_EXPRESSION_RASTER_BYTES} bytes"
            )
        if (len(payload) < 29 or payload[:8] != b"\x89PNG\r\n\x1a\n"
                or payload[12:16] != b"IHDR"):
            raise ValueError("expression raster must contain a PNG IHDR")
        width = int.from_bytes(payload[16:20], "big")
        height = int.from_bytes(payload[20:24], "big")
        if (width, height) != EXPRESSION_RASTER_SIZE:
            raise ValueError(
                f"expression raster must be {EXPRESSION_RASTER_SIZE[0]}x"
                f"{EXPRESSION_RASTER_SIZE[1]}, received {width}x{height}"
            )
        if key is not None and (not isinstance(key, str) or len(key) > 256):
            raise ValueError("expression raster key must contain at most 256 characters")
        with self.lock:
            self.expression_raster = bytes(payload)
            self.expression_raster_content_type = "image/png"
            self.expression_raster_key = key
            self.expression_raster_sequence += 1
            self.expression_raster_received_at = (
                time.monotonic() if now is None else float(now)
            )
            return self.expression_raster_sequence

    def update_speaker(self, payload: str) -> None:
        try:
            command, _, argument = payload.strip().partition(" ")
            if command.lower() == "stop":
                path = None; self.audio_player.stop()
            elif command.lower() == "play" and argument:
                path = resolve_asset(self.action_root, argument, ".mp3")
                self.audio_player.play(path)
            else:
                raise ValueError("expected 'play <mp3>' or 'stop'")
            with self.lock:
                self.audio_path = path; self.audio_version += 1
                self._channel("speaker", payload)
        except Exception as error:
            with self.lock:
                self._channel("speaker", payload, f"{type(error).__name__}: {error}")

    def update_agent(self, perception: dict | None, decision: dict | None,
                     output: dict | None, error: str | None,
                     now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        with self.lock:
            if perception is not None: self.agent_perception = perception
            if decision is not None: self.agent_decision = decision
            if output is not None:
                self.agent_output = output
                self.agent_api_updated_at = now
                if output.get("hardware_enabled"):
                    if self.agent_hardware_output_since is None:
                        self.agent_hardware_output_since = now
                else:
                    self.agent_hardware_output_since = None
            self.agent_api_error = error

    def ros_recovery_needed(self, now: float | None = None,
                            stale_seconds: float = ROS_WATCHDOG_STALE_SECONDS) -> bool:
        now = time.monotonic() if now is None else now
        with self.lock:
            if (
                self.simulation_trajectory_received_at is not None
                and now - self.simulation_trajectory_received_at < stale_seconds
            ):
                return False
            if (
                self.agent_api_error is not None
                or self.agent_api_updated_at is None
                or now - self.agent_api_updated_at > AGENT_API_FRESH_SECONDS
                or not self.agent_output
                or not self.agent_output.get("hardware_enabled")
                or self.agent_hardware_output_since is None
            ):
                return False
            for name in ("body", "ears"):
                received_at = self.channels[name]["monotonic_at"]
                reference = (
                    self.agent_hardware_output_since
                    if received_at is None else received_at
                )
                if now - reference > stale_seconds:
                    return True
            return False

    def record_ros_receiver_restart(self, reason: str,
                                    now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        with self.lock:
            self.ros_receiver_restart_count += 1
            self.ros_receiver_last_restart_at = now
            self.ros_receiver_last_restart_reason = reason

    def _agent_fallback_targets_locked(self, now: float) -> list[float] | None:
        if (
            self.agent_api_error is not None
            or self.agent_api_updated_at is None
            or now - self.agent_api_updated_at > AGENT_API_FRESH_SECONDS
            or not self.agent_output
        ):
            return None
        raw = (self.agent_output.get("targets") or {}).get("raw_joints_rad")
        if not isinstance(raw, dict):
            return None
        try:
            values = [float(raw[name]) for name in JOINT_NAMES]
        except (KeyError, TypeError, ValueError):
            return None
        if not all(math.isfinite(value) for value in values):
            return None
        return [
            clamp(value, JOINT_LIMITS[name])
            for name, value in zip(JOINT_NAMES, values)
        ]

    def snapshot(self, now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        with self.lock:
            touch_input = self._touch_value_locked(now)
            channels = {}
            for name, value in self.channels.items():
                item = dict(value)
                item["topic"] = TOPICS[name]
                item["age_seconds"] = (None if value["monotonic_at"] is None
                                       else round(max(0.0, now - value["monotonic_at"]), 3))
                item["fresh"] = (
                    item["age_seconds"] is not None
                    and item["age_seconds"] < ROS_CHANNEL_FRESH_SECONDS
                )
                channels[name] = item
            targets = [self.joints[name] for name in JOINT_NAMES]
            target_source = "ros2"
            simulation_fresh = (
                self.simulation_trajectory is not None
                and self.simulation_trajectory_received_at is not None
                and now - self.simulation_trajectory_received_at < ROS_CHANNEL_FRESH_SECONDS
            )
            if self.isaac_neutral_override:
                targets = [0.0] * len(JOINT_NAMES)
                target_source = "calibration_neutral"
            elif simulation_fresh:
                targets = [
                    self.simulation_trajectory["positions"][name]
                    for name in JOINT_NAMES
                ]
                target_source = "simulation_trajectory"
            elif not (channels["body"]["fresh"] and channels["ears"]["fresh"]):
                fallback = self._agent_fallback_targets_locked(now)
                if fallback is not None:
                    targets = fallback
                    target_source = "agent_api_fallback"
            ear_feedback = dict(self.ear_feedback)
            ear_feedback["positions_degree"] = dict(
                self.ear_feedback["positions_degree"])
            ear_feedback["servo_targets_degree"] = dict(
                self.ear_feedback["servo_targets_degree"])
            ear_feedback["currents_raw"] = dict(self.ear_feedback["currents_raw"])
            ear_feedback["topic"] = EAR_STATUS_TOPIC
            ear_feedback["age_seconds"] = (
                None if self.ear_feedback["monotonic_at"] is None
                else round(max(0.0, now - self.ear_feedback["monotonic_at"]), 3)
            )
            ear_feedback["fresh"] = (
                ear_feedback["age_seconds"] is not None
                and ear_feedback["age_seconds"] < ROS_CHANNEL_FRESH_SECONDS
            )
            return {
                "schema_version": 2, "updated_at": time.time(),
                "joint_names": list(JOINT_NAMES),
                "targets": targets,
                "target_source": target_source,
                "physical_inputs": {"body_rad": dict(self.body_physical),
                                    "ears_degree": dict(self.ears_physical),
                                    "ear_transition_seconds": self.ear_transition_seconds},
                "ear_feedback": ear_feedback,
                "touch_input": touch_input,
                "channels": channels,
                "expression": {
                    "active": self.expression_path is not None,
                    "type": self.expression_type,
                    "name": self.expression_path.name if self.expression_path else None,
                    "version": self.expression_asset_version,
                    "asset_version": self.expression_asset_version,
                    "frame_sequence": self.expression_frame_sequence,
                    "frame": self.expression_frame,
                    **(self.expression_metadata or {}),
                    "url": (f"/api/expression?v={self.expression_asset_version}"
                            if self.expression_path else None),
                    "raster_sequence": self.expression_raster_sequence,
                    "raster_key": self.expression_raster_key,
                    "raster_age_seconds": (
                        None if self.expression_raster_received_at is None
                        else round(max(0.0, now - self.expression_raster_received_at), 3)
                    ),
                    "raster_url": (
                        "/api/expression-frame" if self.expression_raster is not None else None
                    ),
                },
                "audio": {"active": self.audio_path is not None,
                          "name": self.audio_path.name if self.audio_path else None,
                          "version": self.audio_version,
                          "url": f"/api/audio?v={self.audio_version}" if self.audio_path else None,
                          "host_playback": self.audio_player.enabled,
                          "error": self.audio_player.error},
                "agent": {"perception": self.agent_perception, "decision": self.agent_decision,
                          "output": self.agent_output, "error": self.agent_api_error},
                "robot_state": {
                    "source": "isaac_sim",
                    "link_poses": dict(self.isaac_link_poses),
                    "joint_positions": dict(self.isaac_joint_positions),
                    "joint_velocities": dict(self.isaac_joint_velocities),
                    "age_seconds": (None if self.isaac_received_at is None else round(
                        max(0.0, now - self.isaac_received_at), 3)),
                    "fresh": (self.isaac_received_at is not None
                              and now - self.isaac_received_at < ROS_CHANNEL_FRESH_SECONDS),
                    "error": self.isaac_error,
                    "controller": dict(self.isaac_controller),
                    "task_command": {
                        "sequence": self.isaac_task_sequence,
                        "neutral_override": self.isaac_neutral_override,
                        "age_seconds": (None if self.isaac_task_sent_at is None else round(
                            max(0.0, now - self.isaac_task_sent_at), 3)),
                        "context": dict(self.isaac_task_context),
                    },
                },
                "ros_receiver": {
                    "restart_count": self.ros_receiver_restart_count,
                    "last_restart_at": self.ros_receiver_last_restart_at,
                    "last_restart_reason": self.ros_receiver_last_restart_reason,
                },
            }


def create_ros_node(state: SimulationState):
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from trajectory_msgs.msg import JointTrajectory

    class OutputReceiver(Node):
        def __init__(self):
            super().__init__("bangboo_web_simulation_receiver")
            self.create_subscription(String, TOPICS["body"], lambda msg: state.update_body(msg.data), 10)
            self.create_subscription(String, TOPICS["ears"], lambda msg: state.update_ears(msg.data), 10)
            self.create_subscription(
                String, EAR_STATUS_TOPIC, lambda msg: state.update_ear_status(msg.data), 10)
            self.create_subscription(String, TOPICS["display"], lambda msg: state.update_display(msg.data), 10)
            self.create_subscription(String, TOPICS["speaker"], lambda msg: state.update_speaker(msg.data), 10)
            self.create_subscription(
                String, ISAAC_LINK_POSES_TOPIC, lambda msg: state.update_isaac_link_poses(msg.data), 10)
            self.create_subscription(
                JointState, ISAAC_JOINT_STATES_TOPIC,
                lambda msg: state.update_isaac_joint_state(msg.name, msg.position, msg.velocity), 10)
            self.create_subscription(
                JointTrajectory,
                SIMULATION_TRAJECTORY_TOPIC,
                self._receive_simulation_trajectory,
                10,
            )
            self.touch_publisher = self.create_publisher(String, TOUCH_INPUT_TOPIC, 10)
            self.create_timer(0.05, self._publish_touch_input)

        def _receive_simulation_trajectory(self, message):
            if not message.points:
                return
            point = message.points[-1]
            try:
                state.update_simulation_trajectory(
                    message.joint_names,
                    point.positions,
                    point.velocities,
                    point.accelerations,
                )
            except ValueError as error:
                self.get_logger().warning(f"Rejected simulation trajectory: {error}")

        def _publish_touch_input(self):
            message = String()
            message.data = json.dumps(state.physical_input_payload(), ensure_ascii=False,
                                      separators=(",", ":"))
            self.touch_publisher.publish(message)

    return OutputReceiver()


class RosReceiverManager:
    """Own a restartable ROS node/executor without stopping the web process."""

    def __init__(self, state: SimulationState, executor_type):
        self.state = state
        self.executor_type = executor_type
        self.lock = threading.RLock()
        self.node = None
        self.executor = None
        self.thread: threading.Thread | None = None
        self.last_error: str | None = None

    def _spin(self, executor) -> None:
        try:
            executor.spin()
        except Exception as error:
            self.last_error = f"{type(error).__name__}: {error}"
            print(f"[simulation] ROS receiver stopped: {self.last_error}", flush=True)

    def start(self) -> None:
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                return
            node = create_ros_node(self.state)
            executor = self.executor_type()
            executor.add_node(node)
            thread = threading.Thread(
                target=self._spin, args=(executor,),
                name="ros2-receiver", daemon=True,
            )
            self.node = node
            self.executor = executor
            self.thread = thread
            self.last_error = None
            thread.start()

    def is_alive(self) -> bool:
        with self.lock:
            return self.thread is not None and self.thread.is_alive()

    def stop(self) -> None:
        with self.lock:
            executor, node, thread = self.executor, self.node, self.thread
            self.executor = None
            self.node = None
            self.thread = None
        if executor is not None:
            try:
                executor.shutdown(timeout_sec=1.0)
            except Exception:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass

    def restart(self) -> None:
        self.stop()
        self.start()


class RosReceiverWatchdog:
    """Rebuild the ROS receiver when Agent output is live but ROS is stale."""

    def __init__(
        self,
        state: SimulationState,
        receiver,
        stale_seconds: float = ROS_WATCHDOG_STALE_SECONDS,
        restart_cooldown_seconds: float = ROS_WATCHDOG_RESTART_COOLDOWN_SECONDS,
    ):
        self.state = state
        self.receiver = receiver
        self.stale_seconds = stale_seconds
        self.restart_cooldown_seconds = restart_cooldown_seconds
        self.last_restart_at = -math.inf

    def check(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        thread_stopped = not self.receiver.is_alive()
        ros_stale = self.state.ros_recovery_needed(now, self.stale_seconds)
        if not thread_stopped and not ros_stale:
            return False
        if now - self.last_restart_at < self.restart_cooldown_seconds:
            return False
        reason = "executor thread stopped" if thread_stopped else "Agent API live, ROS body/ears stale"
        print(f"[simulation] ROS receiver watchdog restarting: {reason}", flush=True)
        self.last_restart_at = now
        try:
            self.receiver.restart()
        except Exception as error:
            failure = f"{reason}; restart failed: {type(error).__name__}: {error}"
            self.state.record_ros_receiver_restart(failure, now)
            print(f"[simulation] ROS receiver watchdog error: {failure}", flush=True)
            return False
        self.state.record_ros_receiver_restart(reason, now)
        return True

    def run(self, stopping) -> None:
        while not stopping():
            self.check()
            deadline = time.monotonic() + ROS_WATCHDOG_CHECK_INTERVAL_SECONDS
            while not stopping() and time.monotonic() < deadline:
                time.sleep(0.05)


class AgentApiPoller:
    def __init__(self, state: SimulationState, base_url: str, stopping):
        self.state, self.base_url, self.stopping = state, base_url.rstrip("/"), stopping

    @staticmethod
    def _get(url: str) -> dict:
        request = Request(url, headers={"Accept": "application/json"})
        with urlopen(request, timeout=1.0) as response:
            return json.load(response)

    @staticmethod
    def _display_command(output: dict) -> str | None:
        display = output.get("display")
        if not display:
            return None
        if not isinstance(display, dict):
            raise ValueError("Agent display must be an object")
        kind = display.get("type")
        path = display.get("path")
        if not isinstance(path, str) or not path:
            raise ValueError("Agent display path must be a non-empty string")
        if kind == "image":
            return f"image {path}"
        if kind == "lottie":
            frame = display.get("frame")
            if isinstance(frame, bool) or not isinstance(frame, int):
                raise ValueError("Agent Lottie frame must be an integer")
            return f"lottie {path} {frame}"
        raise ValueError(f"unsupported Agent display type: {kind!r}")

    def run(self) -> None:
        last_display_command = None
        next_metadata_poll = 0.0
        while not self.stopping():
            began = time.monotonic()
            try:
                perception = decision = None
                if began >= next_metadata_poll:
                    perception = self._get(f"{self.base_url}/api/v1/perception")
                    decision = self._get(f"{self.base_url}/api/v1/decision")
                    next_metadata_poll = began + 0.25
                output = self._get(f"{self.base_url}/api/v1/output")
                self.state.update_agent(perception, decision, output, None)
                display_command = self._display_command(output)
                if display_command != last_display_command:
                    self.state.update_display(display_command or "clear")
                    last_display_command = display_command
            except Exception as error:
                self.state.update_agent(None, None, None, f"{type(error).__name__}: {error}")
            remaining = AGENT_OUTPUT_POLL_SECONDS - (time.monotonic() - began)
            while remaining > 0.0:
                if self.stopping(): return
                delay = min(remaining, 0.01)
                time.sleep(delay)
                remaining -= delay


class AgentVisionPoller:
    """Fetch each Agent frame once and fan it out to all browser clients."""

    def __init__(self, context, base_url: str):
        self.context = context
        self.url = f"{base_url.rstrip('/')}/api/v1/vision-frame"

    def run(self) -> None:
        last_frame_id = None
        while not self.context.stopping:
            try:
                request = Request(self.url, headers={"Accept": "image/jpeg"})
                with urlopen(request, timeout=2.0) as response:
                    frame = response.read(2_500_001)
                    if len(frame) > 2_500_000:
                        raise ValueError("vision frame exceeds 2.5 MB")
                    captured_at = response.headers.get("X-Bangboo-Captured-At")
                    sequence = response.headers.get("X-Bangboo-Frame-Sequence")
                    stale = response.headers.get("X-Bangboo-Frame-Stale") == "true"
                captured_at = captured_at or f"{time.time():.6f}"
                frame_id = sequence or captured_at
                if frame_id != last_frame_id:
                    self.context.update_vision(
                        frame, captured_at, "Agent video is stale" if stale else None,
                        sequence=sequence, stale=stale,
                    )
                    last_frame_id = frame_id
            except Exception as error:
                self.context.update_vision(None, None, f"{type(error).__name__}: {error}")
            for _ in range(3):
                if self.context.stopping:
                    return
                time.sleep(0.02)


class WebContext:
    def __init__(self, state: SimulationState, agent_api: str):
        self.state = state
        self.agent_api = agent_api.rstrip("/")
        self.stopping = False
        self.vision_condition = threading.Condition()
        self.vision_frame: bytes | None = None
        self.vision_captured_at: str | None = None
        self.vision_error: str | None = "waiting for Agent video"
        self.vision_sequence: str | None = None
        self.vision_received_monotonic: float | None = None
        self.vision_upstream_stale = False
        self.vision_stale_seconds = 2.0

    def agent_json(self, path: str, payload: dict | None = None) -> tuple[int, dict]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(
            f"{self.agent_api}{path}",
            data=data,
            method="GET" if data is None else "POST",
            headers={
                "Accept": "application/json",
                **({"Content-Type": "application/json"} if data is not None else {}),
            },
        )
        with urlopen(request, timeout=1.0) as response:
            value = json.load(response)
            if not isinstance(value, dict):
                raise ValueError("Agent response must be a JSON object")
            return response.status, value

    def update_vision(
        self, frame: bytes | None, captured_at: str | None, error: str | None,
        *, sequence: str | None = None, stale: bool = False,
    ) -> None:
        with self.vision_condition:
            if frame is not None:
                self.vision_frame = frame
                self.vision_captured_at = captured_at
                self.vision_sequence = sequence
                self.vision_received_monotonic = time.monotonic()
                self.vision_upstream_stale = bool(stale)
            self.vision_error = error
            self.vision_condition.notify_all()

    def vision_snapshot(self) -> tuple[bytes | None, str | None, str | None]:
        with self.vision_condition:
            return self.vision_frame, self.vision_captured_at, self.vision_error

    def vision_metadata(self) -> tuple[str | None, float | None, bool]:
        with self.vision_condition:
            age = (
                max(0.0, time.monotonic() - self.vision_received_monotonic)
                if self.vision_received_monotonic is not None else None
            )
            stale = self.vision_upstream_stale or (
                age is not None and age > self.vision_stale_seconds
            )
            return self.vision_sequence, age, stale

    def wait_vision(self, after: str | None, timeout: float = 1.0):
        with self.vision_condition:
            self.vision_condition.wait_for(
                lambda: self.stopping or (self.vision_frame is not None and
                                           self.vision_captured_at != after),
                timeout=timeout,
            )
            return self.vision_frame, self.vision_captured_at, self.vision_error

    def stop(self) -> None:
        with self.vision_condition:
            self.stopping = True
            self.vision_condition.notify_all()


class SimulationHandler(SimpleHTTPRequestHandler):
    server_version = "BangbooRosSimulation/1"

    def log_message(self, format: str, *args) -> None:
        path = urlparse(self.path).path
        if path not in {
            "/api/state", "/api/ear-history", "/api/vision-stream",
            "/api/expression-frame",
        }:
            super().log_message(format, *args)

    @property
    def context(self) -> WebContext:
        return self.server.context  # type: ignore[attr-defined]

    def _json(self, status: int, value: dict) -> None:
        payload = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload))); self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(payload)

    def _asset(self, path: Path | None, content_type: str) -> None:
        if path is None or not path.is_file():
            self._json(HTTPStatus.NOT_FOUND, {"error": "asset_not_available"}); return
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK); self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data))); self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers(); self.wfile.write(data)

    def _expression_frame(self) -> None:
        with self.context.state.lock:
            payload = self.context.state.expression_raster
            content_type = self.context.state.expression_raster_content_type
            key = self.context.state.expression_raster_key
            sequence = self.context.state.expression_raster_sequence
        if payload is None or content_type is None:
            self._json(HTTPStatus.SERVICE_UNAVAILABLE, {
                "error": "expression_frame_unavailable",
            }); return
        etag = f'"{sequence}"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(HTTPStatus.NOT_MODIFIED)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "no-store")
            self.end_headers(); return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("ETag", etag)
        self.send_header("X-Bangboo-Expression-Sequence", str(sequence))
        if key is not None:
            self.send_header("X-Bangboo-Expression-Key", key.encode(
                "ascii", errors="backslashreplace").decode("ascii"))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers(); self.wfile.write(payload)

    def _request_bytes(self, limit: int) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise ValueError("invalid Content-Length") from error
        if length <= 0 or length > limit:
            raise ValueError(f"request body must contain 1-{limit} bytes")
        return self.rfile.read(length)

    def _request_json(self, limit: int = 4096) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise ValueError("invalid Content-Length") from error
        if length <= 0 or length > limit:
            raise ValueError(f"JSON body must contain 1-{limit} bytes")
        value = json.loads(self.rfile.read(length))
        if not isinstance(value, dict):
            raise ValueError("JSON body must be an object")
        return value

    def _vision_frame(self) -> None:
        frame, captured_at, error = self.context.vision_snapshot()
        if frame is None:
            self._json(HTTPStatus.SERVICE_UNAVAILABLE,
                       {"error": "vision_frame_unavailable", "detail": error})
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(frame)))
        self.send_header("Cache-Control", "no-store, max-age=0")
        sequence, age, stale = self.context.vision_metadata()
        if captured_at:
            self.send_header("X-Bangboo-Captured-At", captured_at)
        if sequence:
            self.send_header("X-Bangboo-Frame-Sequence", sequence)
        if age is not None:
            self.send_header("X-Bangboo-Frame-Age", f"{age:.3f}")
        self.send_header("X-Bangboo-Frame-Stale", "true" if stale else "false")
        self.end_headers(); self.wfile.write(frame)

    def _vision_stream(self) -> None:
        boundary = b"bangboo-frame"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=bangboo-frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Connection", "close")
        self.end_headers()
        previous = None
        while not self.context.stopping:
            frame, captured_at, _ = self.context.wait_vision(previous, timeout=1.0)
            if frame is None or captured_at == previous:
                continue
            stamp = (captured_at or "").encode("ascii", errors="replace")
            sequence, age, stale = self.context.vision_metadata()
            sequence_header = (
                b"X-Bangboo-Frame-Sequence: "
                + (sequence or "").encode("ascii", errors="replace") + b"\r\n"
            )
            age_header = (
                b"X-Bangboo-Frame-Age: "
                + (f"{age:.3f}" if age is not None else "").encode("ascii") + b"\r\n"
            )
            stale_header = b"X-Bangboo-Frame-Stale: " + (b"true" if stale else b"false") + b"\r\n"
            headers = (boundary.join((b"--", b"\r\n")) +
                       b"Content-Type: image/jpeg\r\n" +
                       f"Content-Length: {len(frame)}\r\n".encode("ascii") +
                       b"X-Bangboo-Captured-At: " + stamp + b"\r\n" +
                       sequence_header + age_header + stale_header + b"\r\n")
            try:
                self.wfile.write(headers); self.wfile.write(frame); self.wfile.write(b"\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            previous = captured_at

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/state":
            self._json(HTTPStatus.OK, self.context.state.snapshot()); return
        if path == "/api/actions":
            try:
                status, value = self.context.agent_json("/api/v1/actions")
            except Exception as error:
                self._json(HTTPStatus.BAD_GATEWAY, {
                    "error": "agent_actions_unavailable",
                    "detail": f"{type(error).__name__}: {error}",
                }); return
            self._json(status, value); return
        if path == "/api/ear-history":
            query = parse_qs(parsed.query)
            try:
                since_target = max(0, int(query.get("since_target_sequence", ["0"])[0]))
                since_status = max(0, int(query.get("since_status_sequence", ["0"])[0]))
            except ValueError:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid_since_sequence"}); return
            self._json(
                HTTPStatus.OK,
                self.context.state.ear_history(since_target, since_status),
            ); return
        if path == "/healthz":
            state = self.context.state.snapshot()
            fresh = state["channels"]["body"]["fresh"] and state["channels"]["ears"]["fresh"]
            self._json(HTTPStatus.OK if fresh else HTTPStatus.SERVICE_UNAVAILABLE,
                       {"ok": fresh, "channels": state["channels"]}); return
        if path == "/api/expression":
            with self.context.state.lock:
                asset = self.context.state.expression_path
                expression_type = self.context.state.expression_type
            content_type = {
                "image": "image/png",
                "lottie": "application/json; charset=utf-8",
            }.get(expression_type)
            if content_type is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "asset_not_available"}); return
            self._asset(asset, content_type); return
        if path == "/api/expression-frame":
            self._expression_frame(); return
        if path == "/api/audio":
            with self.context.state.lock: asset = self.context.state.audio_path
            self._asset(asset, "audio/mpeg"); return
        if path.startswith("/complete-robot-assets/"):
            filename = Path(unquote(path.removeprefix("/complete-robot-assets/"))).name
            if not filename.endswith(".STL"):
                self._json(HTTPStatus.NOT_FOUND, {"error": "asset_not_available"}); return
            self._asset(COMPLETE_ROBOT_VISUAL_ROOT / filename, "model/stl"); return
        if path == "/api/vision-frame":
            self._vision_frame(); return
        if path == "/api/vision-stream":
            self._vision_stream(); return
        super().do_GET()

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/expression-frame":
            try:
                sequence = self.context.state.update_expression_raster(
                    self._request_bytes(MAX_EXPRESSION_RASTER_BYTES),
                    self.headers.get("Content-Type", ""),
                    self.headers.get("X-Bangboo-Expression-Key"),
                )
            except ValueError as error:
                self._json(HTTPStatus.BAD_REQUEST, {
                    "ok": False, "error": str(error),
                }); return
            self._json(HTTPStatus.OK, {"ok": True, "sequence": sequence}); return
        if path == "/api/isaac-neutral":
            try:
                payload = self._request_json(1024)
                active = payload.get("active")
                self.context.state.set_isaac_neutral_override(active)
            except (ValueError, json.JSONDecodeError) as error:
                self._json(HTTPStatus.BAD_REQUEST, {
                    "ok": False, "error": f"{type(error).__name__}: {error}",
                }); return
            self._json(HTTPStatus.OK, {
                "ok": True,
                "neutral_override": active,
            }); return
        if path == "/api/action-override":
            try:
                payload = self._request_json(1024)
                action_code = payload.get("action_code")
                if action_code is not None and (
                    not isinstance(action_code, str) or len(action_code) > 32
                ):
                    raise ValueError("invalid action_code")
            except (ValueError, json.JSONDecodeError) as error:
                self._json(HTTPStatus.BAD_REQUEST, {
                    "ok": False, "error": f"{type(error).__name__}: {error}",
                }); return
            try:
                status, value = self.context.agent_json(
                    "/api/v1/action-override", {"action_code": action_code}
                )
            except Exception as error:
                self._json(HTTPStatus.BAD_GATEWAY, {
                    "ok": False,
                    "error": "agent_action_override_unavailable",
                    "detail": f"{type(error).__name__}: {error}",
                }); return
            self._json(status, value); return
        if path == "/api/touch-input":
            try:
                self.context.state.update_touch_input(self._request_json())
            except (ValueError, json.JSONDecodeError) as error:
                self._json(HTTPStatus.BAD_REQUEST,
                           {"ok": False, "error": f"{type(error).__name__}: {error}"})
                return
            self._json(HTTPStatus.OK, {"ok": True}); return
        if path == "/api/shutdown":
            self.context.state.update_touch_input({"active": False})
            self._json(HTTPStatus.ACCEPTED, {"ok": True, "message": "simulation stopping"})
            self.context.stop(); return
        self._json(HTTPStatus.NOT_FOUND, {"error": "not_found"})


def receive_isaac_udp(state: SimulationState, port: int, stopping) -> None:
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.settimeout(0.5)
    receiver.bind(("127.0.0.1", port))
    try:
        while not stopping():
            try:
                payload, _ = receiver.recvfrom(262144)
            except socket.timeout:
                continue
            state.update_isaac_link_poses(payload.decode("utf-8"))
    finally:
        receiver.close()


def send_isaac_task_udp(
    state: SimulationState, host: str, port: int, rate_hz: float, stopping
) -> None:
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    period = 1.0 / rate_hz
    next_send = time.monotonic()
    try:
        while not stopping():
            now = time.monotonic()
            if now < next_send:
                time.sleep(min(next_send - now, 0.02))
                continue
            sender.sendto(state.isaac_task_packet(now), (host, port))
            state.mark_isaac_task_sent()
            next_send = max(next_send + period, now)
    finally:
        sender.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bangboo ROS 2 physical-output web simulator")
    parser.add_argument("--web-root", required=True)
    parser.add_argument("--action-root", required=True)
    parser.add_argument("--agent-api", default="http://127.0.0.1:8878")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8890)
    parser.add_argument("--isaac-state-port", type=int, default=8892)
    parser.add_argument("--isaac-command-port", type=int, default=8893)
    parser.add_argument("--isaac-command-hz", type=float, default=60.0)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-host-audio", action="store_true")
    parser.add_argument(
        "--audio-device",
        help=("ALSA playback device used by host audio, for example "
              "plughw:CARD=MAX98357A,DEV=0"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    web_root, action_root = Path(args.web_root).resolve(), Path(args.action_root).resolve()
    missing_pages = [
        page for page in ("index.html", "expression.html")
        if not (web_root / page).is_file()
    ]
    if missing_pages:
        raise SystemExit(f"web build not found: {', '.join(missing_pages)}")
    if not action_root.is_dir():
        raise SystemExit(f"action library not found: {action_root}")
    if args.isaac_command_hz <= 0.0:
        raise SystemExit("--isaac-command-hz must be positive")

    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    audio = HostAudioPlayer(not args.no_host_audio, args.audio_device)
    state = SimulationState(action_root, audio)
    context = WebContext(state, args.agent_api)
    isaac_state_thread = threading.Thread(
        target=receive_isaac_udp,
        args=(state, args.isaac_state_port, lambda: context.stopping),
        name="isaac-state-receiver", daemon=True,
    )
    isaac_state_thread.start()
    isaac_command_thread = threading.Thread(
        target=send_isaac_task_udp,
        args=(
            state, ISAAC_TASK_COMMAND_HOST, args.isaac_command_port,
            args.isaac_command_hz, lambda: context.stopping,
        ),
        name="isaac-task-sender", daemon=True,
    )
    isaac_command_thread.start()
    rclpy.init(args=None)
    ros_receiver = RosReceiverManager(state, SingleThreadedExecutor)
    ros_receiver.start()
    watchdog = RosReceiverWatchdog(state, ros_receiver)
    watchdog_thread = threading.Thread(
        target=watchdog.run, args=(lambda: context.stopping,),
        name="ros2-receiver-watchdog", daemon=True,
    )
    watchdog_thread.start()
    poller = AgentApiPoller(state, args.agent_api, lambda: context.stopping)
    poller_thread = threading.Thread(target=poller.run, name="agent-api-poller", daemon=True)
    poller_thread.start()
    vision_poller = AgentVisionPoller(context, args.agent_api)
    vision_thread = threading.Thread(target=vision_poller.run, name="agent-vision-poller", daemon=True)
    vision_thread.start()
    handler = partial(SimulationHandler, directory=str(web_root))
    httpd = ThreadingHTTPServer((args.host, args.port), handler); httpd.timeout = 0.25
    httpd.daemon_threads = True
    httpd.context = context

    def request_stop(*_args) -> None:
        context.stop()

    signal.signal(signal.SIGINT, request_stop); signal.signal(signal.SIGTERM, request_stop)
    url = f"http://{args.host}:{args.port}"
    browser_url = f"{url}/expression.html"
    print(f"[simulation] web={url}", flush=True)
    print("[simulation] receiving " + ", ".join((*TOPICS.values(), EAR_STATUS_TOPIC)), flush=True)
    print(f"[simulation] publishing touch input {TOUCH_INPUT_TOPIC}", flush=True)
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(browser_url)).start()
    try:
        while not context.stopping:
            httpd.handle_request()
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN)
        context.stop(); httpd.server_close(); audio.stop()
        watchdog_thread.join(timeout=1.0)
        ros_receiver.stop()
        if rclpy.ok(): rclpy.shutdown()
        isaac_state_thread.join(timeout=1.0)
        isaac_command_thread.join(timeout=1.0)
        poller_thread.join(timeout=1.0); vision_thread.join(timeout=1.0)
        print("[simulation] stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
