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
import subprocess
import threading
from collections import deque
import time
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen
import webbrowser


JOINT_NAMES = (
    "pitch_link", "roll_link", "yaw_link", "leftear_pitch_link",
    "leftear_roll_link", "rightear_pitch_link", "rightear_roll_link",
)
EAR_AXES = ("left_roll", "left_pitch", "right_roll", "right_pitch")
JOINT_LIMITS = {
    "pitch_link": (-0.5235987756, 0.7853981634),
    "roll_link": (-0.5235987756, 0.5235987756),
    "yaw_link": (-0.7853981634, 0.7853981634),
    "leftear_pitch_link": (-0.6108652382, 0.8726646260),
    "leftear_roll_link": (-0.3490658504, 1.3089969390),
    "rightear_pitch_link": (-0.8726646260, 0.6108652382),
    "rightear_roll_link": (-1.3089969390, 0.3490658504),
}
TOPICS = {
    "body": "/body_control/target",
    "ears": "/ear_servo/target",
    "display": "/esp32/display_command",
    "gaze": "/esp32/gaze_command",
    "speaker": "/esp32/speaker_command",
}
GAZE_LIMITS = {
    "left_x": (-48.0, 48.0),
    "left_y": (-22.0, 22.0),
    "right_x": (-48.0, 48.0),
    "right_y": (-22.0, 22.0),
}
EAR_STATUS_TOPIC = "/ear_servo/status"
TOUCH_INPUT_TOPIC = "/bangboo/simulation/physical_input"
TOUCH_AREAS = (
    "cheek_left", "cheek_right", "head_top", "head_back_left", "head_back_right",
    "belly", "butt_left", "butt_right", "hand_left", "hand_right",
)
FORCE_TOUCH_AREAS = {"belly"}
TOUCH_HEARTBEAT_TTL_SECONDS = 0.45
TOUCH_HOLD_SECONDS = 0.8
ROS_CHANNEL_FRESH_SECONDS = 1.5
GAZE_FRESH_SECONDS = 0.25
ROS_WATCHDOG_STALE_SECONDS = 3.0
ROS_WATCHDOG_RESTART_COOLDOWN_SECONDS = 5.0
ROS_WATCHDOG_CHECK_INTERVAL_SECONDS = 0.5
AGENT_API_FRESH_SECONDS = 1.5
MAX_LOTTIE_BYTES = 2_000_000
SHARED_LOTTIE_DIRECTORY = "邦布面部表情Lottie动画"
EXPRESSION_ASSET_HISTORY_SIZE = 16
EXPRESSION_EVENT_HISTORY_SIZE = 256
EXPRESSION_TRANSITION_RELATIVE_PATH = Path(
    "4. 眨眼切换、睡觉/犯困睡觉.json"
)


def clamp(value: float, limits: tuple[float, float]) -> float:
    return min(max(float(value), limits[0]), limits[1])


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


def gaze_from_command(payload: str) -> dict[str, float]:
    tokens = payload.replace(",", " ").split()
    if len(tokens) != 5 or tokens[0].lower() != "gaze":
        raise ValueError(
            "expected 'gaze <left_x> <left_y> <right_x> <right_y>'"
        )
    values = [float(value) for value in tokens[1:]]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("gaze contains a non-finite number")
    return {
        name: clamp(value, GAZE_LIMITS[name])
        for name, value in zip(GAZE_LIMITS, values)
    }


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
        self.expression_event_sequence = 0
        self.expression_clear_count = 0
        self.expression_asset_switch_count = 0
        self.expression_event_history = deque(maxlen=EXPRESSION_EVENT_HISTORY_SIZE)
        self.expression_browser_diagnostic_sequence = 0
        self.expression_browser_diagnostics = deque(
            maxlen=EXPRESSION_EVENT_HISTORY_SIZE
        )
        self.expression_gaze = {name: 0.0 for name in GAZE_LIMITS}
        self.expression_gaze_sequence = 0
        # A browser can observe state version N immediately before the Agent
        # switches to version N+1. Retain recent immutable version mappings so
        # the delayed HTTP request still receives the asset it asked for.
        self.expression_assets_by_version: dict[int, tuple[Path, str]] = {}
        self.expression_transition_path = (
            self.shared_lottie_root / EXPRESSION_TRANSITION_RELATIVE_PATH
        )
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
        touch_type = (
            "hold"
            if self.touch_active
            and duration_ms >= int(round(TOUCH_HOLD_SECONDS * 1000))
            else "stroke" if self.touch_active else "none"
        )
        heartbeat_age = (None if self.touch_heartbeat_at is None
                         else round(max(0.0, now - self.touch_heartbeat_at), 3))
        return {
            "active": self.touch_active,
            "area": self.touch_area,
            "type": touch_type,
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
        event = None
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
                previous_path = self.expression_path
                previous_type = self.expression_type
                asset_changed = (self.expression_path != path
                                 or self.expression_type != expression_type)
                self.expression_path = path
                self.expression_type = expression_type
                self.expression_frame = frame
                self.expression_metadata = metadata
                if asset_changed:
                    self.expression_asset_version += 1
                    self.expression_event_sequence += 1
                    if path is None:
                        self.expression_clear_count += 1
                    else:
                        self.expression_asset_switch_count += 1
                    if path is not None and expression_type is not None:
                        self.expression_assets_by_version[
                            self.expression_asset_version
                        ] = (path, expression_type)
                        while (len(self.expression_assets_by_version)
                               > EXPRESSION_ASSET_HISTORY_SIZE):
                            oldest = next(iter(self.expression_assets_by_version))
                            del self.expression_assets_by_version[oldest]
                    event = {
                        "sequence": self.expression_event_sequence,
                        "captured_at": time.time(),
                        "monotonic_at": time.monotonic(),
                        "command": command,
                        "asset_version": self.expression_asset_version,
                        "active": path is not None,
                        "type": expression_type,
                        "name": path.name if path else None,
                        "previous_type": previous_type,
                        "previous_name": previous_path.name if previous_path else None,
                    }
                    self.expression_event_history.append(event)
                self.expression_frame_sequence += 1
                self._channel("display", payload)
            if event is not None:
                print(
                    "[display-event] "
                    + json.dumps(event, ensure_ascii=False, separators=(",", ":")),
                    flush=True,
                )
        except Exception as error:
            with self.lock:
                self._channel("display", payload, f"{type(error).__name__}: {error}")

    def record_expression_diagnostic(self, value: dict) -> int:
        event_name = value.get("event")
        if not isinstance(event_name, str) or not event_name.strip():
            raise ValueError("event must be a non-empty string")
        event_name = event_name.strip()[:80]
        details = value.get("details", {})
        if not isinstance(details, dict):
            raise ValueError("details must be an object")
        with self.lock:
            self.expression_browser_diagnostic_sequence += 1
            record = {
                "sequence": self.expression_browser_diagnostic_sequence,
                "captured_at": time.time(),
                "event": event_name,
                "client_time": value.get("client_time"),
                "performance_ms": value.get("performance_ms"),
                "details": details,
            }
            self.expression_browser_diagnostics.append(record)
        print(
            "[expression-browser] "
            + json.dumps(record, ensure_ascii=False, separators=(",", ":")),
            flush=True,
        )
        return record["sequence"]

    def expression_history(self, since_event: int = 0,
                           since_browser: int = 0) -> dict:
        with self.lock:
            return {
                "schema_version": 1,
                "display_events": [
                    dict(item) for item in self.expression_event_history
                    if item["sequence"] > since_event
                ],
                "browser_diagnostics": [
                    dict(item) for item in self.expression_browser_diagnostics
                    if item["sequence"] > since_browser
                ],
                "latest_event_sequence": self.expression_event_sequence,
                "latest_browser_sequence": (
                    self.expression_browser_diagnostic_sequence
                ),
                "clear_count": self.expression_clear_count,
                "asset_switch_count": self.expression_asset_switch_count,
            }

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

    def update_gaze(self, payload: str) -> None:
        try:
            gaze = gaze_from_command(payload)
            with self.lock:
                self.expression_gaze = gaze
                self.expression_gaze_sequence += 1
                self._channel("gaze", payload)
        except Exception as error:
            with self.lock:
                self._channel("gaze", payload, f"{type(error).__name__}: {error}")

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
                fresh_seconds = (
                    GAZE_FRESH_SECONDS
                    if name == "gaze"
                    else ROS_CHANNEL_FRESH_SECONDS
                )
                item["fresh"] = (
                    item["age_seconds"] is not None
                    and item["age_seconds"] < fresh_seconds
                )
                channels[name] = item
            targets = [self.joints[name] for name in JOINT_NAMES]
            target_source = "ros2"
            if not (channels["body"]["fresh"] and channels["ears"]["fresh"]):
                fallback = self._agent_fallback_targets_locked(now)
                if fallback is not None:
                    targets = fallback
                    target_source = "agent_api_fallback"
            effective_gaze = (
                self.expression_gaze
                if channels["gaze"]["received"] and channels["gaze"]["fresh"]
                else {name: 0.0 for name in GAZE_LIMITS}
            )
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
                "schema_version": 1, "updated_at": time.time(),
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
                    "event_sequence": self.expression_event_sequence,
                    "clear_count": self.expression_clear_count,
                    "asset_switch_count": self.expression_asset_switch_count,
                    "last_event": (
                        dict(self.expression_event_history[-1])
                        if self.expression_event_history else None
                    ),
                    "browser_diagnostics": {
                        "count": self.expression_browser_diagnostic_sequence,
                        "last": (
                            dict(self.expression_browser_diagnostics[-1])
                            if self.expression_browser_diagnostics else None
                        ),
                    },
                    "gaze": {
                        **effective_gaze,
                        "sequence": self.expression_gaze_sequence,
                    },
                    **(self.expression_metadata or {}),
                    "url": (f"/api/expression?v={self.expression_asset_version}"
                            if self.expression_path else None),
                },
                "audio": {"active": self.audio_path is not None,
                          "name": self.audio_path.name if self.audio_path else None,
                          "version": self.audio_version,
                          "url": f"/api/audio?v={self.audio_version}" if self.audio_path else None,
                          "host_playback": self.audio_player.enabled,
                          "error": self.audio_player.error},
                "agent": {"perception": self.agent_perception, "decision": self.agent_decision,
                          "output": self.agent_output, "error": self.agent_api_error},
                "ros_receiver": {
                    "restart_count": self.ros_receiver_restart_count,
                    "last_restart_at": self.ros_receiver_last_restart_at,
                    "last_restart_reason": self.ros_receiver_last_restart_reason,
                },
            }


def create_ros_node(state: SimulationState):
    from rclpy.node import Node
    from std_msgs.msg import String

    class OutputReceiver(Node):
        def __init__(self):
            super().__init__("bangboo_web_simulation_receiver")
            self.create_subscription(String, TOPICS["body"], lambda msg: state.update_body(msg.data), 10)
            self.create_subscription(String, TOPICS["ears"], lambda msg: state.update_ears(msg.data), 10)
            self.create_subscription(
                String, EAR_STATUS_TOPIC, lambda msg: state.update_ear_status(msg.data), 10)
            self.create_subscription(String, TOPICS["display"], lambda msg: state.update_display(msg.data), 10)
            self.create_subscription(String, TOPICS["gaze"], lambda msg: state.update_gaze(msg.data), 10)
            self.create_subscription(String, TOPICS["speaker"], lambda msg: state.update_speaker(msg.data), 10)
            self.touch_publisher = self.create_publisher(String, TOUCH_INPUT_TOPIC, 10)
            self.create_timer(0.05, self._publish_touch_input)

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

    def run(self) -> None:
        while not self.stopping():
            try:
                perception = self._get(f"{self.base_url}/api/v1/perception")
                decision = self._get(f"{self.base_url}/api/v1/decision")
                output = self._get(f"{self.base_url}/api/v1/output")
                self.state.update_agent(perception, decision, output, None)
            except Exception as error:
                self.state.update_agent(None, None, None, f"{type(error).__name__}: {error}")
            for _ in range(5):
                if self.stopping(): return
                time.sleep(0.05)


class AgentVisionPoller:
    """Prefer one upstream MJPEG connection and fall back to JPEG polling."""

    def __init__(self, context, base_url: str):
        self.context = context
        base_url = base_url.rstrip("/")
        self.stream_url = f"{base_url}/api/v1/vision-stream"
        self.frame_url = f"{base_url}/api/v1/vision-frame"

    @staticmethod
    def _read_headers(response) -> dict[str, str]:
        headers = {}
        while True:
            line = response.readline(8192)
            if not line:
                raise ConnectionError("MJPEG stream ended while reading part headers")
            if line in {b"\r\n", b"\n"}:
                return headers
            name, separator, value = line.decode("latin-1").partition(":")
            if not separator:
                raise ValueError("invalid MJPEG part header")
            headers[name.strip().lower()] = value.strip()

    def _consume_stream(self) -> None:
        request = Request(
            self.stream_url,
            headers={"Accept": "multipart/x-mixed-replace"},
        )
        with urlopen(request, timeout=3.0) as response:
            if response.headers.get_content_type() != "multipart/x-mixed-replace":
                raise ValueError("vision-stream did not return multipart MJPEG")
            raw_boundary = response.headers.get_param("boundary")
            if not raw_boundary:
                raise ValueError("vision-stream response has no multipart boundary")
            boundary = b"--" + raw_boundary.encode("ascii", errors="strict")
            while not self.context.stopping:
                line = response.readline(8192)
                if not line:
                    raise ConnectionError("vision-stream closed")
                marker = line.strip()
                if marker == boundary + b"--":
                    raise ConnectionError("vision-stream finished")
                if marker != boundary:
                    continue
                headers = self._read_headers(response)
                if headers.get("content-type", "image/jpeg").split(";", 1)[0].strip() != "image/jpeg":
                    raise ValueError("MJPEG part is not image/jpeg")
                try:
                    length = int(headers["content-length"])
                except (KeyError, ValueError) as error:
                    raise ValueError("MJPEG part needs a valid Content-Length") from error
                if length <= 0 or length > 2_500_000:
                    raise ValueError("vision frame exceeds 2.5 MB")
                frame = response.read(length)
                if len(frame) != length:
                    raise ConnectionError("vision-stream closed during a JPEG frame")
                captured_at = headers.get("x-bangboo-captured-at") or f"{time.time():.6f}"
                sequence = headers.get("x-bangboo-frame-sequence")
                stale = headers.get("x-bangboo-frame-stale", "false").lower() == "true"
                self.context.update_vision(
                    frame,
                    captured_at,
                    "Orin MJPEG stream is stale" if stale else None,
                    sequence=sequence,
                    stale=stale,
                    source="mjpeg_stream",
                )

    def _fetch_frame(self) -> None:
        request = Request(self.frame_url, headers={"Accept": "image/jpeg"})
        with urlopen(request, timeout=2.0) as response:
            frame = response.read(2_500_001)
            if len(frame) > 2_500_000:
                raise ValueError("vision frame exceeds 2.5 MB")
            captured_at = response.headers.get("X-Bangboo-Captured-At")
            sequence = response.headers.get("X-Bangboo-Frame-Sequence")
            stale = response.headers.get("X-Bangboo-Frame-Stale") == "true"
        self.context.update_vision(
            frame,
            captured_at or f"{time.time():.6f}",
            "Orin JPEG frame is stale" if stale else None,
            sequence=sequence,
            stale=stale,
            source="jpeg_frame",
        )

    def run(self) -> None:
        stream_retry_at = 0.0
        stream_retry_delay = 0.5
        while not self.context.stopping:
            stream_error = None
            if time.monotonic() >= stream_retry_at:
                try:
                    self._consume_stream()
                    if self.context.stopping:
                        return
                    raise ConnectionError("vision-stream ended")
                except Exception as error:
                    stream_error = f"{type(error).__name__}: {error}"
                    stream_retry_at = time.monotonic() + stream_retry_delay
                    stream_retry_delay = min(4.0, stream_retry_delay * 2.0)
            try:
                self._fetch_frame()
            except Exception as error:
                detail = f"{type(error).__name__}: {error}"
                if stream_error:
                    detail = f"MJPEG {stream_error}; JPEG fallback {detail}"
                self.context.update_vision(None, None, detail)
            for _ in range(3):
                if self.context.stopping:
                    return
                time.sleep(0.02)


class WebContext:
    def __init__(self, state: SimulationState, agent_api: str,
                 vision_api: str | None = None):
        self.state = state
        self.agent_api = agent_api.rstrip("/")
        self.vision_api = (vision_api or agent_api).rstrip("/")
        self.stopping = False
        self.vision_condition = threading.Condition()
        self.vision_frame: bytes | None = None
        self.vision_captured_at: str | None = None
        self.vision_error: str | None = "waiting for Agent video"
        self.vision_sequence: str | None = None
        self.vision_received_monotonic: float | None = None
        self.vision_upstream_stale = False
        self.vision_source: str | None = None
        self.vision_stale_seconds = 2.0

    def update_vision(
        self, frame: bytes | None, captured_at: str | None, error: str | None,
        *, sequence: str | None = None, stale: bool = False,
        source: str | None = None,
    ) -> None:
        with self.vision_condition:
            if frame is not None:
                self.vision_frame = frame
                self.vision_captured_at = captured_at
                self.vision_sequence = sequence
                self.vision_received_monotonic = time.monotonic()
                self.vision_upstream_stale = bool(stale)
                self.vision_source = source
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

    def vision_status(self) -> dict:
        with self.vision_condition:
            age = (
                max(0.0, time.monotonic() - self.vision_received_monotonic)
                if self.vision_received_monotonic is not None else None
            )
            stale = self.vision_upstream_stale or (
                age is not None and age > self.vision_stale_seconds
            )
            return {
                "upstream": self.vision_api,
                "source": self.vision_source,
                "available": self.vision_frame is not None,
                "fresh": self.vision_frame is not None and not stale,
                "stale": stale,
                "age_seconds": round(age, 3) if age is not None else None,
                "sequence": self.vision_sequence,
                "error": self.vision_error,
            }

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
            "/api/state", "/api/ear-history", "/api/expression-history",
            "/api/expression-diagnostics", "/api/vision-stream",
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
        source = self.context.vision_status()["source"]
        if captured_at:
            self.send_header("X-Bangboo-Captured-At", captured_at)
        if sequence:
            self.send_header("X-Bangboo-Frame-Sequence", sequence)
        if age is not None:
            self.send_header("X-Bangboo-Frame-Age", f"{age:.3f}")
        self.send_header("X-Bangboo-Frame-Stale", "true" if stale else "false")
        if source:
            self.send_header("X-Bangboo-Vision-Source", source)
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
            source = self.context.vision_status()["source"] or ""
            sequence_header = (
                b"X-Bangboo-Frame-Sequence: "
                + (sequence or "").encode("ascii", errors="replace") + b"\r\n"
            )
            age_header = (
                b"X-Bangboo-Frame-Age: "
                + (f"{age:.3f}" if age is not None else "").encode("ascii") + b"\r\n"
            )
            stale_header = b"X-Bangboo-Frame-Stale: " + (b"true" if stale else b"false") + b"\r\n"
            source_header = b"X-Bangboo-Vision-Source: " + source.encode("ascii") + b"\r\n"
            headers = (boundary.join((b"--", b"\r\n")) +
                       b"Content-Type: image/jpeg\r\n" +
                       f"Content-Length: {len(frame)}\r\n".encode("ascii") +
                       b"X-Bangboo-Captured-At: " + stamp + b"\r\n" +
                       sequence_header + age_header + stale_header + source_header + b"\r\n")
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
            state = self.context.state.snapshot()
            state["vision_proxy"] = self.context.vision_status()
            self._json(HTTPStatus.OK, state); return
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
        if path == "/api/expression-history":
            query = parse_qs(parsed.query)
            try:
                since_event = max(0, int(query.get("since_event", ["0"])[0]))
                since_browser = max(0, int(query.get("since_browser", ["0"])[0]))
            except ValueError:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid_since_sequence"}); return
            self._json(
                HTTPStatus.OK,
                self.context.state.expression_history(since_event, since_browser),
            ); return
        if path == "/healthz":
            state = self.context.state.snapshot()
            fresh = state["channels"]["body"]["fresh"] and state["channels"]["ears"]["fresh"]
            self._json(HTTPStatus.OK if fresh else HTTPStatus.SERVICE_UNAVAILABLE,
                       {"ok": fresh, "channels": state["channels"]}); return
        if path == "/api/expression":
            query = parse_qs(parsed.query)
            requested_version = None
            if "v" in query:
                try:
                    requested_version = int(query["v"][0])
                except (ValueError, IndexError):
                    self._json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "invalid_expression_version"},
                    ); return
            with self.context.state.lock:
                if requested_version is None:
                    asset = self.context.state.expression_path
                    expression_type = self.context.state.expression_type
                else:
                    versioned = self.context.state.expression_assets_by_version.get(
                        requested_version
                    )
                    asset, expression_type = (
                        versioned if versioned is not None else (None, None)
                    )
            content_type = {
                "image": "image/png",
                "lottie": "application/json; charset=utf-8",
            }.get(expression_type)
            if content_type is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "asset_not_available"}); return
            self._asset(asset, content_type); return
        if path == "/api/expression-transition":
            asset = self.context.state.expression_transition_path
            if not asset.is_file():
                self._json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "transition_asset_not_available"},
                ); return
            self._asset(asset, "application/json; charset=utf-8"); return
        if path == "/api/audio":
            with self.context.state.lock: asset = self.context.state.audio_path
            self._asset(asset, "audio/mpeg"); return
        if path == "/api/vision-frame":
            self._vision_frame(); return
        if path == "/api/vision-stream":
            self._vision_stream(); return
        super().do_GET()

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/touch-input":
            try:
                self.context.state.update_touch_input(self._request_json())
            except (ValueError, json.JSONDecodeError) as error:
                self._json(HTTPStatus.BAD_REQUEST,
                           {"ok": False, "error": f"{type(error).__name__}: {error}"})
                return
            self._json(HTTPStatus.OK, {"ok": True}); return
        if path == "/api/expression-diagnostics":
            try:
                sequence = self.context.state.record_expression_diagnostic(
                    self._request_json(limit=8192)
                )
            except (ValueError, json.JSONDecodeError) as error:
                self._json(HTTPStatus.BAD_REQUEST,
                           {"ok": False, "error": f"{type(error).__name__}: {error}"})
                return
            self._json(HTTPStatus.OK, {"ok": True, "sequence": sequence}); return
        if path == "/api/shutdown":
            self.context.state.update_touch_input({"active": False})
            self._json(HTTPStatus.ACCEPTED, {"ok": True, "message": "simulation stopping"})
            self.context.stop(); return
        self._json(HTTPStatus.NOT_FOUND, {"error": "not_found"})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bangboo ROS 2 physical-output web simulator")
    parser.add_argument("--web-root", required=True)
    parser.add_argument("--action-root", required=True)
    parser.add_argument("--agent-api", default="http://127.0.0.1:8878")
    parser.add_argument(
        "--vision-api",
        help=("upstream visual inference API; prefers /api/v1/vision-stream "
              "and falls back to /api/v1/vision-frame; defaults to --agent-api"),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8890)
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

    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    audio = HostAudioPlayer(not args.no_host_audio, args.audio_device)
    state = SimulationState(action_root, audio)
    vision_api = args.vision_api or args.agent_api
    context = WebContext(state, args.agent_api, vision_api)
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
    vision_poller = AgentVisionPoller(context, vision_api)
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
    print(f"[simulation] vision upstream={vision_api} (MJPEG -> JPEG fallback)", flush=True)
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
        poller_thread.join(timeout=1.0); vision_thread.join(timeout=1.0)
        print("[simulation] stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
