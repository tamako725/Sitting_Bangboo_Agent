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
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import webbrowser


JOINT_NAMES = (
    "pitch_link", "roll_link", "yaw_link", "leftear_pitch_link",
    "leftear_roll_link", "rightear_pitch_link", "rightear_roll_link",
)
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
    "speaker": "/esp32/speaker_command",
}
TOUCH_INPUT_TOPIC = "/bangboo/simulation/physical_input"
TOUCH_AREAS = (
    "head_front", "cheek_left", "cheek_right", "head_top", "head_back",
    "belly", "butt_left", "butt_right", "hand_left", "hand_right",
)
FORCE_TOUCH_AREAS = {"head_top", "head_back", "belly"}
TOUCH_HEARTBEAT_TTL_SECONDS = 0.45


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


def resolve_asset(root: Path, candidate: str, suffix: str) -> Path:
    path = Path(candidate).expanduser().resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError("asset path is outside the configured action library") from error
    if not path.is_file() or path.suffix.lower() != suffix:
        raise ValueError(f"asset must be an existing {suffix} file")
    return path


class HostAudioPlayer:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.process: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.error: str | None = None

    def play(self, path: Path) -> None:
        with self.lock:
            self._stop_locked()
            if not self.enabled:
                return
            try:
                self.process = subprocess.Popen(
                    ["gst-play-1.0", "--no-interactive", "--quiet", str(path)],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                self.error = None
            except OSError as error:
                self.error = f"{type(error).__name__}: {error}"

    def stop(self) -> None:
        with self.lock:
            self._stop_locked()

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
        self.audio_player = audio
        self.lock = threading.Lock()
        self.joints = {name: 0.0 for name in JOINT_NAMES}
        self.body_physical = {"yaw": 0.0, "roll": 0.0, "pitch": 0.0}
        self.ears_physical = {name: 0.0 for name in
                              ("left_roll", "left_pitch", "right_roll", "right_pitch")}
        self.ear_transition_seconds = None
        self.channels = {name: {"received": False, "count": 0, "monotonic_at": None,
                                "payload": None, "error": None} for name in TOPICS}
        self.expression_path: Path | None = None
        self.expression_version = 0
        self.audio_path: Path | None = None
        self.audio_version = 0
        self.agent_perception: dict | None = None
        self.agent_decision: dict | None = None
        self.agent_output: dict | None = None
        self.agent_api_error: str | None = "waiting for Agent API"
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
            physical, model, transition = ears_to_model(payload)
            with self.lock:
                self.ears_physical = physical; self.joints.update(model)
                self.ear_transition_seconds = transition; self._channel("ears", payload)
        except Exception as error:
            with self.lock:
                self._channel("ears", payload, f"{type(error).__name__}: {error}")

    def update_display(self, payload: str) -> None:
        try:
            command, _, argument = payload.strip().partition(" ")
            if command.lower() == "clear":
                path = None
            elif command.lower() == "image" and argument:
                path = resolve_asset(self.action_root, argument, ".png")
            else:
                raise ValueError("expected 'image <png>' or 'clear'")
            with self.lock:
                self.expression_path = path; self.expression_version += 1
                self._channel("display", payload)
        except Exception as error:
            with self.lock:
                self._channel("display", payload, f"{type(error).__name__}: {error}")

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
                     output: dict | None, error: str | None) -> None:
        with self.lock:
            if perception is not None: self.agent_perception = perception
            if decision is not None: self.agent_decision = decision
            if output is not None: self.agent_output = output
            self.agent_api_error = error

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self.lock:
            touch_input = self._touch_value_locked(now)
            channels = {}
            for name, value in self.channels.items():
                item = dict(value)
                item["topic"] = TOPICS[name]
                item["age_seconds"] = (None if value["monotonic_at"] is None
                                       else round(max(0.0, now - value["monotonic_at"]), 3))
                item["fresh"] = item["age_seconds"] is not None and item["age_seconds"] < 1.5
                channels[name] = item
            return {
                "schema_version": 1, "updated_at": time.time(),
                "joint_names": list(JOINT_NAMES),
                "targets": [self.joints[name] for name in JOINT_NAMES],
                "physical_inputs": {"body_rad": dict(self.body_physical),
                                    "ears_degree": dict(self.ears_physical),
                                    "ear_transition_seconds": self.ear_transition_seconds},
                "touch_input": touch_input,
                "channels": channels,
                "expression": {"active": self.expression_path is not None,
                               "name": self.expression_path.name if self.expression_path else None,
                               "version": self.expression_version,
                               "url": f"/api/expression?v={self.expression_version}" if self.expression_path else None},
                "audio": {"active": self.audio_path is not None,
                          "name": self.audio_path.name if self.audio_path else None,
                          "version": self.audio_version,
                          "url": f"/api/audio?v={self.audio_version}" if self.audio_path else None,
                          "host_playback": self.audio_player.enabled,
                          "error": self.audio_player.error},
                "agent": {"perception": self.agent_perception, "decision": self.agent_decision,
                          "output": self.agent_output, "error": self.agent_api_error},
            }


def create_ros_node(state: SimulationState):
    from rclpy.node import Node
    from std_msgs.msg import String

    class OutputReceiver(Node):
        def __init__(self):
            super().__init__("bangboo_web_simulation_receiver")
            self.create_subscription(String, TOPICS["body"], lambda msg: state.update_body(msg.data), 10)
            self.create_subscription(String, TOPICS["ears"], lambda msg: state.update_ears(msg.data), 10)
            self.create_subscription(String, TOPICS["display"], lambda msg: state.update_display(msg.data), 10)
            self.create_subscription(String, TOPICS["speaker"], lambda msg: state.update_speaker(msg.data), 10)
            self.touch_publisher = self.create_publisher(String, TOUCH_INPUT_TOPIC, 10)
            self.create_timer(0.05, self._publish_touch_input)

        def _publish_touch_input(self):
            message = String()
            message.data = json.dumps(state.physical_input_payload(), ensure_ascii=False,
                                      separators=(",", ":"))
            self.touch_publisher.publish(message)

    return OutputReceiver()


class AgentApiPoller:
    def __init__(self, state: SimulationState, base_url: str, stopping):
        self.state, self.base_url, self.stopping = state, base_url.rstrip("/"), stopping

    @staticmethod
    def _get(url: str) -> dict:
        request = Request(url, headers={"Accept": "application/json"})
        with urlopen(request, timeout=0.35) as response:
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
    """Fetch each Agent frame once and fan it out to all browser clients."""

    def __init__(self, context, base_url: str):
        self.context = context
        self.url = f"{base_url.rstrip('/')}/api/v1/vision-frame"

    def run(self) -> None:
        last_captured_at = None
        while not self.context.stopping:
            try:
                request = Request(self.url, headers={"Accept": "image/jpeg"})
                with urlopen(request, timeout=0.55) as response:
                    frame = response.read(2_500_001)
                    if len(frame) > 2_500_000:
                        raise ValueError("vision frame exceeds 2.5 MB")
                    captured_at = response.headers.get("X-Bangboo-Captured-At")
                captured_at = captured_at or f"{time.time():.6f}"
                if captured_at != last_captured_at:
                    self.context.update_vision(frame, captured_at, None)
                    last_captured_at = captured_at
            except Exception as error:
                self.context.update_vision(None, None, f"{type(error).__name__}: {error}")
            for _ in range(5):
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

    def update_vision(self, frame: bytes | None, captured_at: str | None,
                      error: str | None) -> None:
        with self.vision_condition:
            if frame is not None:
                self.vision_frame = frame
                self.vision_captured_at = captured_at
            self.vision_error = error
            self.vision_condition.notify_all()

    def vision_snapshot(self) -> tuple[bytes | None, str | None, str | None]:
        with self.vision_condition:
            return self.vision_frame, self.vision_captured_at, self.vision_error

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
        if path not in {"/api/state", "/api/vision-stream"}:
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
        if captured_at:
            self.send_header("X-Bangboo-Captured-At", captured_at)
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
            headers = (boundary.join((b"--", b"\r\n")) +
                       b"Content-Type: image/jpeg\r\n" +
                       f"Content-Length: {len(frame)}\r\n".encode("ascii") +
                       b"X-Bangboo-Captured-At: " + stamp + b"\r\n\r\n")
            try:
                self.wfile.write(headers); self.wfile.write(frame); self.wfile.write(b"\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            previous = captured_at

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/state":
            self._json(HTTPStatus.OK, self.context.state.snapshot()); return
        if path == "/healthz":
            state = self.context.state.snapshot()
            fresh = state["channels"]["body"]["fresh"] and state["channels"]["ears"]["fresh"]
            self._json(HTTPStatus.OK if fresh else HTTPStatus.SERVICE_UNAVAILABLE,
                       {"ok": fresh, "channels": state["channels"]}); return
        if path == "/api/expression":
            with self.context.state.lock: asset = self.context.state.expression_path
            self._asset(asset, "image/png"); return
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
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8890)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-host-audio", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    web_root, action_root = Path(args.web_root).resolve(), Path(args.action_root).resolve()
    if not (web_root / "index.html").is_file():
        raise SystemExit(f"web build not found: {web_root / 'index.html'}")
    if not action_root.is_dir():
        raise SystemExit(f"action library not found: {action_root}")

    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    audio = HostAudioPlayer(not args.no_host_audio)
    state = SimulationState(action_root, audio)
    context = WebContext(state, args.agent_api)
    rclpy.init(args=None)
    node = create_ros_node(state)
    executor = SingleThreadedExecutor(); executor.add_node(node)
    ros_thread = threading.Thread(target=executor.spin, name="ros2-receiver", daemon=True)
    ros_thread.start()
    poller = AgentApiPoller(state, args.agent_api, lambda: context.stopping)
    poller_thread = threading.Thread(target=poller.run, name="agent-api-poller", daemon=True)
    poller_thread.start()
    vision_poller = AgentVisionPoller(context, args.agent_api)
    vision_thread = threading.Thread(target=vision_poller.run, name="agent-vision-poller", daemon=True)
    vision_thread.start()
    handler = partial(SimulationHandler, directory=str(web_root))
    httpd = ThreadingHTTPServer((args.host, args.port), handler); httpd.timeout = 0.25
    httpd.context = context

    def request_stop(*_args) -> None:
        context.stop()

    signal.signal(signal.SIGINT, request_stop); signal.signal(signal.SIGTERM, request_stop)
    url = f"http://{args.host}:{args.port}"
    print(f"[simulation] web={url}", flush=True)
    print("[simulation] receiving " + ", ".join(TOPICS.values()), flush=True)
    print(f"[simulation] publishing touch input {TOUCH_INPUT_TOPIC}", flush=True)
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        while not context.stopping:
            httpd.handle_request()
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN)
        context.stop(); httpd.server_close(); audio.stop()
        executor.shutdown(timeout_sec=1.0); node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
        ros_thread.join(timeout=1.0); poller_thread.join(timeout=1.0); vision_thread.join(timeout=1.0)
        print("[simulation] stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
