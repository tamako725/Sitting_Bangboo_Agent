from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Empty
import threading
import time
from urllib.parse import urlparse

from .motion import ActionLibrary
from .remote_vision_receiver import RemoteVisionError, RemoteVisionReceiver
from .state_io import read_json


REMOTE_VISION_PATH = "/api/v1/perception/vision"


def _reject_json_constant(value: str):
    raise ValueError(f"non-finite JSON number: {value}")


def _unique_json_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


class StateApiHandler(BaseHTTPRequestHandler):
    server_version = "BangbooAgentState/1"

    def log_message(self, format: str, *args) -> None:
        return

    def _reply(self, status: int, value: dict) -> None:
        payload = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        runtime: Path = self.server.runtime  # type: ignore[attr-defined]
        if path == "/healthz":
            output = read_json(runtime / "output_snapshot.json", {}) or {}
            age = time.monotonic() - float(output.get("monotonic_at", 0.0))
            instance_path = getattr(self.server, "instance_state_path", None)
            instance = read_json(instance_path, {}) if instance_path else {}
            heartbeat_age = (
                time.monotonic() - float(instance["heartbeat_monotonic"])
                if instance and "heartbeat_monotonic" in instance
                else None
            )
            identity_ok = (
                True
                if not instance_path
                else bool(instance)
                and instance.get("status") == "running"
                and heartbeat_age is not None
                and heartbeat_age < 2.5
                and output.get("instance_id") == instance.get("instance_id")
            )
            healthy = bool(output) and age < 2.0 and identity_ok
            self._reply(
                HTTPStatus.OK if healthy else HTTPStatus.SERVICE_UNAVAILABLE,
                {
                    "ok": healthy,
                    "service": "bangboo-agent",
                    "instance_id": instance.get("instance_id"),
                    "pid": instance.get("pid"),
                    "mode_id": instance.get("mode_id"),
                    "instance_status": instance.get("status"),
                    "output_age_seconds": round(age, 3) if output else None,
                    "instance_heartbeat_age_seconds": (
                        round(heartbeat_age, 3)
                        if heartbeat_age is not None
                        else None
                    ),
                },
            )
            return
        if path == "/api/v1/vision-frame":
            lock = getattr(self.server, "video_lock", None)
            if lock is None:
                self._reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "video_not_configured"})
                return
            with lock:
                frame = getattr(self.server, "video_frame", None)
                captured_at = getattr(self.server, "video_captured_at", None)
                sequence = getattr(self.server, "video_sequence", None)
                received_monotonic = getattr(self.server, "video_received_monotonic", None)
            if frame is None:
                self._reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "video_not_ready"})
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(frame)))
            self.send_header("Cache-Control", "no-store, max-age=0")
            age = (
                max(0.0, time.monotonic() - received_monotonic)
                if received_monotonic is not None else None
            )
            stale = age is not None and age > getattr(self.server, "video_stale_seconds", 2.0)
            if captured_at is not None:
                self.send_header("X-Bangboo-Captured-At", f"{captured_at:.6f}")
            if sequence is not None:
                self.send_header("X-Bangboo-Frame-Sequence", str(sequence))
            if age is not None:
                self.send_header("X-Bangboo-Frame-Age", f"{age:.3f}")
            self.send_header("X-Bangboo-Frame-Stale", "true" if stale else "false")
            self.end_headers()
            try:
                self.wfile.write(frame)
            except (BrokenPipeError, ConnectionResetError):
                return
            return
        endpoints = {
            "/api/v1/perception": "perception_snapshot.json",
            "/api/v1/decision": "decision_snapshot.json",
            "/api/v1/output": "output_snapshot.json",
            "/api/v1/ear-output": "ear_output_snapshot.json",
        }
        if path in endpoints:
            value = read_json(runtime / endpoints[path])
            self._reply(HTTPStatus.OK if value is not None else HTTPStatus.NOT_FOUND,
                        value if value is not None else {"error": "state_not_ready"})
            return
        if path == "/api/v1/actions":
            self._reply(HTTPStatus.OK, {"actions": self.server.asset_summary})  # type: ignore[attr-defined]
            return
        self._reply(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == REMOTE_VISION_PATH:
            self._post_remote_vision()
            return
        self._reply(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def _post_remote_vision(self) -> None:
        receiver = getattr(self.server, "remote_vision_receiver", None)
        if receiver is None:
            self._reply(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": "remote_vision_not_configured"},
            )
            return
        if not receiver.authenticated(self.headers.get("Authorization")):
            payload = b'{"error":"unauthorized"}'
            self.send_response(HTTPStatus.UNAUTHORIZED)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("WWW-Authenticate", "Bearer")
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        if self.headers.get_content_type() != "application/json":
            self._reply(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                {"error": "unsupported_media_type"},
            )
            return
        raw_length = self.headers.get("Content-Length")
        try:
            content_length = int(raw_length) if raw_length is not None else -1
        except ValueError:
            content_length = -1
        if content_length <= 0:
            self._reply(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
            return
        maximum = int(getattr(self.server, "remote_vision_max_body", 262144))
        if content_length > maximum:
            self._reply(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": "body_too_large"},
            )
            return
        body = self.rfile.read(content_length)
        if len(body) != content_length:
            self._reply(HTTPStatus.BAD_REQUEST, {"error": "incomplete_body"})
            return
        try:
            request = json.loads(
                body.decode("utf-8"),
                parse_constant=_reject_json_constant,
                object_pairs_hook=_unique_json_object,
            )
            response = receiver.accept(request)
        except RemoteVisionError as error:
            self._reply(error.status, error.response())
            return
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            self._reply(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
            return
        self._reply(HTTPStatus.ACCEPTED, response)


def api_worker(config: dict, stop_event, video_queue=None) -> None:
    api = config["api"]
    server = ThreadingHTTPServer((api["host"], int(api["port"])), StateApiHandler)
    server.timeout = 0.05
    server.runtime = Path(config["paths"]["runtime"])
    state_path = config.get("_instance", {}).get("state_path")
    server.instance_state_path = Path(state_path) if state_path else None
    server.asset_summary = ActionLibrary(config["paths"]["action_library"]).summary()
    server.video_lock = threading.Lock()
    server.video_frame = None
    server.video_captured_at = None
    server.video_sequence = None
    server.video_received_monotonic = None
    server.video_performance = None
    server.video_stale_seconds = max(0.1, float(api.get("video_stale_seconds", 2.0)))
    remote = config.get("remote_vision_input", {})
    server.remote_vision_receiver = (
        RemoteVisionReceiver(remote) if remote.get("enabled", False) else None
    )
    server.remote_vision_max_body = int(remote.get("max_body_bytes", 262144))
    try:
        while not stop_event.is_set():
            if video_queue is not None:
                while True:
                    try:
                        packet = video_queue.get_nowait()
                    except Empty:
                        break
                    if isinstance(packet, dict):
                        captured_at = packet.get("captured_at")
                        frame = packet.get("frame")
                        sequence = packet.get("sequence")
                        performance = packet.get("performance")
                    else:
                        captured_at, frame = packet
                        sequence = None
                        performance = None
                    with server.video_lock:
                        server.video_captured_at = float(captured_at)
                        server.video_frame = frame
                        server.video_sequence = sequence
                        server.video_performance = performance
                        server.video_received_monotonic = time.monotonic()
            server.handle_request()
    finally:
        server.server_close()
