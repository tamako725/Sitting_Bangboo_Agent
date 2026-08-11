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
from .state_io import read_json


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

    def _vision_stream(self) -> None:
        condition = getattr(self.server, "video_condition", None)
        if condition is None:
            self._reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "video_not_configured"})
            return
        with condition:
            if getattr(self.server, "video_frame", None) is None:
                self._reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "video_not_ready"})
                return
        boundary = b"bangboo-frame"
        self.send_response(HTTPStatus.OK)
        self.send_header(
            "Content-Type",
            f"multipart/x-mixed-replace; boundary={boundary.decode('ascii')}",
        )
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        last_sequence = object()
        try:
            while True:
                with condition:
                    condition.wait_for(
                        lambda: getattr(self.server, "video_sequence", None)
                        != last_sequence,
                        timeout=1.0,
                    )
                    frame = getattr(self.server, "video_frame", None)
                    sequence = getattr(self.server, "video_sequence", None)
                    captured_at = getattr(self.server, "video_captured_at", None)
                if frame is None or sequence == last_sequence:
                    continue
                last_sequence = sequence
                headers = [
                    b"--" + boundary,
                    b"Content-Type: image/jpeg",
                    f"Content-Length: {len(frame)}".encode("ascii"),
                    f"X-Bangboo-Frame-Sequence: {sequence}".encode("ascii"),
                ]
                if captured_at is not None:
                    headers.append(
                        f"X-Bangboo-Captured-At: {captured_at:.6f}".encode("ascii")
                    )
                self.wfile.write(b"\r\n".join(headers) + b"\r\n\r\n")
                self.wfile.write(frame)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        runtime: Path = self.server.runtime  # type: ignore[attr-defined]
        if path == "/healthz":
            output = read_json(runtime / "output_snapshot.json", {}) or {}
            instance_path = getattr(
                self.server, "instance_state_path", runtime / "agent_instance.json"
            )
            instance = read_json(instance_path, {}) or {}
            remote_vision = read_json(
                runtime / "remote_vision_output_snapshot.json", {}
            ) or {}
            age = time.monotonic() - float(output.get("monotonic_at", 0.0))
            same_instance = (
                not instance
                or output.get("instance_id") == instance.get("instance_id")
            )
            healthy = bool(output) and age < 2.0 and same_instance
            self._reply(HTTPStatus.OK if healthy else HTTPStatus.SERVICE_UNAVAILABLE,
                        {"ok": healthy,
                         "service": "bangboo-agent",
                         "instance_id": instance.get("instance_id"),
                         "mode_id": instance.get("mode_id"),
                         "output_age_seconds": round(age, 3) if output else None,
                         "remote_vision_output": remote_vision})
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
        if path == "/api/v1/vision-stream":
            self._vision_stream()
            return
        endpoints = {
            "/api/v1/perception": "perception_snapshot.json",
            "/api/v1/decision": "decision_snapshot.json",
            "/api/v1/output": "output_snapshot.json",
            "/api/v1/remote-vision-output": "remote_vision_output_snapshot.json",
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


def api_worker(config: dict, stop_event, video_queue=None) -> None:
    api = config["api"]
    server = ThreadingHTTPServer((api["host"], int(api["port"])), StateApiHandler)
    server.timeout = 0.05
    server.runtime = Path(config["paths"]["runtime"])
    server.asset_summary = ActionLibrary(config["paths"]["action_library"]).summary()
    server.video_lock = threading.Lock()
    server.video_condition = threading.Condition(server.video_lock)
    server.video_frame = None
    server.video_captured_at = None
    server.video_sequence = None
    server.video_received_monotonic = None
    server.video_performance = None
    server.video_stale_seconds = max(0.1, float(api.get("video_stale_seconds", 2.0)))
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
                    with server.video_condition:
                        server.video_captured_at = float(captured_at)
                        server.video_frame = frame
                        server.video_sequence = sequence
                        server.video_performance = performance
                        server.video_received_monotonic = time.monotonic()
                        server.video_condition.notify_all()
            server.handle_request()
    finally:
        server.server_close()
