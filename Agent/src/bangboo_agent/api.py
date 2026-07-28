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
        self.wfile.write(payload)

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
            if frame is None:
                self._reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "video_not_ready"})
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(frame)))
            self.send_header("Cache-Control", "no-store, max-age=0")
            if captured_at is not None:
                self.send_header("X-Bangboo-Captured-At", f"{captured_at:.6f}")
            self.end_headers()
            self.wfile.write(frame)
            return
        endpoints = {
            "/api/v1/perception": "perception_snapshot.json",
            "/api/v1/decision": "decision_snapshot.json",
            "/api/v1/output": "output_snapshot.json",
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
    state_path = config.get("_instance", {}).get("state_path")
    server.instance_state_path = Path(state_path) if state_path else None
    server.asset_summary = ActionLibrary(config["paths"]["action_library"]).summary()
    server.video_lock = threading.Lock()
    server.video_frame = None
    server.video_captured_at = None
    try:
        while not stop_event.is_set():
            if video_queue is not None:
                while True:
                    try:
                        captured_at, frame = video_queue.get_nowait()
                    except Empty:
                        break
                    with server.video_lock:
                        server.video_captured_at = float(captured_at)
                        server.video_frame = frame
            server.handle_request()
    finally:
        server.server_close()
