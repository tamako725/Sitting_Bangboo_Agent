from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import os
from pathlib import Path
from queue import Empty
import threading
import time
from urllib.parse import urlparse

from .ipc import put_latest
from .decision_engine import ACTION_NAMES
from .motion import ActionLibrary
from .state_io import read_json


REMOTE_AUDIO_PATH = "/api/v1/perception/audio"


def normalize_remote_audio(payload: object, received_at: float | None = None) -> tuple[dict, tuple[str, str], int]:
    if not isinstance(payload, dict):
        raise ValueError("payload_must_be_an_object")
    source = payload.get("source", "remote_pc")
    session = payload.get("session_id", "default")
    sequence = payload.get("sequence")
    state = payload.get("state")
    counters = payload.get("event_counters", {})
    if not isinstance(source, str) or not source or len(source) > 64:
        raise ValueError("invalid_source")
    if not isinstance(session, str) or not session or len(session) > 128:
        raise ValueError("invalid_session_id")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
        raise ValueError("invalid_sequence")
    if not isinstance(state, dict):
        raise ValueError("state_must_be_an_object")
    if not isinstance(counters, dict):
        raise ValueError("event_counters_must_be_an_object")

    safe_state = dict(state)
    for field in ("asr_text", "speech_emotion", "keyword", "semantic_intent",
                  "asr_status", "asr_error", "recognizer"):
        value = safe_state.get(field)
        if value is not None and (not isinstance(value, str) or len(value) > 4096):
            raise ValueError(f"invalid_{field}")
    for field in ("speech_detected", "beat_detected"):
        value = safe_state.get(field)
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"invalid_{field}")
    safe_counters = {}
    for field in ("loud_noise", "keyword_just_detected", "command_stop_just_detected",
                  "environmental_play_just_detected"):
        value = counters.get(field, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"invalid_{field}")
        safe_counters[field] = value

    now = time.monotonic() if received_at is None else float(received_at)
    captured_at = payload.get("captured_at", time.time())
    if isinstance(captured_at, bool) or not isinstance(captured_at, (int, float)):
        raise ValueError("invalid_captured_at")
    safe_state.setdefault("recognizer", "remote_silero_sensevoice_bge")
    safe_state.setdefault("asr_status", "ready")
    value = {
        "state": safe_state,
        "event_counters": safe_counters,
        "meta": {
            "line": "C", "status": "ok", "error": None,
            "source": source, "session_id": session, "sequence": sequence,
            "captured_at": float(captured_at), "monotonic_at": now,
            "received_at": time.time(),
        },
    }
    return value, (source, session), sequence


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
        if path == "/api/v1/action-override":
            try:
                length = int(self.headers.get("Content-Length", ""))
                if length < 2 or length > 1024:
                    raise ValueError("invalid_content_length")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                action_code = payload.get("action_code")
                if action_code is not None:
                    assets = self.server.asset_summary.get(action_code)  # type: ignore[attr-defined]
                    if not isinstance(action_code, str) or not assets or not assets.get("playable"):
                        raise ValueError("action_not_playable")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
                self._reply(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                return
            command = {
                "command_id": time.monotonic_ns(),
                "action_code": action_code,
            }
            put_latest(self.server.action_command_queue, command)  # type: ignore[attr-defined]
            self._reply(HTTPStatus.ACCEPTED, {
                "ok": True,
                "mode": "manual" if action_code is not None else "automatic",
                "action_code": action_code,
            })
            return
        if path != REMOTE_AUDIO_PATH:
            self._reply(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        if not getattr(self.server, "remote_audio_enabled", False):
            self._reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "remote_audio_disabled"})
            return
        expected = getattr(self.server, "remote_audio_token", "")
        supplied = self.headers.get("Authorization", "")
        if not expected:
            self._reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "remote_audio_token_not_configured"})
            return
        if not hmac.compare_digest(supplied, f"Bearer {expected}"):
            self._reply(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = -1
        maximum = getattr(self.server, "remote_audio_max_body_bytes", 65536)
        if length < 0 or length > maximum:
            self._reply(HTTPStatus.REQUEST_ENTITY_TOO_LARGE if length > maximum else
                        HTTPStatus.LENGTH_REQUIRED, {"error": "invalid_content_length"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            value, client_key, sequence = normalize_remote_audio(payload)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            self._reply(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        lock = self.server.remote_audio_lock
        with lock:
            previous = self.server.remote_audio_sequences.get(client_key, -1)
            if sequence <= previous:
                self._reply(HTTPStatus.CONFLICT, {
                    "error": "stale_or_duplicate_sequence", "last_sequence": previous,
                })
                return
            put_latest(self.server.audio_queue, value)
            self.server.remote_audio_sequences[client_key] = sequence
        self._reply(HTTPStatus.ACCEPTED, {"ok": True, "sequence": sequence})


def api_worker(
    config: dict, stop_event, video_queue=None, audio_queue=None,
    action_command_queue=None,
) -> None:
    api = config["api"]
    server = ThreadingHTTPServer((api["host"], int(api["port"])), StateApiHandler)
    server.timeout = 0.05
    server.runtime = Path(config["paths"]["runtime"])
    state_path = config.get("_instance", {}).get("state_path")
    server.instance_state_path = Path(state_path) if state_path else None
    server.asset_summary = ActionLibrary(config["paths"]["action_library"]).summary()
    for code, details in server.asset_summary.items():
        details["name"] = ACTION_NAMES.get(code, code)
    server.action_command_queue = action_command_queue
    server.video_lock = threading.Lock()
    server.video_frame = None
    server.video_captured_at = None
    server.video_sequence = None
    server.video_received_monotonic = None
    server.video_performance = None
    server.video_stale_seconds = max(0.1, float(api.get("video_stale_seconds", 2.0)))
    server.audio_queue = audio_queue
    server.remote_audio_enabled = bool(api.get("remote_audio_enabled", False)) and audio_queue is not None
    token_env = str(api.get("remote_audio_token_env", "BANGBOO_AUDIO_TOKEN"))
    server.remote_audio_token = os.environ.get(token_env, "")
    server.remote_audio_max_body_bytes = max(1024, int(api.get("remote_audio_max_body_bytes", 65536)))
    server.remote_audio_lock = threading.Lock()
    server.remote_audio_sequences = {}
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
