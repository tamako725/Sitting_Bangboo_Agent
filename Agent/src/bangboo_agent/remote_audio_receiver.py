from __future__ import annotations

from copy import deepcopy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import os
from pathlib import Path
import time
from urllib.parse import urlparse

from .ipc import put_latest
from .state_io import atomic_write_json


class RemoteAudioReceiver(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, config: dict, output_queue):
        host = str(config.get("host", "127.0.0.1"))
        port = int(config.get("port", 8879))
        super().__init__((host, port), RemoteAudioHandler)
        self.output_queue = output_queue
        self.allowed_source = str(config.get("allowed_source", "orin"))
        self.max_body_bytes = max(1024, int(config.get("max_body_bytes", 65536)))
        self.snapshot = Path(str(config.get("snapshot", "runtime/remote_audio_snapshot.json")))
        token_env = str(config.get("token_env", "BANGBOO_AUDIO_TOKEN"))
        self.token = os.environ.get(token_env, "")
        if not self.token:
            self.server_close()
            raise ValueError(f"remote audio token environment variable is not set: {token_env}")
        self.active_session: str | None = None
        self.sequences: dict[str, int] = {}
        self.retired_sessions: set[str] = set()

    def accept_payload(self, payload: dict) -> tuple[int, dict]:
        required = {"source", "session_id", "sequence", "captured_at", "state", "event_counters"}
        if not isinstance(payload, dict) or not required <= payload.keys():
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_schema"}
        source = payload.get("source")
        session = payload.get("session_id")
        sequence = payload.get("sequence")
        state = payload.get("state")
        counters = payload.get("event_counters")
        captured_at = payload.get("captured_at")
        if (
            source != self.allowed_source
            or not isinstance(session, str) or not session or len(session) > 128
            or not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 1
            or not isinstance(captured_at, (int, float)) or isinstance(captured_at, bool)
            or not isinstance(state, dict) or not isinstance(counters, dict)
        ):
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_schema"}
        if session in self.retired_sessions:
            return HTTPStatus.CONFLICT, {
                "error": "retired_session",
                "last_sequence": self.sequences.get(session, sequence),
            }
        if self.active_session is not None and session != self.active_session:
            self.retired_sessions.add(self.active_session)
        previous = self.sequences.get(session, -1)
        if sequence <= previous:
            return HTTPStatus.CONFLICT, {
                "error": "stale_or_duplicate_sequence", "last_sequence": previous,
            }
        self.active_session = session
        self.sequences[session] = sequence
        now = time.time()
        received = {
            "state": deepcopy(state),
            "event_counters": deepcopy(counters),
            "meta": {
                "line": "C",
                "status": "ok",
                "source": source,
                "transport": "ethernet_http",
                "session_id": session,
                "sequence": sequence,
                "captured_at": float(captured_at),
                "received_at": now,
                "monotonic_at": time.monotonic(),
            },
        }
        put_latest(self.output_queue, received)
        atomic_write_json(self.snapshot, received)
        return HTTPStatus.ACCEPTED, {
            "ok": True, "session_id": session, "sequence": sequence,
        }


class RemoteAudioHandler(BaseHTTPRequestHandler):
    server_version = "BangbooRemoteAudio/1"

    def log_message(self, _format: str, *_args) -> None:
        return

    def reply(self, status: int, value: dict) -> None:
        body = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if urlparse(self.path).path != "/healthz":
            self.reply(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        self.reply(HTTPStatus.OK, {
            "ok": True,
            "service": "bangboo-remote-audio-input",
            "active_session": self.server.active_session,
            "last_sequence": self.server.sequences.get(self.server.active_session),
        })

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/v1/perception/audio":
            self.reply(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        content_length = self.headers.get("Content-Length", "")
        try:
            length = int(content_length)
        except ValueError:
            self.reply(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
            return
        if length < 1 or length > self.server.max_body_bytes:
            self.reply(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "body_too_large"})
            return
        supplied = self.headers.get("Authorization", "").removeprefix("Bearer ")
        if not hmac.compare_digest(supplied, self.server.token):
            self.reply(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
            return
        if self.headers.get_content_type() != "application/json":
            self.reply(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "content_type"})
            return
        try:
            payload = json.loads(self.rfile.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.reply(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
            return
        status, response = self.server.accept_payload(payload)
        self.reply(status, response)


def remote_audio_receiver_worker(config: dict, output_queue, stop_event) -> None:
    server = RemoteAudioReceiver(config, output_queue)
    server.timeout = 0.1
    print(
        f"Remote audio input listening on {server.server_address[0]}:"
        f"{server.server_address[1]} source={server.allowed_source}",
        flush=True,
    )
    try:
        while not stop_event.is_set():
            server.handle_request()
    finally:
        server.server_close()
