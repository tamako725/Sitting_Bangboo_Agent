from __future__ import annotations

from copy import deepcopy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time
from urllib.parse import urlparse

from .ipc import drain_latest


class LocalAudioMonitor(ThreadingHTTPServer):
    """Loopback-only read API for the states produced by the local ASR worker."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, config: dict):
        host = str(config.get("host", "127.0.0.1"))
        if host not in {"127.0.0.1", "::1", "localhost"}:
            raise ValueError("local audio monitor must bind to a loopback address")
        port = int(config.get("port", 8877))
        super().__init__((host, port), LocalAudioMonitorHandler)
        self.latest: dict | None = None
        self.sequence = 0

    def update(self, value: dict) -> None:
        self.sequence += 1
        latest = deepcopy(value)
        meta = latest.setdefault("meta", {})
        meta.update({
            "transport": "local_memory",
            "local_monitor_sequence": self.sequence,
            "monitored_at": time.time(),
        })
        self.latest = latest

    def snapshot(self) -> dict | None:
        return deepcopy(self.latest)


class LocalAudioMonitorHandler(BaseHTTPRequestHandler):
    server_version = "BangbooLocalAudio/1"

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
        path = urlparse(self.path).path
        latest = self.server.snapshot()
        if path == "/healthz":
            monitored_at = (latest or {}).get("meta", {}).get("monitored_at")
            age = max(0.0, time.time() - float(monitored_at)) if monitored_at else None
            self.reply(HTTPStatus.OK, {
                "ok": latest is not None,
                "service": "bangboo-local-audio-monitor",
                "latest_sequence": self.server.sequence or None,
                "latest_age_seconds": round(age, 3) if age is not None else None,
            })
            return
        if path == "/api/v1/perception/audio":
            if latest is None:
                self.reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "audio_state_unavailable"})
            else:
                self.reply(HTTPStatus.OK, latest)
            return
        self.reply(HTTPStatus.NOT_FOUND, {"error": "not_found"})


def local_audio_monitor_worker(config: dict, input_queue, stop_event) -> None:
    server = LocalAudioMonitor(config)
    server.timeout = 0.05
    print(
        f"Local audio monitor listening on http://{server.server_address[0]}:"
        f"{server.server_address[1]}/api/v1/perception/audio",
        flush=True,
    )
    latest = None
    try:
        while not stop_event.is_set():
            value = drain_latest(input_queue, latest)
            if value is not latest:
                latest = value
                server.update(value)
            server.handle_request()
    finally:
        server.server_close()
