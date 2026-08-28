from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import threading
import time

import pytest

from bangboo_agent.adapters.remote_vision_sender import RemoteVisionSender


def _state(*, present: bool = True, track: str = "primary:1") -> dict:
    return {
        "person_present": present,
        "primary_user_detected": present,
        "primary_user_track_id": track if present else "none",
        "face_emotion": "happy" if present else "unknown",
        "eye_contact": present,
        "gesture": "wave" if present else "none",
        "hand_gesture": "Open_Palm" if present else "none",
        "distance_trend": "stable" if present else "unknown",
        "distance_level": "near" if present else "unknown",
        "face_target_screen": {"x_normalized": -0.2} if present else None,
        "identity": {"status": "known", "profile_revision": 3},
        "meta": {
            "status": "ok",
            "error": None,
            "captured_at": 1234.5,
            "monotonic_at": 456.7,
            "frame_ref": {
                "stream_session_id": "pi-camera-test",
                "frame_id": 12,
                "video_pts": 54000,
                "video_time_base_num": 1,
                "video_time_base_den": 90000,
            },
            "performance": {"yolo_fps": 19.2, "vision_total_ms": 5.4},
        },
    }


def _server():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            return

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append((self.path, self.headers, payload))
            previous = self.server.sequences.get(payload["session_id"], -1)
            if payload["sequence"] <= previous:
                status = HTTPStatus.CONFLICT
                body = {"error": "stale_or_duplicate_sequence", "last_sequence": previous}
            else:
                self.server.sequences[payload["session_id"]] = payload["sequence"]
                status = HTTPStatus.ACCEPTED
                body = {"ok": True, "sequence": payload["sequence"]}
            encoded = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests = []
    server.sequences = {}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _config(server, **overrides):
    value = {
        "enabled": True,
        "endpoint": f"http://127.0.0.1:{server.server_port}/api/v1/perception/vision",
        "token_env": "BANGBOO_VISION_TOKEN_TEST",
        "source": "orin",
        "publish_fps": 100.0,
        "request_timeout_seconds": 0.5,
        "retry_seconds": 0.05,
    }
    value.update(overrides)
    return value


def test_posts_structured_vision_state_with_auth(monkeypatch, tmp_path):
    server, thread = _server()
    monkeypatch.setenv("BANGBOO_VISION_TOKEN_TEST", "test-secret")
    snapshot_path = tmp_path / "remote_vision_output_snapshot.json"
    sender = RemoteVisionSender(_config(
        server, snapshot=str(snapshot_path), metrics_snapshot_fps=100.0
    ))
    try:
        assert sender.start() is True
        sender.submit(_state())
        deadline = time.monotonic() + 2.0
        while not server.requests and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.requests
        path, headers, payload = server.requests[0]
        assert path == "/api/v1/perception/vision"
        assert headers["Authorization"] == "Bearer test-secret"
        assert payload["source"] == "orin"
        assert payload["session_id"] == sender.session_id
        assert payload["sequence"] == 1
        assert payload["captured_at"] == 1234.5
        assert payload["monotonic_at"] == 456.7
        assert payload["frame_ref"] == _state()["meta"]["frame_ref"]
        assert payload["state"]["person_present"] is True
        assert payload["state"]["meta"]["status"] == "ok"
        assert payload["state"]["meta"]["inference_ms"] == 5.4
        assert "performance" not in payload["state"]["meta"]
        assert "captured_at" not in payload["state"]["meta"]
        deadline = time.monotonic() + 2.0
        metrics = {}
        while time.monotonic() < deadline:
            if snapshot_path.exists():
                metrics = json.loads(snapshot_path.read_text(encoding="utf-8"))
                if metrics.get("connection_state") == "ok":
                    break
            time.sleep(0.01)
        assert metrics["connection_state"] == "ok"
        assert metrics["sent"] == 1
        assert metrics["last_acked_sequence"] == 1
        assert metrics["pending_sequence"] is None
        assert metrics["last_http_status"] == HTTPStatus.ACCEPTED
        assert metrics["retry_count"] == 0
        assert metrics["consecutive_failures"] == 0
        assert metrics["last_success_at"] is not None
        assert metrics["last_error"] is None
    finally:
        sender.close()
        server.shutdown(); server.server_close(); thread.join(timeout=1.0)


def test_duplicate_sequence_is_acknowledged(monkeypatch):
    server, thread = _server()
    sender = RemoteVisionSender(_config(server))
    sender.token = "test-secret"
    payload = {
        "source": "orin", "session_id": sender.session_id, "sequence": 7,
        "captured_at": 1.0, "monotonic_at": 2.0, "state": {},
    }
    try:
        assert sender._send(payload) is True
        assert sender._send(payload) is True
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=1.0)


def test_requires_token_only_when_enabled(monkeypatch):
    monkeypatch.delenv("BANGBOO_VISION_TOKEN_TEST", raising=False)
    assert RemoteVisionSender({"enabled": False}).start() is False
    sender = RemoteVisionSender({
        "enabled": True,
        "endpoint": "http://127.0.0.1:18765/api/v1/perception/vision",
        "token_env": "BANGBOO_VISION_TOKEN_TEST",
    })
    with pytest.raises(ValueError, match="environment variable is not set"):
        sender.start()


def test_throttles_unchanged_heartbeats_but_keeps_state_changes(monkeypatch):
    server, thread = _server()
    monkeypatch.setenv("BANGBOO_VISION_TOKEN_TEST", "test-secret")
    sender = RemoteVisionSender(_config(server, publish_fps=0.1))
    try:
        assert sender.start() is True
        sender.submit(_state(present=True))
        sender.submit(_state(present=True))
        sender.submit(_state(present=False))
        assert sender.sequence == 2
    finally:
        sender.close()
        server.shutdown(); server.server_close(); thread.join(timeout=1.0)


def test_equal_rate_heartbeat_does_not_quantize_to_half_rate(monkeypatch):
    sender = RemoteVisionSender({"enabled": True, "publish_fps": 20.0})
    sender.thread = threading.current_thread()
    timestamps = iter((100.0, 100.049, 100.099))
    monkeypatch.setattr(time, "monotonic", lambda: next(timestamps))
    try:
        sender.submit(_state())
        sender.submit(_state())
        sender.submit(_state())
        assert sender.sequence == 3
    finally:
        sender.thread = None


def test_latest_only_replacement_is_counted(monkeypatch):
    server, thread = _server()
    monkeypatch.setenv("BANGBOO_VISION_TOKEN_TEST", "test-secret")
    sender = RemoteVisionSender(_config(server))
    sender.thread = threading.current_thread()
    try:
        sender.submit(_state(present=True, track="one"))
        sender.submit(_state(present=True, track="two"))
        metrics = sender.snapshot()
        assert metrics["submitted"] == 2
        assert metrics["replaced_frames"] == 1
        assert metrics["pending_sequence"] == 2
    finally:
        sender.thread = None
        server.shutdown(); server.server_close(); thread.join(timeout=1.0)


def test_network_failures_update_retry_metrics(monkeypatch, tmp_path):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    listener.close()
    monkeypatch.setenv("BANGBOO_VISION_TOKEN_TEST", "test-secret")
    snapshot_path = tmp_path / "remote_vision_output_snapshot.json"
    sender = RemoteVisionSender({
        "enabled": True,
        "endpoint": f"http://127.0.0.1:{port}/api/v1/perception/vision",
        "token_env": "BANGBOO_VISION_TOKEN_TEST",
        "request_timeout_seconds": 0.1,
        "retry_seconds": 0.05,
        "snapshot": str(snapshot_path),
        "metrics_snapshot_fps": 100.0,
    })
    try:
        sender.start()
        sender.submit(_state())
        deadline = time.monotonic() + 2.0
        while sender.snapshot()["retry_count"] < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        metrics = sender.snapshot()
        assert metrics["connection_state"] == "error"
        assert metrics["retry_count"] >= 1
        assert metrics["consecutive_failures"] >= 1
        assert metrics["pending_sequence"] == 1
        assert metrics["last_success_at"] is None
        assert metrics["last_error"]
    finally:
        sender.close()
