from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time

import pytest

from bangboo_agent.adapters.remote_audio_sender import RemoteAudioSender


def _state(text: str = "你好邦布", counter: int = 1) -> dict:
    return {
        "state": {
            "speech_detected": False,
            "asr_text": text,
            "speech_emotion": "happy",
            "semantic_intent": "greeting",
            "semantic_intent_confidence": 0.91,
            "asr_status": "ready",
            "recognizer": "orin_tensorrt_silero_sensevoice_bge",
        },
        "event_counters": {
            "loud_noise": 0,
            "keyword_just_detected": counter,
            "command_stop_just_detected": 0,
            "environmental_play_just_detected": 0,
        },
        "meta": {"captured_at": 1234.5},
    }


def _server():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            return

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            payload = json.loads(self.rfile.read(length))
            self.server.requests.append((self.path, self.headers, payload))
            previous = self.server.sequences.get(payload["session_id"], -1)
            if payload["sequence"] <= previous:
                body = json.dumps({"error": "stale_or_duplicate_sequence",
                                   "last_sequence": previous}).encode()
                self.send_response(HTTPStatus.CONFLICT)
            else:
                self.server.sequences[payload["session_id"]] = payload["sequence"]
                body = json.dumps({"ok": True, "sequence": payload["sequence"]}).encode()
                self.send_response(HTTPStatus.ACCEPTED)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests = []
    server.sequences = {}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _config(server, **overrides):
    value = {
        "enabled": True,
        "endpoint": f"http://127.0.0.1:{server.server_port}/api/v1/perception/audio",
        "token_env": "BANGBOO_AUDIO_TOKEN_TEST",
        "source": "orin",
        "publish_fps": 100.0,
        "request_timeout_seconds": 0.5,
        "retry_seconds": 0.05,
    }
    value.update(overrides)
    return value


def test_remote_audio_sender_posts_recognized_state_with_auth(monkeypatch):
    server, thread = _server()
    monkeypatch.setenv("BANGBOO_AUDIO_TOKEN_TEST", "test-secret")
    sender = RemoteAudioSender(_config(server))
    try:
        assert sender.start() is True
        sender.submit(_state())
        deadline = time.monotonic() + 2.0
        while not server.requests and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.requests
        path, headers, payload = server.requests[0]
        assert path == "/api/v1/perception/audio"
        assert headers["Authorization"] == "Bearer test-secret"
        assert payload["source"] == "orin"
        assert payload["session_id"] == sender.session_id
        assert payload["sequence"] == 1
        assert payload["captured_at"] == 1234.5
        assert payload["state"]["asr_text"] == "你好邦布"
        assert payload["state"]["recognizer"] == "orin_tensorrt_silero_sensevoice_bge"
        assert payload["event_counters"]["keyword_just_detected"] == 1
    finally:
        sender.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=1.0)


def test_remote_audio_sender_treats_duplicate_as_acknowledged(monkeypatch):
    server, thread = _server()
    monkeypatch.setenv("BANGBOO_AUDIO_TOKEN_TEST", "test-secret")
    sender = RemoteAudioSender(_config(server))
    sender.token = "test-secret"
    payload = {
        "source": "orin", "session_id": sender.session_id, "sequence": 7,
        "captured_at": 1234.5, "state": {}, "event_counters": {},
    }
    try:
        assert sender._send(payload) is True
        assert sender._send(payload) is True
        assert len(server.requests) == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1.0)


def test_remote_audio_sender_requires_token_only_when_enabled(monkeypatch):
    monkeypatch.delenv("BANGBOO_AUDIO_TOKEN_TEST", raising=False)
    assert RemoteAudioSender({"enabled": False}).start() is False
    sender = RemoteAudioSender({
        "enabled": True,
        "endpoint": "http://127.0.0.1:18765/api/v1/perception/audio",
        "token_env": "BANGBOO_AUDIO_TOKEN_TEST",
    })
    with pytest.raises(ValueError, match="environment variable is not set"):
        sender.start()


def test_remote_audio_sender_throttles_unchanged_heartbeats_but_keeps_events(monkeypatch):
    server, thread = _server()
    monkeypatch.setenv("BANGBOO_AUDIO_TOKEN_TEST", "test-secret")
    sender = RemoteAudioSender(_config(server, publish_fps=0.1))
    try:
        assert sender.start() is True
        sender.submit(_state(counter=1))
        sender.submit(_state(counter=1))
        sender.submit(_state(counter=2))
        assert sender.sequence == 2
    finally:
        sender.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=1.0)
