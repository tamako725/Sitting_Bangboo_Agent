from __future__ import annotations

from http import HTTPStatus
from pathlib import Path
import json
import queue

from bangboo_agent.remote_audio_receiver import RemoteAudioReceiver


def _config(tmp_path: Path) -> dict:
    return {
        "host": "127.0.0.1",
        "port": 0,
        "token_env": "BANGBOO_AUDIO_RECEIVER_TEST_TOKEN",
        "allowed_source": "orin",
        "max_body_bytes": 4096,
        "snapshot": str(tmp_path / "remote_audio_snapshot.json"),
    }


def _payload(*, session: str = "session-a", sequence: int = 1) -> dict:
    return {
        "source": "orin",
        "session_id": session,
        "sequence": sequence,
        "captured_at": 1234.5,
        "state": {
            "speech_detected": False,
            "asr_text": "你好邦布",
            "speech_emotion": "happy",
            "semantic_intent": "greeting",
        },
        "event_counters": {"keyword_just_detected": 1},
    }


def test_receiver_feeds_c_line_queue_and_snapshot(monkeypatch, tmp_path):
    monkeypatch.setenv("BANGBOO_AUDIO_RECEIVER_TEST_TOKEN", "secret")
    output = queue.Queue(maxsize=1)
    server = RemoteAudioReceiver(_config(tmp_path), output)
    try:
        status, response = server.accept_payload(_payload())
        assert status == HTTPStatus.ACCEPTED
        assert response["sequence"] == 1
        received = output.get_nowait()
        assert received["state"]["asr_text"] == "你好邦布"
        assert received["meta"]["transport"] == "ethernet_http"
        snapshot = json.loads((tmp_path / "remote_audio_snapshot.json").read_text())
        assert snapshot["meta"]["source"] == "orin"
    finally:
        server.server_close()


def test_receiver_rejects_duplicate_and_retired_sessions(monkeypatch, tmp_path):
    monkeypatch.setenv("BANGBOO_AUDIO_RECEIVER_TEST_TOKEN", "secret")
    server = RemoteAudioReceiver(_config(tmp_path), queue.Queue(maxsize=1))
    try:
        assert server.accept_payload(_payload())[0] == HTTPStatus.ACCEPTED
        status, detail = server.accept_payload(_payload())
        assert status == HTTPStatus.CONFLICT
        assert detail["last_sequence"] == 1
        assert server.accept_payload(_payload(session="session-b"))[0] == HTTPStatus.ACCEPTED
        status, detail = server.accept_payload(_payload(session="session-a", sequence=2))
        assert status == HTTPStatus.CONFLICT
        assert detail["error"] == "retired_session"
    finally:
        server.server_close()


def test_receiver_requires_token(monkeypatch, tmp_path):
    monkeypatch.delenv("BANGBOO_AUDIO_RECEIVER_TEST_TOKEN", raising=False)
    try:
        RemoteAudioReceiver(_config(tmp_path), queue.Queue(maxsize=1))
    except ValueError as error:
        assert "BANGBOO_AUDIO_RECEIVER_TEST_TOKEN" in str(error)
    else:
        raise AssertionError("missing receiver token must fail closed")
