from __future__ import annotations

from http.client import HTTPConnection
import json
import os
from pathlib import Path
from queue import Queue
import threading

import pytest

from bangboo_agent.config import (
    load_config,
    validate_runtime_config,
    with_runtime_overrides,
)
from bangboo_agent.remote_audio_receiver import (
    RemoteAudioError,
    RemoteAudioHandler,
    RemoteAudioReceiver,
    RemoteAudioServer,
)


CONFIG = Path(__file__).parents[1] / "config" / "agent.toml"


def _payload(sequence: int = 1, session_id: str = "orin-boot-1") -> dict:
    return {
        "source": "orin",
        "session_id": session_id,
        "sequence": sequence,
        "captured_at": 1786357000.123,
        "monotonic_at": 456.789,
        "state": {
            "speech_detected": False,
            "asr_text": "邦布，过来",
            "speech_emotion": "neutral",
            "keyword": "bangboo",
            "semantic_intent": "command",
            "semantic_intent_confidence": 0.92,
            "asr_status": "ready",
            "recognizer": "silero_paraformer_seaco_bge",
        },
        "event_counters": {
            "loud_noise": 3,
            "keyword_just_detected": 1,
            "command_stop_just_detected": 0,
            "environmental_play_just_detected": 0,
        },
    }


def _receiver(tmp_path: Path, monkeypatch) -> tuple[RemoteAudioReceiver, Queue]:
    monkeypatch.setenv("BANGBOO_AUDIO_TOKEN", "correct-secret")
    queue = Queue(maxsize=1)
    receiver = RemoteAudioReceiver(
        {
            "allowed_source": "orin",
            "snapshot": str(tmp_path / "remote_audio_snapshot.json"),
            "token_env": "BANGBOO_AUDIO_TOKEN",
            "retired_session_cache": 8,
        },
        queue,
    )
    return receiver, queue


def _start_server(receiver: RemoteAudioReceiver, *, maximum: int = 65536):
    server = RemoteAudioServer(("127.0.0.1", 0), RemoteAudioHandler)
    server.receiver = receiver
    server.max_body_bytes = maximum
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _request(
    server,
    method: str,
    path: str,
    body: bytes | None = None,
    *,
    token: str | None = "correct-secret",
    content_type: str = "application/json",
):
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
    headers = {"Content-Type": content_type}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    connection.request(method, path, body=body, headers=headers)
    response = connection.getresponse()
    value = json.loads(response.read())
    status = response.status
    response_headers = dict(response.getheaders())
    connection.close()
    return status, value, response_headers


def test_dedicated_http_receiver_authenticates_and_feeds_c_line(tmp_path, monkeypatch):
    receiver, audio_queue = _receiver(tmp_path, monkeypatch)
    server, thread = _start_server(receiver, maximum=2048)
    body = json.dumps(_payload()).encode()
    try:
        status, health, _ = _request(server, "GET", "/healthz")
        assert status == 200
        assert health == {
            "ok": True,
            "service": "bangboo-remote-audio",
            "transport": "ethernet_http",
            "source": "orin",
            "latest_sequence": None,
            "latest_age_seconds": None,
        }
        assert _request(server, "POST", "/api/v1/perception/audio", body, token=None)[0] == 401
        assert _request(
            server,
            "POST",
            "/api/v1/perception/audio",
            body,
            content_type="text/plain",
        )[0] == 415
        assert _request(
            server,
            "POST",
            "/api/v1/perception/audio",
            b"x" * 2049,
        )[0] == 413

        status, response, _ = _request(
            server, "POST", "/api/v1/perception/audio", body
        )
        assert status == 202
        assert response == {"ok": True, "session_id": "orin-boot-1", "sequence": 1}
        received = audio_queue.get(timeout=1)
        assert received["state"]["asr_text"] == "邦布，过来"
        assert received["state"]["asr_status"] == "ready"
        assert received["event_counters"]["loud_noise"] == 3
        assert "command_stop_just_detected" not in received["event_counters"]
        assert received["meta"]["source"] == "orin"
        assert received["meta"]["transport"] == "ethernet_http"
        assert received["meta"]["remote_monotonic_at"] == 456.789
        assert received["meta"]["monotonic_at"] != 456.789

        snapshot_path = tmp_path / "remote_audio_snapshot.json"
        assert json.loads(snapshot_path.read_text(encoding="utf-8")) == received
        assert os.stat(snapshot_path).st_mode & 0o777 == 0o600

        status, duplicate, _ = _request(
            server, "POST", "/api/v1/perception/audio", body
        )
        assert status == 409
        assert duplicate == {
            "error": "stale_or_duplicate_sequence",
            "last_sequence": 1,
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_receiver_rejects_wrong_source_and_retired_session(tmp_path, monkeypatch):
    receiver, audio_queue = _receiver(tmp_path, monkeypatch)
    wrong = _payload()
    wrong["source"] = "laptop"
    with pytest.raises(RemoteAudioError, match="source_not_allowed"):
        receiver.accept(wrong)

    assert receiver.accept(_payload(7, "first"))["sequence"] == 7
    assert receiver.accept(_payload(1, "second"))["sequence"] == 1
    with pytest.raises(RemoteAudioError) as captured:
        receiver.accept(_payload(8, "first"))
    assert captured.value.status == 409
    assert captured.value.error == "retired_session"
    assert audio_queue.get_nowait()["meta"]["session_id"] == "second"


def test_receiver_rejects_invalid_json_numbers_and_counter_types(tmp_path, monkeypatch):
    receiver, _ = _receiver(tmp_path, monkeypatch)
    payload = _payload()
    payload["state"]["semantic_intent_confidence"] = float("nan")
    with pytest.raises(RemoteAudioError, match="invalid_field"):
        receiver.accept(payload)
    payload = _payload()
    payload["event_counters"]["keyword_just_detected"] = True
    with pytest.raises(RemoteAudioError, match="invalid_field"):
        receiver.accept(payload)


def test_production_config_uses_only_the_dedicated_ethernet_c_line():
    config = load_config(CONFIG)
    assert config["audio_input"]["enabled"] is False
    assert config["remote_audio_output"]["enabled"] is False
    assert config["remote_audio_input"] == {
        "enabled": True,
        "host": "192.168.50.2",
        "port": 8879,
        "token_env": "BANGBOO_AUDIO_TOKEN",
        "allowed_source": "orin",
        "max_body_bytes": 65536,
        "snapshot": str(
            (CONFIG.parent.parent / "runtime/remote_audio_snapshot.json").resolve()
        ),
        "retired_session_cache": 8,
    }
    assert "remote_audio_enabled" not in config["api"]
    validate_runtime_config(config)


def test_remote_and_local_audio_authorities_conflict():
    config = load_config(CONFIG)
    config["audio_input"]["enabled"] = True
    with pytest.raises(ValueError, match="cannot both be enabled"):
        validate_runtime_config(config)


def test_no_audio_override_disables_local_and_remote_c_line():
    config = with_runtime_overrides(load_config(CONFIG), no_audio=True)
    assert config["audio_input"]["enabled"] is False
    assert config["remote_audio_input"]["enabled"] is False


@pytest.mark.parametrize("host", ["0.0.0.0", "::"])
def test_remote_audio_listener_rejects_wildcard_hosts(host):
    config = load_config(CONFIG)
    config["remote_audio_input"]["host"] = host
    with pytest.raises(ValueError, match="must not be a wildcard"):
        validate_runtime_config(config)


def test_remote_audio_port_is_fixed_to_8879():
    config = load_config(CONFIG)
    config["remote_audio_input"]["port"] = 18766
    with pytest.raises(ValueError, match="must be 8879"):
        validate_runtime_config(config)
