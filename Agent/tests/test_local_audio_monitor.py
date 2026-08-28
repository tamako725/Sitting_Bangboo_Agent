from __future__ import annotations

from http import HTTPStatus
import json
import threading
from urllib.request import urlopen

import pytest

from bangboo_agent.local_audio_monitor import LocalAudioMonitor


def _value() -> dict:
    return {
        "state": {"asr_text": "本机识别文字", "asr_status": "ready"},
        "event_counters": {},
        "meta": {"line": "C", "status": "ok", "captured_at": 123.0},
    }


def test_local_monitor_serves_latest_audio_state():
    server = LocalAudioMonitor({"host": "127.0.0.1", "port": 0})
    server.update(_value())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        with urlopen(f"http://{host}:{port}/api/v1/perception/audio", timeout=1) as response:
            assert response.status == HTTPStatus.OK
            value = json.load(response)
        assert value["state"]["asr_text"] == "本机识别文字"
        assert value["meta"]["transport"] == "local_memory"

        with urlopen(f"http://{host}:{port}/healthz", timeout=1) as response:
            health = json.load(response)
        assert health["ok"] is True
        assert health["latest_sequence"] == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)


def test_local_monitor_rejects_non_loopback_bind():
    with pytest.raises(ValueError, match="loopback"):
        LocalAudioMonitor({"host": "0.0.0.0", "port": 0})
