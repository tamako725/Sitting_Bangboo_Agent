from __future__ import annotations

from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from bangboo_agent.api import StateApiHandler
from bangboo_agent.single_instance import (
    AgentSingleInstance,
    ApiPortConflict,
    ExistingInstanceInvalid,
    InstanceModeConflict,
    _api_port_available,
    build_instance_mode,
)
from bangboo_agent.state_io import atomic_write_json


def _config(root: Path, *, api_enabled: bool = False, api_port: int = 8878) -> dict:
    config_path = root / "config" / "agent.toml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text("", encoding="utf-8")
    return {
        "config_path": str(config_path),
        "agent_root": str(root),
        "paths": {
            "runtime": str(root / "runtime"),
            "action_library": str(root / "actions"),
            "user_library": str(root / "private"),
        },
        "camera": {"enabled": True, "device": "auto"},
        "audio_input": {"enabled": True, "device": "default"},
        "physical_input": {
            "enabled": False,
            "backend": "disabled",
            "simulation_topic": "/bangboo/simulation/physical_input",
        },
        "output": {"enabled": False},
        "api": {
            "enabled": api_enabled,
            "host": "127.0.0.1",
            "port": api_port,
        },
    }


def test_first_instance_owns_lock_and_same_mode_reuses_it(tmp_path):
    config = _config(tmp_path)
    with AgentSingleInstance(config) as first:
        assert first.owner is True
        assert first.reused is False
        metadata = json.loads(
            (tmp_path / "runtime" / "agent_instance.json").read_text(
                encoding="utf-8"
            )
        )
        assert metadata["service"] == "bangboo-agent"
        assert metadata["pid"] > 0
        assert metadata["status"] == "starting"

        with AgentSingleInstance(config) as second:
            assert second.owner is False
            assert second.reused is True
            assert second.view.instance_id == first.view.instance_id

    assert not (tmp_path / "runtime" / "agent_instance.json").exists()
    assert (tmp_path / "runtime" / "agent.lock").exists()


def test_effective_mode_conflict_is_rejected(tmp_path):
    existing = _config(tmp_path)
    requested = deepcopy(existing)
    requested["output"]["enabled"] = True
    requested["physical_input"].update(
        {"enabled": True, "backend": "ros2_simulation"}
    )

    with AgentSingleInstance(existing):
        with pytest.raises(InstanceModeConflict) as captured:
            with AgentSingleInstance(requested):
                pass

    message = str(captured.value)
    assert "hardware_enabled" in message
    assert "physical_input_backend" in message


def test_duration_and_ros_domain_are_part_of_reuse_contract(tmp_path, monkeypatch):
    config = _config(tmp_path)
    monkeypatch.setenv("ROS_DOMAIN_ID", "77")
    mode = build_instance_mode(config, 10.0)
    assert mode["ros_domain_id"] == "77"
    assert mode["duration_seconds"] == 10.0

    with AgentSingleInstance(config, duration=10.0):
        with pytest.raises(InstanceModeConflict):
            with AgentSingleInstance(config, duration=None):
                pass


def test_stale_metadata_is_replaced_when_no_process_holds_the_lock(tmp_path):
    config = _config(tmp_path)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    atomic_write_json(
        runtime / "agent_instance.json",
        {
            "service": "bangboo-agent",
            "schema_version": 1,
            "instance_id": "stale",
            "pid": 999999,
            "mode": {"hardware_enabled": True},
        },
    )

    with AgentSingleInstance(config) as instance:
        assert instance.owner is True
        assert instance.view.instance_id != "stale"


def test_stopping_instance_is_not_reported_as_reusable(tmp_path):
    config = _config(tmp_path)
    with AgentSingleInstance(config):
        path = tmp_path / "runtime" / "agent_instance.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["status"] = "stopping"
        atomic_write_json(path, metadata)
        with pytest.raises(ExistingInstanceInvalid, match="stopping"):
            with AgentSingleInstance(config):
                pass


def test_foreign_api_listener_is_rejected_before_workers_start(tmp_path):
    class ForeignHandler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            return

        def do_GET(self):
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), ForeignHandler)
    try:
        config = _config(
            tmp_path, api_enabled=True, api_port=server.server_port
        )
        with pytest.raises(ApiPortConflict):
            with AgentSingleInstance(config):
                pass
        assert not (tmp_path / "runtime" / "agent_instance.json").exists()
    finally:
        server.server_close()


def test_foreign_remote_audio_listener_is_rejected_before_workers_start(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    try:
        config = _config(tmp_path)
        config["remote_audio_input"] = {
            "enabled": True,
            "host": "127.0.0.1",
            "port": server.server_port,
        }
        with pytest.raises(ApiPortConflict, match="远端音频接收端口"):
            with AgentSingleInstance(config):
                pass
        assert not (tmp_path / "runtime" / "agent_instance.json").exists()
    finally:
        server.server_close()


def test_api_port_is_reusable_immediately_after_clean_http_shutdown():
    class EmptyHandler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            return

        def do_GET(self):
            self.send_response(204)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), EmptyHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    with urlopen(f"http://127.0.0.1:{port}", timeout=2) as response:
        assert response.status == 204
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)

    assert _api_port_available("127.0.0.1", port) is True


def test_concurrent_identical_claims_create_one_owner(tmp_path):
    config = _config(tmp_path)
    barrier = threading.Barrier(6)
    results: list[str] = []
    errors: list[Exception] = []
    result_lock = threading.Lock()

    def claim() -> None:
        try:
            barrier.wait(timeout=2)
            with AgentSingleInstance(config) as instance:
                with result_lock:
                    results.append("owner" if instance.owner else "reused")
                if instance.owner:
                    time.sleep(0.3)
        except Exception as error:  # pragma: no cover - asserted below
            with result_lock:
                errors.append(error)

    threads = [threading.Thread(target=claim) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=3)

    assert errors == []
    assert results.count("owner") == 1
    assert results.count("reused") == 5


def test_healthz_identifies_current_agent_instance(tmp_path):
    instance = {
        "instance_id": "instance-123",
        "mode_id": "mode-456",
        "pid": 123,
        "status": "running",
        "heartbeat_monotonic": time.monotonic(),
    }
    atomic_write_json(tmp_path / "agent_instance.json", instance)
    atomic_write_json(
        tmp_path / "output_snapshot.json",
        {
            "instance_id": instance["instance_id"],
            "monotonic_at": time.monotonic(),
        },
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), StateApiHandler)
    server.runtime = tmp_path
    server.instance_state_path = tmp_path / "agent_instance.json"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(
            f"http://127.0.0.1:{server.server_port}/healthz", timeout=2
        ) as response:
            health = json.load(response)
        assert health["ok"] is True
        assert health["service"] == "bangboo-agent"
        assert health["instance_id"] == instance["instance_id"]
        assert health["mode_id"] == instance["mode_id"]

        output = {
            "instance_id": "different-instance",
            "monotonic_at": time.monotonic(),
        }
        atomic_write_json(tmp_path / "output_snapshot.json", output)
        with pytest.raises(HTTPError) as captured:
            urlopen(
                f"http://127.0.0.1:{server.server_port}/healthz", timeout=2
            )
        assert captured.value.code == 503
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
