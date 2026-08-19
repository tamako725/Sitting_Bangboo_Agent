from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
from queue import Queue
import threading
import time

import pytest

from bangboo_agent.adapters.remote_vision import RemoteVisionInput
from bangboo_agent.api import StateApiHandler
from bangboo_agent.config import load_config, with_runtime_overrides
from bangboo_agent.coordinator import _line_view, coordinator_worker
from bangboo_agent.remote_vision_receiver import RemoteVisionError, RemoteVisionReceiver


CONFIG = Path(__file__).parents[1] / "config" / "agent.toml"


def _payload(sequence: int = 1, session_id: str = "session-one") -> dict:
    return {
        "source": "orin",
        "session_id": session_id,
        "sequence": sequence,
        "captured_at": 1786357000.123,
        "monotonic_at": 456.789,
        "state": {
            "person_present": True,
            "primary_user_detected": True,
            "primary_user_track_id": "user_7",
            "face_emotion": "happy",
            "eye_contact": True,
            "gesture": "wave",
            "hand_gesture": "open_palm",
            "hand_gesture_score": 0.91,
            "distance_trend": "stable",
            "distance_level": "near",
            "confidence": 0.88,
            "target_horizontal": -0.25,
            "face_target_screen": {
                "x_normalized": -0.25,
                "y_normalized": 0.1,
                "azimuth_degrees": -12.0,
                "elevation_degrees": 4.0,
                "horizontal_fov_degrees": 90.0,
                "vertical_fov_degrees": 74.0,
            },
            "identity": {
                "status": "recognized",
                "display_label": "known01",
                "friendliness": {"score": 4.2, "tier": "友好"},
                "familiarity": {"coefficient": 1.4, "tier": "熟悉"},
                "enrollment": "recognized",
                "profile_revision": 3,
                "session_id": "identity-session",
                "stale": False,
            },
            "meta": {"inference_ms": 18.5, "recognizer": "orin-vision"},
        },
    }


def _frame_ref(*, stream_session_id="pi-camera-test", frame_id=4, video_pts=18000):
    return {
        "stream_session_id": stream_session_id,
        "frame_id": frame_id,
        "video_pts": video_pts,
        "video_time_base_num": 1,
        "video_time_base_den": 90000,
    }


def _write_frame_clock(path: Path, *, capture_monotonic=9.8):
    path.write_text(json.dumps({
        "schema_version": 1,
        "stream_session_id": "pi-camera-test",
        "fps": 20.0,
        "video_time_base_num": 1,
        "video_time_base_den": 90000,
        "updated_monotonic_us": 9_900_000,
        "frames": [{
            "frame_id": 4,
            "video_pts": 18000,
            "capture_monotonic_us": round(capture_monotonic * 1_000_000),
        }],
    }), encoding="utf-8")


def _receiver(tmp_path: Path, monkeypatch, **overrides) -> RemoteVisionReceiver:
    monkeypatch.setenv("BANGBOO_VISION_TOKEN", "correct-secret")
    config = {
        "allowed_source": "orin",
        "snapshot": str(tmp_path / "remote_vision_snapshot.json"),
        "token_env": "BANGBOO_VISION_TOKEN",
        "retired_session_cache": 8,
        "wall_clock_synchronized": False,
        **overrides,
    }
    return RemoteVisionReceiver(config)


def _start_server(receiver: RemoteVisionReceiver, *, maximum: int = 262144):
    server = ThreadingHTTPServer(("127.0.0.1", 0), StateApiHandler)
    server.remote_vision_receiver = receiver
    server.remote_vision_max_body = maximum
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _post(server, body: bytes, *, token="correct-secret", content_type="application/json"):
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
    headers = {"Authorization": f"Bearer {token}", "Content-Type": content_type}
    connection.request("POST", "/api/v1/perception/vision", body=body, headers=headers)
    response = connection.getresponse()
    value = json.loads(response.read())
    status = response.status
    connection.close()
    return status, value


def test_http_accepts_202_and_rejects_auth_content_type_and_large_body(tmp_path, monkeypatch):
    receiver = _receiver(tmp_path, monkeypatch)
    server, thread = _start_server(receiver, maximum=1024)
    body = json.dumps(_payload()).encode()
    try:
        assert _post(server, body, token="wrong")[0] == 401
        assert _post(server, body, content_type="text/plain")[0] == 415
        assert _post(server, b"x" * 1025)[0] == 413
        status, response = _post(server, body)
        assert status == 202
        assert response == {"ok": True, "session_id": "session-one", "sequence": 1}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_http_rejects_invalid_json_nan_fields_and_duplicate_sequence(tmp_path, monkeypatch):
    receiver = _receiver(tmp_path, monkeypatch)
    server, thread = _start_server(receiver)
    try:
        assert _post(server, b"not-json")[0] == 400
        nan_body = json.dumps(_payload()).replace("1786357000.123", "NaN").encode()
        assert _post(server, nan_body)[0] == 400
        invalid = _payload()
        invalid["state"]["confidence"] = 1.01
        assert _post(server, json.dumps(invalid).encode())[0] == 400

        valid_body = json.dumps(_payload()).encode()
        assert _post(server, valid_body)[0] == 202
        status, response = _post(server, valid_body)
        assert status == 409
        assert response == {
            "error": "stale_or_duplicate_sequence",
            "last_sequence": 1,
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_receiver_switches_sessions_and_rejects_retired_session_replay(tmp_path, monkeypatch):
    receiver = _receiver(tmp_path, monkeypatch)
    assert receiver.accept(_payload(7, "first"))["sequence"] == 7
    assert receiver.accept(_payload(1, "second"))["sequence"] == 1
    with pytest.raises(RemoteVisionError) as captured:
        receiver.accept(_payload(8, "first"))
    assert captured.value.status == 409
    assert captured.value.error == "retired_session"
    assert captured.value.details["last_sequence"] == 7
    assert receiver.latest()["session_id"] == "second"


def test_receiver_accepts_and_strictly_validates_optional_video_frame_reference(
    tmp_path, monkeypatch
):
    receiver = _receiver(tmp_path, monkeypatch)
    payload = _payload()
    payload["frame_ref"] = _frame_ref()
    receiver.accept(payload)
    assert receiver.latest()["frame_ref"] == _frame_ref()

    invalid = _payload(2)
    invalid["frame_ref"] = {**_frame_ref(), "unexpected": 1}
    with pytest.raises(RemoteVisionError, match="unknown_field"):
        receiver.accept(invalid)


def test_receiver_normalizes_unknown_enums_and_neutralizes_contradictions(tmp_path, monkeypatch):
    receiver = _receiver(tmp_path, monkeypatch)
    payload = _payload()
    payload["state"].update({
        "person_present": False,
        "primary_user_detected": True,
        "face_emotion": "future-emotion",
        "gesture": "future-gesture",
        "hand_gesture": "future-hand",
        "distance_trend": "future-trend",
        "distance_level": "future-level",
        "face_target_screen": {},
    })
    receiver.accept(payload, received_at=100.0, received_monotonic=10.0)
    state = receiver.latest()["state"]
    assert state["person_present"] is False
    assert state["primary_user_detected"] is False
    assert state["primary_user_track_id"] == "none"
    assert state["face_emotion"] == "unknown"
    assert state["gesture"] == state["hand_gesture"] == "none"
    assert state["distance_trend"] == state["distance_level"] == "unknown"
    assert state["confidence"] == 0.0
    assert state["face_target_screen"] is None
    assert state["identity"] == {
        "status": "unknown", "display_label": None, "stale": True,
    }


def test_receiver_normalizes_mediapipe_hand_gesture_labels(tmp_path, monkeypatch):
    receiver = _receiver(tmp_path, monkeypatch)
    payload = _payload()
    payload["state"]["hand_gesture"] = "Open_Palm"
    receiver.accept(payload)
    assert receiver.latest()["state"]["hand_gesture"] == "open_palm"


def test_receiver_rejects_private_or_unknown_state_fields(tmp_path, monkeypatch):
    receiver = _receiver(tmp_path, monkeypatch)
    payload = _payload()
    payload["state"]["identity"]["embedding"] = [0.1, 0.2]
    with pytest.raises(RemoteVisionError) as captured:
        receiver.accept(payload)
    assert captured.value.error == "unknown_field"
    assert not (tmp_path / "remote_vision_snapshot.json").exists()


def test_snapshot_is_atomic_latest_only_and_private(tmp_path, monkeypatch):
    receiver = _receiver(tmp_path, monkeypatch)
    parse_errors = []
    stop = threading.Event()
    snapshot_path = tmp_path / "remote_vision_snapshot.json"

    def reader():
        while not stop.is_set():
            if snapshot_path.exists():
                try:
                    json.loads(snapshot_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as error:
                    parse_errors.append(error)

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda sequence: _accept_or_conflict(receiver, sequence), range(1, 41)))
    finally:
        stop.set()
        thread.join(timeout=2)
    assert any(results)
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert snapshot["sequence"] == 40
    assert snapshot["transport_age_ms"] is None
    assert parse_errors == []
    assert os.stat(snapshot_path).st_mode & 0o777 == 0o600


def _accept_or_conflict(receiver: RemoteVisionReceiver, sequence: int) -> bool:
    try:
        receiver.accept(_payload(sequence))
        return True
    except RemoteVisionError as error:
        assert error.status == 409
        return False


def test_remote_input_uses_pi_monotonic_ttl_and_returns_safe_stale_line(tmp_path, monkeypatch):
    receiver = _receiver(tmp_path, monkeypatch)
    receiver.accept(_payload(), received_at=100.0, received_monotonic=10.0)
    adapter = RemoteVisionInput({
        "snapshot": str(tmp_path / "remote_vision_snapshot.json"),
        "vision_ttl_seconds": 0.5,
        "allowed_source": "orin",
    })

    fresh = adapter.read(10.49)
    assert fresh["person_present"] is True
    assert fresh["meta"]["monotonic_at"] == 10.0
    assert fresh["meta"]["remote_monotonic_at"] == 456.789
    fresh_line = _line_view(fresh, 1.0, 10.49)
    assert fresh_line["available"] is True and fresh_line["stale"] is False

    stale = adapter.read(10.501)
    stale_line = _line_view(stale, 1.0, 10.501)
    assert stale["person_present"] is False
    assert stale["primary_user_detected"] is False
    assert stale["gesture"] == stale["hand_gesture"] == "none"
    assert stale["face_target_screen"] is None
    assert stale_line["available"] is False and stale_line["stale"] is True
    assert stale_line["age_seconds"] == 0.501

    # A persisted monotonic timestamp from before a Pi reboot must never look
    # fresh after the local monotonic clock starts over.
    rebooted = adapter.read(1.0)
    assert rebooted["meta"]["status"] == "remote_stale"


def test_remote_input_resolves_returned_pts_to_pi_capture_monotonic(tmp_path, monkeypatch):
    clock_path = tmp_path / "video_frame_clock.json"
    _write_frame_clock(clock_path, capture_monotonic=9.8)
    receiver = _receiver(tmp_path, monkeypatch)
    payload = _payload()
    payload["frame_ref"] = _frame_ref()
    receiver.accept(payload, received_at=100.0, received_monotonic=10.0)
    adapter = RemoteVisionInput({
        "snapshot": str(tmp_path / "remote_vision_snapshot.json"),
        "vision_ttl_seconds": 0.5,
        "allowed_source": "orin",
        "frame_clock_snapshot": str(clock_path),
        "frame_timestamp_max_age_seconds": 0.75,
        "require_frame_timestamp": True,
    })

    state = adapter.read(10.1)
    assert state["frame_monotonic_at"] == 9.8
    assert state["frame_timestamp_exact"] is True
    assert state["meta"]["monotonic_at"] == 10.0
    assert state["meta"]["frame_timestamp_source"] == "pi_video_frame_clock"
    assert state["meta"]["frame_capture_age_seconds"] == 0.3


def test_remote_input_rejects_missing_mismatched_or_stale_required_frame_timestamp(
    tmp_path, monkeypatch
):
    clock_path = tmp_path / "video_frame_clock.json"
    _write_frame_clock(clock_path, capture_monotonic=9.8)
    receiver = _receiver(tmp_path, monkeypatch)
    receiver.accept(_payload(), received_at=100.0, received_monotonic=10.0)
    config = {
        "snapshot": str(tmp_path / "remote_vision_snapshot.json"),
        "vision_ttl_seconds": 0.5,
        "allowed_source": "orin",
        "frame_clock_snapshot": str(clock_path),
        "frame_timestamp_max_age_seconds": 0.75,
        "require_frame_timestamp": True,
    }
    missing = RemoteVisionInput(config).read(10.1)
    assert missing["meta"]["status"] == "remote_stale"
    assert missing["meta"]["frame_timestamp_error"] == "frame_reference_missing"

    payload = _payload(2)
    payload["frame_ref"] = _frame_ref(stream_session_id="old-stream")
    receiver.accept(payload, received_at=100.1, received_monotonic=10.1)
    mismatched = RemoteVisionInput(config).read(10.2)
    assert mismatched["meta"]["frame_timestamp_error"] == "stream_session_mismatch"

    payload = _payload(3)
    payload["frame_ref"] = _frame_ref()
    receiver.accept(payload, received_at=101.0, received_monotonic=11.0)
    stale = RemoteVisionInput(config).read(11.1)
    assert stale["meta"]["frame_timestamp_error"] == "capture_timestamp_stale"


def test_remote_and_local_camera_authorities_conflict_but_no_camera_override_is_valid():
    config = load_config(CONFIG)
    config["remote_vision_input"]["enabled"] = True
    config["camera"]["enabled"] = True
    with pytest.raises(ValueError, match="cannot both be enabled"):
        with_runtime_overrides(config)
    result = with_runtime_overrides(config, no_camera=True)
    assert result["remote_vision_input"]["enabled"] is True
    assert result["camera"]["enabled"] is False
    assert result["remote_vision_input"]["frame_clock_socket"].endswith(
        "/Agent/runtime/video_frame_clock.sock"
    )
    assert result["remote_vision_input"]["frame_clock_history_seconds"] == 8.0


def test_coordinator_uses_remote_snapshot_as_the_only_b_line(tmp_path, monkeypatch):
    receiver = _receiver(tmp_path, monkeypatch)
    receiver.accept(_payload(), received_monotonic=time.monotonic())
    config = {
        "paths": {"runtime": str(tmp_path)},
        "remote_vision_input": {
            "enabled": True,
            "snapshot": str(tmp_path / "remote_vision_snapshot.json"),
            "vision_ttl_seconds": 0.5,
            "allowed_source": "orin",
        },
        "coordinator": {
            "publish_fps": 100.0,
            "camera_ttl_seconds": 1.0,
            "audio_ttl_seconds": 1.0,
            "physical_ttl_seconds": 2.0,
            "snapshot_heartbeat_seconds": 1.0,
        },
    }
    camera_queue = Queue(maxsize=1)
    camera_queue.put({
        "person_present": False,
        "meta": {"status": "ok", "monotonic_at": time.monotonic()},
    })
    decision_queue = Queue(maxsize=1)
    stop = threading.Event()
    thread = threading.Thread(
        target=coordinator_worker,
        args=(config, camera_queue, Queue(), Queue(), decision_queue, stop),
    )
    thread.start()
    try:
        snapshot = decision_queue.get(timeout=2)
    finally:
        stop.set()
        thread.join(timeout=2)
    assert snapshot["lines"]["B"]["available"] is True
    assert snapshot["lines"]["B"]["data"]["person_present"] is True
    assert snapshot["lines"]["B"]["data"]["meta"]["source"] == "orin"
    # The ignored local camera item remains untouched.
    assert camera_queue.get_nowait()["person_present"] is False



def test_correct_project_startup_disables_camera_and_esp32_and_starts_simulation():
    project = Path(__file__).parents[2]
    launcher = (project / "start_all.sh").read_text(encoding="utf-8")
    stopper = (project / "stop_all.sh").read_text(encoding="utf-8")
    hardware_launch = (
        project / "ROS/src/bangboo_body/launch/sitting_bangboo_hardware.launch.py"
    ).read_text(encoding="utf-8")
    assert "/home/onana/Sitting_Bangboo_Agent" not in launcher
    assert "bangboo-video-stream.service" in launcher
    for unit in (
        "bangboo-agent.service",
        "bangboo-agent-real.service",
        "bangboo-agent-session.service",
    ):
        assert unit in launcher
        assert unit in stopper
    assert 'systemctl --user disable "$unit"' in launcher
    assert 'systemctl --user stop --no-block "$unit"' in launcher
    assert 'systemctl --user disable "$unit"' in stopper
    assert 'systemctl --user stop --no-block "$unit"' in stopper
    assert "agent_instance.json" in launcher
    assert "agent_instance.json" in stopper
    assert '"$ROOT/Agent/run_agent.py"' in launcher
    assert '"$ROOT/Agent/run_agent.py"' in stopper
    assert "ros2 daemon start" in launcher
    assert "ROS_NODE_LIST_TIMEOUT_SECONDS=5" in launcher
    assert "start_camera_node:=false" in launcher
    assert "start_esp32_node:=false" in launcher
    assert '"$ROOT/Agent/start.sh"' in launcher
    assert '"$ROOT/仿真/start.sh" --host 0.0.0.0' in launcher
    assert "startup neutral actually reached and settled" in launcher
    assert "synchronized ear neutral settled" in launcher
    assert "fault is latched" in launcher
    assert "LaunchConfiguration('start_camera_node')" in hardware_launch
    assert "LaunchConfiguration('start_esp32_node')" in hardware_launch
