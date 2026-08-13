from __future__ import annotations

import json
from pathlib import Path
import socket
import subprocess
import sys
import time

import pytest

from bangboo_agent.video_frame_clock import (
    VideoFrameClock,
    decode_frame_clock_record,
    encode_frame_clock_record,
)


def test_video_frame_timestamper_preserves_bytes_and_records_deterministic_pts(tmp_path):
    project = Path(__file__).parents[2]
    tool = project / "deploy/bangboo-video-frame-timestamper"
    snapshot = tmp_path / "clock.json"
    raw = bytes(range(18))
    result = subprocess.run(
        [
            sys.executable,
            str(tool),
            "--frame-size", "6",
            "--fps", "20",
            "--clock-snapshot", str(snapshot),
            "--stream-session-id", "pi-camera-test",
        ],
        input=raw,
        capture_output=True,
        check=True,
    )
    assert result.stdout == raw
    value = json.loads(snapshot.read_text(encoding="utf-8"))
    assert value["stream_session_id"] == "pi-camera-test"
    assert [frame["frame_id"] for frame in value["frames"]] == [0, 1, 2]
    assert [frame["video_pts"] for frame in value["frames"]] == [0, 4500, 9000]
    assert all(frame["capture_monotonic_us"] > 0 for frame in value["frames"])


def test_frame_clock_datagram_round_trip_and_in_memory_resolution(tmp_path):
    socket_path = tmp_path / "clock.sock"
    clock = VideoFrameClock(
        socket_path=socket_path,
        history_seconds=8.0,
        max_age_seconds=0.75,
    )
    sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        capture = time.monotonic() - 0.1
        payload = encode_frame_clock_record(
            "pi-camera-test",
            4,
            18_000,
            round(capture * 1_000_000_000),
        )
        assert decode_frame_clock_record(payload)["frame_id"] == 4
        sender.sendto(payload, str(socket_path))
        resolved, error = clock.resolve({
            "stream_session_id": "pi-camera-test",
            "frame_id": 4,
            "video_pts": 18_000,
            "video_time_base_num": 1,
            "video_time_base_den": 90_000,
        }, time.monotonic())
        assert error is None
        assert resolved is not None
        assert resolved["capture_monotonic_at"] == pytest.approx(capture, abs=1e-9)
        assert 0.0 <= resolved["capture_age_seconds"] < 0.75
        assert clock.snapshot()["sample_count"] == 1
    finally:
        sender.close()
        clock.close()
    assert not socket_path.exists()


def test_frame_clock_ring_rejects_wrong_session_and_malformed_datagrams(tmp_path):
    socket_path = tmp_path / "clock.sock"
    clock = VideoFrameClock(socket_path=socket_path)
    sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        sender.sendto(b"invalid", str(socket_path))
        sender.sendto(encode_frame_clock_record(
            "new-session", 0, 0, time.monotonic_ns()
        ), str(socket_path))
        resolved, error = clock.resolve({
            "stream_session_id": "old-session",
            "frame_id": 0,
            "video_pts": 0,
        }, time.monotonic())
        assert resolved is None
        assert error == "stream_session_mismatch"
        assert clock.snapshot()["invalid_datagrams"] == 1
    finally:
        sender.close()
        clock.close()


def test_metadata_publisher_uses_sensor_time_and_never_copies_video(tmp_path):
    project = Path(__file__).parents[2]
    tool = project / "deploy/bangboo-video-frame-clock-publisher"
    socket_path = tmp_path / "clock.sock"
    diagnostics = tmp_path / "diagnostics.json"
    receiver = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    receiver.bind(str(socket_path))
    receiver.settimeout(1.0)
    sensor_now = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    metadata = "".join(
        f"SensorTimestamp={sensor_now + index * 50_000_000}\n"
        f"ExposureTime={5000 + index}\n\n"
        for index in range(3)
    ).encode()
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(tool),
                "--fps", "20",
                "--socket", str(socket_path),
                "--diagnostics", str(diagnostics),
                "--stream-session-id", "pi-camera-publisher-test",
            ],
            input=metadata,
            capture_output=True,
            check=True,
        )
        assert result.stdout == b""
        records = [decode_frame_clock_record(receiver.recv(512)) for _ in range(3)]
    finally:
        receiver.close()
    assert [record["frame_id"] for record in records] == [0, 1, 2]
    assert [record["video_pts"] for record in records] == [0, 4500, 9000]
    assert records[0]["capture_monotonic_ns"] == pytest.approx(
        time.monotonic_ns(), abs=500_000_000
    )
    value = json.loads(diagnostics.read_text(encoding="utf-8"))
    assert value["schema_version"] == 2
    assert value["records"] == 3
    assert value["socket_sent"] == 3
    assert value["invalid_metadata"] == 0
    assert value["final"] is True
