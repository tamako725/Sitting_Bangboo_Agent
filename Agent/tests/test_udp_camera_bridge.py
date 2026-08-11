from __future__ import annotations

from io import BytesIO
import threading

import numpy as np
import pytest

from bangboo_agent.udp_camera_bridge import (
    BridgeMetrics,
    LatestFrameSlot,
    build_ffmpeg_command,
    build_parser,
    read_exact,
)


def test_ffmpeg_command_is_low_latency_raw_bgr_transport():
    command = build_ffmpeg_command(
        "/usr/bin/ffmpeg",
        "udp://0.0.0.0:5000?fifo_size=4096",
        640,
        480,
    )
    assert command[0] == "/usr/bin/ffmpeg"
    assert command[command.index("-i") + 1].startswith("udp://0.0.0.0:5000")
    assert "timeout=3000000" in command[command.index("-i") + 1]
    assert command[command.index("-pix_fmt") + 1] == "bgr24"
    assert command[command.index("-vf") + 1] == "scale=640:480"
    assert command[command.index("-rw_timeout") + 1] == "3000000"
    assert command[-1] == "pipe:1"
    assert "nobuffer" in command
    assert "low_delay" in command


def test_ffmpeg_command_rejects_invalid_dimensions():
    with pytest.raises(ValueError, match="dimensions"):
        build_ffmpeg_command("ffmpeg", "udp://0.0.0.0:5000", 0, 480)
    with pytest.raises(ValueError, match="timeout"):
        build_ffmpeg_command(
            "ffmpeg", "udp://0.0.0.0:5000", 640, 480, stream_timeout_seconds=0
        )


def test_cli_defaults_use_ros_transport_friendly_resolution():
    args = build_parser().parse_args([])

    assert (args.width, args.height) == (416, 312)
    assert args.stream_timeout_seconds == 3.0


def test_read_exact_combines_short_reads_and_rejects_partial_frame():
    assert read_exact(BytesIO(b"abcdef"), 6) == b"abcdef"
    assert read_exact(BytesIO(b"abc"), 6) is None


def test_latest_frame_slot_overwrites_unconsumed_frames():
    slot = LatestFrameSlot()
    first = np.zeros((2, 2, 3), dtype=np.uint8)
    latest = np.ones((2, 2, 3), dtype=np.uint8)
    slot.put(first, received_at=1.0, monotonic_at=2.0)
    expected = slot.put(latest, received_at=3.0, monotonic_at=4.0)

    packet = slot.take_after(0, 0.01)

    assert packet is expected
    assert packet.sequence == 2
    assert np.array_equal(packet.frame, latest)
    assert slot.overwritten == 1
    assert slot.take_after(packet.sequence, 0.001) is None


def test_slot_waiter_wakes_for_a_new_frame():
    slot = LatestFrameSlot()
    result = []
    thread = threading.Thread(target=lambda: result.append(slot.take_after(0, 1.0)))
    thread.start()
    slot.put(np.zeros((1, 1, 3), dtype=np.uint8), received_at=1.0, monotonic_at=2.0)
    thread.join(timeout=1.0)
    assert not thread.is_alive()
    assert result[0].sequence == 1


def test_metrics_expose_overwrites_restarts_and_errors():
    slot = LatestFrameSlot()
    slot.put(object(), received_at=1.0, monotonic_at=2.0)
    slot.put(object(), received_at=1.1, monotonic_at=2.1)
    metrics = BridgeMetrics()
    metrics.decoded_frame(10.0)
    metrics.decoded_frame(10.1)
    metrics.published_frame(10.1)
    metrics.restart("stream ended")
    metrics.decode_error("bad frame")

    snapshot = metrics.snapshot(slot)

    assert snapshot["overwritten_frames"] == 1
    assert snapshot["decoder_restarts"] == 1
    assert snapshot["decode_errors"] == 1
    assert snapshot["last_error"] == "bad frame"
