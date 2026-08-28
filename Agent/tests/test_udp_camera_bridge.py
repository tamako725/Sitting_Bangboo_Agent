from __future__ import annotations

from io import BytesIO
import threading

import numpy as np
import pytest

from bangboo_agent.udp_camera_bridge import (
    BridgeMetrics,
    DecodeFreshnessGate,
    FFmpegFrameDecoder,
    FFmpegFrameMetadataReader,
    LatestFrameSlot,
    StaleDecodeWatchdog,
    build_ffmpeg_command,
    build_parser,
    read_exact,
)
from bangboo_agent.video_frame_ref import (
    decode_frame_ref_header,
    encode_frame_ref_header,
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
    assert "-copyts" in command
    assert command[command.index("-fps_mode") + 1] == "passthrough"
    assert command[command.index("-stats_mux_pre") + 1] == "pipe:2"


def test_default_udp_input_bounds_compressed_backlog():
    args = build_parser().parse_args([])

    assert "fifo_size=512" in args.input_url
    assert "buffer_size=1048576" in args.input_url
    assert args.max_decode_lag_seconds == pytest.approx(0.25)
    assert args.baseline_window_seconds == pytest.approx(5.0)
    assert args.adaptive_rebase_lag_seconds == pytest.approx(0.3)
    assert args.adaptive_rebase_seconds == pytest.approx(0.5)
    assert args.restart_lag_seconds == pytest.approx(0.5)
    assert args.stale_restart_seconds == pytest.approx(2.0)


def test_decode_freshness_gate_drops_backlog_until_pts_catches_up():
    gate = DecodeFreshnessGate(max_lag_seconds=0.15)

    def frame(pts):
        return {
            "stream_session_id": "camera-session",
            "video_pts": pts,
            "video_time_base_num": 1,
            "video_time_base_den": 1000,
        }

    assert gate.accept(frame(0), 100.0) == (True, 0.0)
    accepted, lag = gate.accept(frame(50), 100.05)
    assert accepted is True
    assert lag == pytest.approx(0.0)

    accepted, lag = gate.accept(frame(100), 100.5)
    assert accepted is False
    assert lag == pytest.approx(0.4)

    # FFmpeg consumes the old packets without publishing them.  Once media PTS
    # is close to wall time again, publication resumes with the newest frame.
    accepted, lag = gate.accept(frame(450), 100.51)
    assert accepted is True
    assert lag == pytest.approx(0.06)


def test_decode_freshness_gate_reanchors_for_a_new_stream_session():
    gate = DecodeFreshnessGate(max_lag_seconds=0.15)
    first = {
        "stream_session_id": "old",
        "video_pts": 1000,
        "video_time_base_num": 1,
        "video_time_base_den": 1000,
    }
    restarted = {**first, "stream_session_id": "new", "video_pts": 0}

    assert gate.accept(first, 10.0)[0] is True
    assert gate.accept(restarted, 20.0) == (True, 0.0)


def test_decode_freshness_gate_forgets_an_old_low_latency_outlier():
    gate = DecodeFreshnessGate(
        max_lag_seconds=0.15,
        baseline_window_seconds=1.0,
    )

    def frame(pts):
        return {
            "stream_session_id": "camera-session",
            "video_pts": pts,
            "video_time_base_num": 1,
            "video_time_base_den": 1000,
        }

    assert gate.accept(frame(0), 100.0)[0] is True
    assert gate.accept(frame(500), 100.7)[0] is False
    accepted, lag = gate.accept(frame(2000), 102.2)
    assert accepted is True
    assert lag == pytest.approx(0.0)


def test_decode_freshness_gate_can_rebase_without_restarting_decoder():
    gate = DecodeFreshnessGate(max_lag_seconds=0.15)
    frame = {
        "stream_session_id": "camera-session",
        "video_pts": 0,
        "video_time_base_num": 1,
        "video_time_base_den": 1000,
    }
    assert gate.accept(frame, 10.0)[0] is True
    delayed = {**frame, "video_pts": 100}
    assert gate.accept(delayed, 10.4)[0] is False

    gate.rebase(delayed, 10.4)

    assert gate.accept({**frame, "video_pts": 150}, 10.45)[0] is True


def test_stale_decode_watchdog_requests_restart_only_after_continuous_stale():
    watchdog = StaleDecodeWatchdog(2.0)

    assert watchdog.observe(
        accepted=False, monotonic_at=10.0, lag_seconds=0.2
    ) is False
    assert watchdog.observe(
        accepted=False, monotonic_at=11.99, lag_seconds=0.4
    ) is False
    assert watchdog.maximum_lag_seconds == pytest.approx(0.4)
    assert watchdog.observe(accepted=True, monotonic_at=12.0) is False
    assert watchdog.maximum_lag_seconds == pytest.approx(0.0)
    assert watchdog.observe(accepted=False, monotonic_at=20.0) is False
    assert watchdog.observe(accepted=False, monotonic_at=22.0) is True
    assert watchdog.stale_duration(22.0) == pytest.approx(2.0)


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
    frame_ref = {
        "stream_session_id": "pi-camera-test",
        "frame_id": 12,
        "video_pts": 54000,
        "video_time_base_num": 1,
        "video_time_base_den": 90000,
    }
    expected = slot.put(
        latest, received_at=3.0, monotonic_at=4.0, frame_ref=frame_ref
    )

    packet = slot.take_after(0, 0.01)

    assert packet is expected
    assert packet.sequence == 2
    assert np.array_equal(packet.frame, latest)
    assert packet.frame_ref == frame_ref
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
    metrics.freshness_restart()
    metrics.restart("stream ended")
    metrics.decode_error("bad frame")

    snapshot = metrics.snapshot(slot)

    assert snapshot["overwritten_frames"] == 1
    assert snapshot["decoder_restarts"] == 1
    assert snapshot["decode_errors"] == 1
    assert snapshot["freshness_restarts"] == 1
    assert snapshot["freshness_rebases"] == 0
    assert snapshot["decode_lag_p95_ms"] == pytest.approx(0.0)
    assert snapshot["last_error"] == "bad frame"


def test_decoder_rejects_nonpositive_stale_restart_interval():
    with pytest.raises(ValueError, match="stale restart"):
        FFmpegFrameDecoder(
            command=["ffmpeg"],
            width=1,
            height=1,
            slot=LatestFrameSlot(),
            metrics=BridgeMetrics(),
            stale_restart_seconds=0,
        )


def test_decoder_rebases_mild_lag_but_restarts_severe_backlog():
    decoder = FFmpegFrameDecoder(
        command=["ffmpeg"],
        width=1,
        height=1,
        slot=LatestFrameSlot(),
        metrics=BridgeMetrics(),
    )

    mild = StaleDecodeWatchdog(2.0)
    mild.observe(accepted=False, monotonic_at=10.0, lag_seconds=0.28)
    assert decoder._stale_action(mild, 10.49) == "drop"
    assert decoder._stale_action(mild, 10.5) == "rebase"

    moderate = StaleDecodeWatchdog(2.0)
    moderate.observe(accepted=False, monotonic_at=20.0, lag_seconds=0.4)
    assert decoder._stale_action(moderate, 22.0) == "rebase"

    severe = StaleDecodeWatchdog(2.0)
    severe.observe(accepted=False, monotonic_at=30.0, lag_seconds=0.8)
    assert decoder._stale_action(severe, 31.99) == "drop"
    assert decoder._stale_action(severe, 32.0) == "restart"


def test_ffmpeg_metadata_maps_copyts_pts_to_pi_frame_reference():
    reader = FFmpegFrameMetadataReader()
    reader.feed_line("      service_name    : pi-camera-session-1\n")
    reader.feed_line("bangboo_frame_v1 11340 1/20\n")

    frame_ref = reader.take_frame_ref(timeout=0.0)

    assert frame_ref == {
        "stream_session_id": "pi-camera-session-1",
        "frame_id": 11340,
        "video_pts": 51030000,
        "video_time_base_num": 1,
        "video_time_base_den": 90000,
    }
    encoded = encode_frame_ref_header(frame_ref, "fallback")
    assert decode_frame_ref_header(encoded) == frame_ref
