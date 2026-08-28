"""Decode the Raspberry Pi UDP camera stream and publish the latest ROS image.

The bridge deliberately keeps a single decoded frame.  If ROS publishing or a
consumer falls behind, a new frame replaces the old one instead of allowing
latency to grow without bound.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import re
import shutil
import subprocess
import threading
import time
from typing import Callable

from .video_frame_ref import encode_frame_ref_header, frame_ref_from_mux_stats


DEFAULT_INPUT_URL = (
    "udp://0.0.0.0:5000"
    # fifo_size is measured in 188-byte MPEG-TS packets.  512 packets are
    # enough for the configured 1.5 Mbps stream's key-frame bursts while
    # bounding compressed-frame backlog to roughly half a second.  The old
    # 4096-packet FIFO could retain several seconds of obsolete video.
    "?fifo_size=512&overrun_nonfatal=1&buffer_size=1048576"
)


@dataclass(frozen=True)
class FramePacket:
    sequence: int
    received_at: float
    monotonic_at: float
    frame: object
    frame_ref: dict | None = None


class LatestFrameSlot:
    """Thread-safe one-frame mailbox with observable overwrite accounting."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._packet: FramePacket | None = None
        self._next_sequence = 1
        self._last_taken_sequence = 0
        self.overwritten = 0

    def put(
        self,
        frame,
        *,
        received_at: float,
        monotonic_at: float,
        frame_ref: dict | None = None,
    ) -> FramePacket:
        with self._condition:
            if (
                self._packet is not None
                and self._packet.sequence > self._last_taken_sequence
            ):
                self.overwritten += 1
            packet = FramePacket(
                sequence=self._next_sequence,
                received_at=float(received_at),
                monotonic_at=float(monotonic_at),
                frame=frame,
                frame_ref=frame_ref,
            )
            self._next_sequence += 1
            self._packet = packet
            self._condition.notify_all()
            return packet

    def take_after(self, sequence: int, timeout: float) -> FramePacket | None:
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            while self._packet is None or self._packet.sequence <= sequence:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._condition.wait(remaining)
            self._last_taken_sequence = self._packet.sequence
            return self._packet

    def wake(self) -> None:
        with self._condition:
            self._condition.notify_all()


class DecodeFreshnessGate:
    """Reject decoded frames that have fallen behind the live PTS timeline.

    A depth-one raw-frame slot cannot remove compressed packets already queued
    inside UDP/FFmpeg.  For each stream session, the lowest observed
    ``arrival_monotonic - media_pts`` is the live transport baseline.  A larger
    offset means the decoder is replaying backlog; those frames are consumed so
    FFmpeg can catch up, but are not published to ROS or inference.
    """

    def __init__(
        self,
        max_lag_seconds: float = 0.25,
        baseline_window_seconds: float = 5.0,
        baseline_percentile: float = 0.1,
    ) -> None:
        if max_lag_seconds <= 0.0:
            raise ValueError("maximum decode lag must be positive")
        if baseline_window_seconds <= 0.0:
            raise ValueError("decode baseline window must be positive")
        if not 0.0 <= baseline_percentile <= 1.0:
            raise ValueError("decode baseline percentile must be between zero and one")
        self.max_lag_seconds = float(max_lag_seconds)
        self.baseline_window_seconds = float(baseline_window_seconds)
        self.baseline_percentile = float(baseline_percentile)
        self.session_id: str | None = None
        self.offsets: deque[tuple[float, float]] = deque()

    @staticmethod
    def _offset(frame_ref: dict, monotonic_at: float) -> float:
        pts = float(frame_ref["video_pts"])
        numerator = float(frame_ref["video_time_base_num"])
        denominator = float(frame_ref["video_time_base_den"])
        if denominator <= 0.0 or numerator <= 0.0:
            raise ValueError("video time base must be positive")
        return float(monotonic_at) - pts * numerator / denominator

    def rebase(self, frame_ref: dict, monotonic_at: float) -> None:
        """Accept the current transport offset as a new live baseline."""
        self.session_id = str(frame_ref["stream_session_id"])
        self.offsets.clear()
        self.offsets.append(
            (float(monotonic_at), self._offset(frame_ref, monotonic_at))
        )

    def _baseline(self) -> float:
        ordered = sorted(offset for _, offset in self.offsets)
        index = round((len(ordered) - 1) * self.baseline_percentile)
        return ordered[index]

    def accept(self, frame_ref: dict, monotonic_at: float) -> tuple[bool, float]:
        session_id = str(frame_ref["stream_session_id"])
        now = float(monotonic_at)
        offset = self._offset(frame_ref, now)
        if session_id != self.session_id or not self.offsets:
            self.rebase(frame_ref, now)
            return True, 0.0
        cutoff = now - self.baseline_window_seconds
        while self.offsets and self.offsets[0][0] < cutoff:
            self.offsets.popleft()
        self.offsets.append((now, offset))
        lag = max(0.0, offset - self._baseline())
        return lag <= self.max_lag_seconds, lag


class PersistentDecodeLagError(RuntimeError):
    """Request an FFmpeg restart after the live PTS baseline stays stale."""


class StaleDecodeWatchdog:
    """Detect a continuous run of stale decoded frames."""

    def __init__(self, restart_seconds: float) -> None:
        if restart_seconds <= 0.0:
            raise ValueError("stale restart interval must be positive")
        self.restart_seconds = float(restart_seconds)
        self.stale_since: float | None = None
        self.maximum_lag_seconds = 0.0

    def observe(
        self,
        *,
        accepted: bool,
        monotonic_at: float,
        lag_seconds: float = 0.0,
    ) -> bool:
        if accepted:
            self.stale_since = None
            self.maximum_lag_seconds = 0.0
            return False
        self.maximum_lag_seconds = max(
            self.maximum_lag_seconds, max(0.0, float(lag_seconds))
        )
        if self.stale_since is None:
            self.stale_since = float(monotonic_at)
            return False
        return float(monotonic_at) - self.stale_since >= self.restart_seconds

    def stale_duration(self, monotonic_at: float) -> float:
        if self.stale_since is None:
            return 0.0
        return max(0.0, float(monotonic_at) - self.stale_since)


class BridgeMetrics:
    def __init__(self, window_seconds: float = 3.0) -> None:
        self.window_seconds = max(1.0, float(window_seconds))
        self.lock = threading.Lock()
        self.decoded = deque()
        self.published = deque()
        self.restarts = 0
        self.decode_errors = 0
        self.timestamped_frames = 0
        self.missing_frame_refs = 0
        self.stale_decoded_frames = 0
        self.freshness_restarts = 0
        self.freshness_rebases = 0
        self.maximum_decode_lag_ms = 0.0
        self.current_decode_lag_ms = 0.0
        self.decode_lags: deque[tuple[float, float]] = deque()
        self.last_error: str | None = None

    def event(self, values: deque, now: float) -> None:
        values.append(now)
        while values and now - values[0] > self.window_seconds:
            values.popleft()

    def decoded_frame(self, now: float, *, has_frame_ref: bool = False) -> None:
        with self.lock:
            self.event(self.decoded, now)
            if has_frame_ref:
                self.timestamped_frames += 1
            else:
                self.missing_frame_refs += 1
            self.last_error = None

    def published_frame(self, now: float) -> None:
        with self.lock:
            self.event(self.published, now)

    def stale_decoded_frame(self, lag_seconds: float) -> None:
        with self.lock:
            self.stale_decoded_frames += 1
            now = time.monotonic()
            lag_ms = max(0.0, float(lag_seconds)) * 1000.0
            self.current_decode_lag_ms = lag_ms
            self.decode_lags.append((now, lag_ms))
            self._trim_decode_lags(now)
            self.maximum_decode_lag_ms = max(
                self.maximum_decode_lag_ms, lag_ms
            )

    def fresh_decoded_frame(self, lag_seconds: float) -> None:
        with self.lock:
            now = time.monotonic()
            lag_ms = max(0.0, float(lag_seconds)) * 1000.0
            self.current_decode_lag_ms = lag_ms
            self.decode_lags.append((now, lag_ms))
            self._trim_decode_lags(now)

    def freshness_rebase(self) -> None:
        with self.lock:
            self.freshness_rebases += 1

    def freshness_restart(self) -> None:
        with self.lock:
            self.freshness_restarts += 1

    def restart(self, error: str | None = None) -> None:
        with self.lock:
            self.restarts += 1
            if error:
                self.last_error = error

    def decode_error(self, error: str) -> None:
        with self.lock:
            self.decode_errors += 1
            self.last_error = error

    @staticmethod
    def _rate(values: deque) -> float:
        if len(values) < 2:
            return 0.0
        span = values[-1] - values[0]
        return (len(values) - 1) / span if span > 0.0 else 0.0

    def _trim_decode_lags(self, now: float) -> None:
        while self.decode_lags and now - self.decode_lags[0][0] > self.window_seconds:
            self.decode_lags.popleft()

    def _decode_lag_percentile(self, percentile: float) -> float:
        if not self.decode_lags:
            return 0.0
        ordered = sorted(value for _, value in self.decode_lags)
        index = round((len(ordered) - 1) * percentile)
        return ordered[index]

    def snapshot(self, slot: LatestFrameSlot) -> dict:
        with self.lock:
            now = time.monotonic()
            for values in (self.decoded, self.published):
                while values and now - values[0] > self.window_seconds:
                    values.popleft()
            self._trim_decode_lags(now)
            return {
                "decoded_fps": round(self._rate(self.decoded), 2),
                "published_fps": round(self._rate(self.published), 2),
                "overwritten_frames": slot.overwritten,
                "decoder_restarts": self.restarts,
                "decode_errors": self.decode_errors,
                "timestamped_frames": self.timestamped_frames,
                "missing_frame_refs": self.missing_frame_refs,
                "stale_decoded_frames": self.stale_decoded_frames,
                "freshness_restarts": self.freshness_restarts,
                "freshness_rebases": self.freshness_rebases,
                "current_decode_lag_ms": round(self.current_decode_lag_ms, 2),
                "decode_lag_p95_ms": round(self._decode_lag_percentile(0.95), 2),
                "decode_lag_p99_ms": round(self._decode_lag_percentile(0.99), 2),
                "maximum_decode_lag_ms": round(self.maximum_decode_lag_ms, 2),
                "last_error": self.last_error,
            }


def build_ffmpeg_command(
    ffmpeg: str,
    input_url: str,
    width: int,
    height: int,
    stream_timeout_seconds: float = 3.0,
) -> list[str]:
    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    if stream_timeout_seconds <= 0.0:
        raise ValueError("stream timeout must be positive")
    if input_url.startswith("udp://") and "timeout=" not in input_url:
        separator = "&" if "?" in input_url else "?"
        input_url = (
            f"{input_url}{separator}timeout="
            f"{int(stream_timeout_seconds * 1_000_000)}"
        )
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "info",
        "-nostats",
        "-nostdin",
        "-copyts",
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-probesize", "32768",
        "-analyzeduration", "0",
        "-rw_timeout", str(int(stream_timeout_seconds * 1_000_000)),
        "-f", "mpegts",
        "-i", input_url,
        "-an",
        "-vf", f"scale={width}:{height}",
        "-pix_fmt", "bgr24",
        "-fps_mode", "passthrough",
        "-stats_mux_pre", "pipe:2",
        "-stats_mux_pre_fmt", "bangboo_frame_v1 {pts} {tb}",
        "-f", "rawvideo",
        "pipe:1",
    ]


def read_exact(stream, size: int) -> bytes | None:
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return bytes(data)


class FFmpegFrameMetadataReader:
    """Read the source session and one mux PTS record for each raw frame."""

    _service_name = re.compile(r"service_name\s*:\s*(\S+)")
    _frame_stats = re.compile(r"bangboo_frame_v1\s+(-?\d+)\s+(\d+)/(\d+)")

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.stream_session_id: str | None = None
        self.frame_stats: deque[tuple[int, int, int]] = deque()
        self.closed = False

    def feed_line(self, line: str) -> None:
        service = self._service_name.search(line)
        stats = self._frame_stats.search(line)
        with self.condition:
            if service is not None:
                self.stream_session_id = service.group(1)
            if stats is not None:
                self.frame_stats.append(tuple(int(value) for value in stats.groups()))
            if service is not None or stats is not None:
                self.condition.notify_all()

    def run(self, stream) -> None:
        try:
            while True:
                line = stream.readline()
                if not line:
                    return
                self.feed_line(line.decode("utf-8", errors="replace"))
        finally:
            self.close()

    def take_frame_ref(self, timeout: float = 0.1) -> dict | None:
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self.condition:
            while (
                (not self.frame_stats or self.stream_session_id is None)
                and not self.closed
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self.condition.wait(remaining)
            if not self.frame_stats or self.stream_session_id is None:
                return None
            pts, time_base_num, time_base_den = self.frame_stats.popleft()
            return frame_ref_from_mux_stats(
                self.stream_session_id, pts, time_base_num, time_base_den
            )

    def close(self) -> None:
        with self.condition:
            self.closed = True
            self.condition.notify_all()


class FFmpegFrameDecoder:
    def __init__(
        self,
        *,
        command: list[str],
        width: int,
        height: int,
        slot: LatestFrameSlot,
        metrics: BridgeMetrics,
        reconnect_min_seconds: float = 0.5,
        reconnect_max_seconds: float = 8.0,
        max_decode_lag_seconds: float = 0.25,
        baseline_window_seconds: float = 5.0,
        adaptive_rebase_lag_seconds: float = 0.3,
        adaptive_rebase_seconds: float = 0.5,
        restart_lag_seconds: float = 0.5,
        stale_restart_seconds: float = 2.0,
        process_factory: Callable = subprocess.Popen,
    ) -> None:
        self.command = list(command)
        self.width = int(width)
        self.height = int(height)
        self.frame_bytes = self.width * self.height * 3
        self.slot = slot
        self.metrics = metrics
        self.reconnect_min_seconds = max(0.05, float(reconnect_min_seconds))
        self.reconnect_max_seconds = max(
            self.reconnect_min_seconds, float(reconnect_max_seconds)
        )
        if stale_restart_seconds <= 0.0:
            raise ValueError("stale restart interval must be positive")
        if adaptive_rebase_seconds <= 0.0:
            raise ValueError("adaptive rebase interval must be positive")
        if adaptive_rebase_lag_seconds <= max_decode_lag_seconds:
            raise ValueError("adaptive rebase lag must exceed maximum decode lag")
        if restart_lag_seconds <= adaptive_rebase_lag_seconds:
            raise ValueError("restart lag must exceed adaptive rebase lag")
        self.max_decode_lag_seconds = float(max_decode_lag_seconds)
        self.baseline_window_seconds = float(baseline_window_seconds)
        self.adaptive_rebase_lag_seconds = float(adaptive_rebase_lag_seconds)
        self.adaptive_rebase_seconds = float(adaptive_rebase_seconds)
        self.restart_lag_seconds = float(restart_lag_seconds)
        self.stale_restart_seconds = float(stale_restart_seconds)
        self.process_factory = process_factory
        self.freshness_gate = DecodeFreshnessGate(
            self.max_decode_lag_seconds, self.baseline_window_seconds
        )
        self.process = None
        self.metadata: FFmpegFrameMetadataReader | None = None
        self.metadata_thread: threading.Thread | None = None

    def _stale_action(
        self, watchdog: StaleDecodeWatchdog, monotonic_at: float
    ) -> str:
        duration = watchdog.stale_duration(monotonic_at)
        maximum_lag = watchdog.maximum_lag_seconds
        if (
            maximum_lag <= self.adaptive_rebase_lag_seconds
            and duration >= self.adaptive_rebase_seconds
        ):
            return "rebase"
        if duration < self.stale_restart_seconds:
            return "drop"
        return "rebase" if maximum_lag <= self.restart_lag_seconds else "restart"

    def _decode_process(self, stop_event: threading.Event) -> None:
        import numpy as np

        # FFmpeg restart is the recovery boundary for a permanently shifted
        # PTS/arrival offset.  Re-anchor even when the source service keeps the
        # same stream_session_id, otherwise the old all-time minimum can reject
        # every frame forever after a transport discontinuity.
        self.freshness_gate = DecodeFreshnessGate(
            self.max_decode_lag_seconds, self.baseline_window_seconds
        )
        stale_watchdog = StaleDecodeWatchdog(self.stale_restart_seconds)
        self.process = self.process_factory(
            self.command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        if self.process.stdout is None:
            raise RuntimeError("FFmpeg stdout pipe was not created")
        if self.process.stderr is None:
            raise RuntimeError("FFmpeg stderr pipe was not created")
        self.metadata = FFmpegFrameMetadataReader()
        self.metadata_thread = threading.Thread(
            target=self.metadata.run,
            args=(self.process.stderr,),
            name="ffmpeg-frame-metadata",
            daemon=True,
        )
        self.metadata_thread.start()
        while not stop_event.is_set():
            payload = read_exact(self.process.stdout, self.frame_bytes)
            if payload is None:
                code = self.process.poll()
                raise RuntimeError(f"FFmpeg stream ended (exit={code})")
            monotonic_at = time.monotonic()
            frame = np.frombuffer(payload, dtype=np.uint8).reshape(
                self.height, self.width, 3
            ).copy()
            frame_ref = self.metadata.take_frame_ref(timeout=0.5)
            if frame_ref is None:
                raise RuntimeError("FFmpeg frame PTS/session metadata is missing")
            self.metrics.decoded_frame(
                monotonic_at, has_frame_ref=frame_ref is not None
            )
            accepted, decode_lag = self.freshness_gate.accept(
                frame_ref, monotonic_at
            )
            if not accepted:
                self.metrics.stale_decoded_frame(decode_lag)
                stale_watchdog.observe(
                    accepted=False,
                    monotonic_at=monotonic_at,
                    lag_seconds=decode_lag,
                )
                action = self._stale_action(stale_watchdog, monotonic_at)
                if action == "rebase":
                    self.freshness_gate.rebase(frame_ref, monotonic_at)
                    self.metrics.freshness_rebase()
                    stale_watchdog.observe(
                        accepted=True, monotonic_at=monotonic_at
                    )
                    accepted = True
                elif action == "restart":
                    raise PersistentDecodeLagError(
                        "decoded frames remained stale for "
                        f"{stale_watchdog.stale_duration(monotonic_at):.3f}s "
                        f"(lag={decode_lag:.3f}s, "
                        f"maximum={stale_watchdog.maximum_lag_seconds:.3f}s); "
                        "restarting FFmpeg"
                    )
                else:  # consume compressed backlog without publishing it
                    continue
            if accepted:
                self.metrics.fresh_decoded_frame(decode_lag)
                stale_watchdog.observe(accepted=True, monotonic_at=monotonic_at)
            self.slot.put(
                frame,
                received_at=time.time(),
                monotonic_at=monotonic_at,
                frame_ref=frame_ref,
            )

    def run(self, stop_event: threading.Event) -> None:
        delay = self.reconnect_min_seconds
        while not stop_event.is_set():
            error = None
            try:
                self._decode_process(stop_event)
                delay = self.reconnect_min_seconds
            except Exception as caught:  # decoder must reconnect on all source failures
                error = f"{type(caught).__name__}: {caught}"
                if isinstance(caught, PersistentDecodeLagError):
                    self.metrics.freshness_restart()
                else:
                    self.metrics.decode_error(error)
            finally:
                self.close_process()
            if stop_event.is_set():
                return
            self.metrics.restart(error)
            stop_event.wait(delay)
            delay = min(self.reconnect_max_seconds, delay * 2.0)

    def close_process(self) -> None:
        process, self.process = self.process, None
        metadata, self.metadata = self.metadata, None
        metadata_thread, self.metadata_thread = self.metadata_thread, None
        if process is None:
            return
        if process.stdout is not None:
            try:
                process.stdout.close()
            except OSError:
                pass
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1.0)
        if process.stderr is not None:
            try:
                process.stderr.close()
            except OSError:
                pass
        if metadata is not None:
            metadata.close()
        if metadata_thread is not None:
            metadata_thread.join(timeout=1.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Decode the Bangboo Raspberry Pi UDP camera stream to ROS 2"
    )
    parser.add_argument("--input-url", default=DEFAULT_INPUT_URL)
    parser.add_argument("--topic", default="/camera/image_raw")
    parser.add_argument("--width", type=int, default=416)
    parser.add_argument("--height", type=int, default=312)
    parser.add_argument("--frame-id", default="raspberry_pi_camera")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--stream-timeout-seconds", type=float, default=3.0)
    parser.add_argument("--reconnect-min-seconds", type=float, default=0.5)
    parser.add_argument("--reconnect-max-seconds", type=float, default=8.0)
    parser.add_argument("--max-decode-lag-seconds", type=float, default=0.25)
    parser.add_argument("--baseline-window-seconds", type=float, default=5.0)
    parser.add_argument("--adaptive-rebase-lag-seconds", type=float, default=0.3)
    parser.add_argument("--adaptive-rebase-seconds", type=float, default=0.5)
    parser.add_argument("--restart-lag-seconds", type=float, default=0.5)
    parser.add_argument("--stale-restart-seconds", type=float, default=2.0)
    parser.add_argument("--metrics-seconds", type=float, default=5.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ffmpeg = shutil.which(args.ffmpeg)
    if ffmpeg is None:
        raise SystemExit(f"FFmpeg executable not found: {args.ffmpeg}")

    import rclpy
    from rclpy.duration import Duration
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image

    rclpy.init(args=None)
    node = rclpy.create_node("bangboo_udp_camera_bridge")
    qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
        lifespan=Duration(seconds=0.5),
    )
    publisher = node.create_publisher(Image, args.topic, qos)
    slot = LatestFrameSlot()
    metrics = BridgeMetrics()
    stop_event = threading.Event()
    decoder = FFmpegFrameDecoder(
        command=build_ffmpeg_command(
            ffmpeg,
            args.input_url,
            args.width,
            args.height,
            args.stream_timeout_seconds,
        ),
        width=args.width,
        height=args.height,
        slot=slot,
        metrics=metrics,
        reconnect_min_seconds=args.reconnect_min_seconds,
        reconnect_max_seconds=args.reconnect_max_seconds,
        max_decode_lag_seconds=args.max_decode_lag_seconds,
        baseline_window_seconds=args.baseline_window_seconds,
        adaptive_rebase_lag_seconds=args.adaptive_rebase_lag_seconds,
        adaptive_rebase_seconds=args.adaptive_rebase_seconds,
        restart_lag_seconds=args.restart_lag_seconds,
        stale_restart_seconds=args.stale_restart_seconds,
    )
    decoder_thread = threading.Thread(
        target=decoder.run,
        args=(stop_event,),
        name="udp-camera-decoder",
        daemon=True,
    )
    decoder_thread.start()
    last_sequence = 0
    latest_packet = None
    next_metrics_at = time.monotonic() + max(1.0, args.metrics_seconds)
    node.get_logger().info(
        f"input={args.input_url} topic={args.topic} size={args.width}x{args.height}"
    )
    try:
        while rclpy.ok() and not stop_event.is_set():
            packet = slot.take_after(last_sequence, 0.1)
            rclpy.spin_once(node, timeout_sec=0.0)
            if packet is not None:
                latest_packet = packet
                message = Image()
                message.header.stamp = node.get_clock().now().to_msg()
                message.header.frame_id = encode_frame_ref_header(
                    packet.frame_ref, args.frame_id
                )
                message.height = args.height
                message.width = args.width
                message.encoding = "bgr8"
                message.is_bigendian = False
                message.step = args.width * 3
                message.data = packet.frame.tobytes()
                publisher.publish(message)
                last_sequence = packet.sequence
                metrics.published_frame(time.monotonic())
            if time.monotonic() >= next_metrics_at:
                snapshot = metrics.snapshot(slot)
                snapshot["latest_frame_age_ms"] = (
                    round(
                        max(0.0, time.monotonic() - latest_packet.monotonic_at) * 1000.0,
                        2,
                    )
                    if latest_packet is not None else None
                )
                node.get_logger().info(json.dumps(snapshot, ensure_ascii=False))
                next_metrics_at = time.monotonic() + max(1.0, args.metrics_seconds)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        slot.wake()
        decoder.close_process()
        decoder_thread.join(timeout=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
