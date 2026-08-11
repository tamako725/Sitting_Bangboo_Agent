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
import shutil
import subprocess
import threading
import time
from typing import Callable


DEFAULT_INPUT_URL = (
    "udp://0.0.0.0:5000"
    "?fifo_size=4096&overrun_nonfatal=1&buffer_size=1048576"
)


@dataclass(frozen=True)
class FramePacket:
    sequence: int
    received_at: float
    monotonic_at: float
    frame: object


class LatestFrameSlot:
    """Thread-safe one-frame mailbox with observable overwrite accounting."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._packet: FramePacket | None = None
        self._next_sequence = 1
        self._last_taken_sequence = 0
        self.overwritten = 0

    def put(self, frame, *, received_at: float, monotonic_at: float) -> FramePacket:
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


class BridgeMetrics:
    def __init__(self, window_seconds: float = 3.0) -> None:
        self.window_seconds = max(1.0, float(window_seconds))
        self.lock = threading.Lock()
        self.decoded = deque()
        self.published = deque()
        self.restarts = 0
        self.decode_errors = 0
        self.last_error: str | None = None

    def event(self, values: deque, now: float) -> None:
        values.append(now)
        while values and now - values[0] > self.window_seconds:
            values.popleft()

    def decoded_frame(self, now: float) -> None:
        with self.lock:
            self.event(self.decoded, now)
            self.last_error = None

    def published_frame(self, now: float) -> None:
        with self.lock:
            self.event(self.published, now)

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

    def snapshot(self, slot: LatestFrameSlot) -> dict:
        with self.lock:
            now = time.monotonic()
            for values in (self.decoded, self.published):
                while values and now - values[0] > self.window_seconds:
                    values.popleft()
            return {
                "decoded_fps": round(self._rate(self.decoded), 2),
                "published_fps": round(self._rate(self.published), 2),
                "overwritten_frames": slot.overwritten,
                "decoder_restarts": self.restarts,
                "decode_errors": self.decode_errors,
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
        "-loglevel", "warning",
        "-nostdin",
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
        self.process_factory = process_factory
        self.process = None

    def _decode_process(self, stop_event: threading.Event) -> None:
        import numpy as np

        self.process = self.process_factory(
            self.command,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
            start_new_session=True,
        )
        if self.process.stdout is None:
            raise RuntimeError("FFmpeg stdout pipe was not created")
        while not stop_event.is_set():
            payload = read_exact(self.process.stdout, self.frame_bytes)
            if payload is None:
                code = self.process.poll()
                raise RuntimeError(f"FFmpeg stream ended (exit={code})")
            monotonic_at = time.monotonic()
            frame = np.frombuffer(payload, dtype=np.uint8).reshape(
                self.height, self.width, 3
            ).copy()
            self.slot.put(
                frame,
                received_at=time.time(),
                monotonic_at=monotonic_at,
            )
            self.metrics.decoded_frame(monotonic_at)

    def run(self, stop_event: threading.Event) -> None:
        delay = self.reconnect_min_seconds
        while not stop_event.is_set():
            error = None
            try:
                self._decode_process(stop_event)
                delay = self.reconnect_min_seconds
            except Exception as caught:  # decoder must reconnect on all source failures
                error = f"{type(caught).__name__}: {caught}"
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
                message.header.frame_id = args.frame_id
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
