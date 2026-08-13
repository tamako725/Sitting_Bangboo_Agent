from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import socket
import stat
import struct
import time

from .state_io import read_json


FRAME_CLOCK_MAGIC = b"BFC2"
FRAME_CLOCK_VERSION = 2
FRAME_CLOCK_FLAG_SENSOR_TIMESTAMP = 1
FRAME_CLOCK_HEADER = struct.Struct("!4sBBHIIQQQ")
MAX_STREAM_SESSION_BYTES = 128


def encode_frame_clock_record(
    stream_session_id: str,
    frame_id: int,
    video_pts: int,
    capture_monotonic_ns: int,
    *,
    video_time_base_num: int = 1,
    video_time_base_den: int = 90_000,
    flags: int = FRAME_CLOCK_FLAG_SENSOR_TIMESTAMP,
) -> bytes:
    """Encode one fixed-header, variable-session Unix datagram."""
    session = str(stream_session_id).encode("utf-8")
    if not session or len(session) > MAX_STREAM_SESSION_BYTES:
        raise ValueError("stream session id must contain 1..128 UTF-8 bytes")
    integers = (
        int(frame_id),
        int(video_pts),
        int(capture_monotonic_ns),
        int(video_time_base_num),
        int(video_time_base_den),
        int(flags),
    )
    if any(value < 0 for value in integers):
        raise ValueError("frame clock integer fields must be non-negative")
    if video_time_base_num < 1 or video_time_base_den < 1:
        raise ValueError("video time base must be positive")
    return FRAME_CLOCK_HEADER.pack(
        FRAME_CLOCK_MAGIC,
        FRAME_CLOCK_VERSION,
        len(session),
        int(flags),
        int(video_time_base_num),
        int(video_time_base_den),
        int(frame_id),
        int(video_pts),
        int(capture_monotonic_ns),
    ) + session


def decode_frame_clock_record(payload: bytes) -> dict:
    if len(payload) < FRAME_CLOCK_HEADER.size:
        raise ValueError("frame clock datagram is shorter than its header")
    (
        magic,
        version,
        session_length,
        flags,
        time_base_num,
        time_base_den,
        frame_id,
        video_pts,
        capture_monotonic_ns,
    ) = FRAME_CLOCK_HEADER.unpack_from(payload)
    if magic != FRAME_CLOCK_MAGIC or version != FRAME_CLOCK_VERSION:
        raise ValueError("unsupported frame clock datagram")
    if session_length < 1 or session_length > MAX_STREAM_SESSION_BYTES:
        raise ValueError("invalid frame clock session length")
    if len(payload) != FRAME_CLOCK_HEADER.size + session_length:
        raise ValueError("frame clock datagram length mismatch")
    if time_base_num < 1 or time_base_den < 1 or capture_monotonic_ns < 1:
        raise ValueError("invalid frame clock timing fields")
    try:
        session_id = payload[FRAME_CLOCK_HEADER.size:].decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("frame clock session id is not UTF-8") from error
    return {
        "stream_session_id": session_id,
        "frame_id": frame_id,
        "video_pts": video_pts,
        "capture_monotonic_ns": capture_monotonic_ns,
        "video_time_base_num": time_base_num,
        "video_time_base_den": time_base_den,
        "flags": flags,
    }


class VideoFrameClock:
    """Resolve Orin frame references from a Pi-local in-memory ring.

    Version two receives tiny non-blocking Unix datagrams generated from
    libcamera SensorTimestamp metadata.  The legacy JSON snapshot remains a
    read-only fallback for rolling upgrades and focused tests; the optimized
    runtime does not write per-frame data to storage.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        socket_path: str | Path | None = None,
        history_seconds: float = 8.0,
        max_age_seconds: float = 0.75,
        future_tolerance_seconds: float = 0.05,
    ):
        self.path = Path(path) if path else None
        self.socket_path = Path(socket_path) if socket_path else None
        self.history_seconds = max(1.0, float(history_seconds))
        self.max_age_seconds = max(0.01, float(max_age_seconds))
        self.future_tolerance_seconds = max(0.0, float(future_tolerance_seconds))
        self._socket: socket.socket | None = None
        self._samples: deque[tuple[float, tuple[str, int, int]]] = deque()
        self._records: dict[tuple[str, int, int], dict] = {}
        self._latest_session_id: str | None = None
        self.received_datagrams = 0
        self.invalid_datagrams = 0
        self.out_of_order_datagrams = 0
        self.session_changes = 0
        self._latest_capture_monotonic_at: float | None = None
        if self.socket_path is not None:
            self._bind_socket()

    def _bind_socket(self) -> None:
        assert self.socket_path is not None
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            mode = self.socket_path.lstat().st_mode
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISSOCK(mode):
                raise ValueError(
                    f"frame clock socket path is not a socket: {self.socket_path}"
                )
            self.socket_path.unlink()
        receiver = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        receiver.setblocking(False)
        receiver.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        receiver.bind(str(self.socket_path))
        self.socket_path.chmod(0o600)
        self._socket = receiver

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None
        if self.socket_path is not None:
            try:
                mode = self.socket_path.lstat().st_mode
            except FileNotFoundError:
                return
            if stat.S_ISSOCK(mode):
                self.socket_path.unlink()

    def _drain_socket(self) -> None:
        if self._socket is None:
            return
        while True:
            try:
                payload = self._socket.recv(512)
            except BlockingIOError:
                break
            self.received_datagrams += 1
            try:
                record = decode_frame_clock_record(payload)
            except (TypeError, ValueError, OverflowError):
                self.invalid_datagrams += 1
                continue
            capture = record["capture_monotonic_ns"] / 1_000_000_000.0
            if not math.isfinite(capture):
                self.invalid_datagrams += 1
                continue
            session_id = record["stream_session_id"]
            if self._latest_session_id is not None and session_id != self._latest_session_id:
                self.session_changes += 1
                self._samples.clear()
                self._records.clear()
                self._latest_capture_monotonic_at = None
            self._latest_session_id = session_id
            if (
                self._latest_capture_monotonic_at is not None
                and capture < self._latest_capture_monotonic_at
            ):
                self.out_of_order_datagrams += 1
                continue
            self._latest_capture_monotonic_at = capture
            key = (session_id, record["frame_id"], record["video_pts"])
            normalized = {**record, "capture_monotonic_at": capture}
            if key not in self._records:
                self._samples.append((capture, key))
            self._records[key] = normalized
            cutoff = capture - self.history_seconds
            while self._samples and self._samples[0][0] < cutoff:
                _, expired_key = self._samples.popleft()
                self._records.pop(expired_key, None)
            maximum_samples = max(64, math.ceil(self.history_seconds * 120.0))
            while len(self._samples) > maximum_samples:
                _, expired_key = self._samples.popleft()
                self._records.pop(expired_key, None)

    def _resolve_memory(self, frame_ref: dict) -> tuple[dict | None, str | None]:
        if self._socket is None:
            return None, "clock_socket_not_configured"
        self._drain_socket()
        try:
            session_id = str(frame_ref["stream_session_id"])
            frame_id = int(frame_ref["frame_id"])
            video_pts = int(frame_ref["video_pts"])
            ref_num = int(frame_ref.get("video_time_base_num", 1))
            ref_den = int(frame_ref.get("video_time_base_den", 90_000))
        except (KeyError, TypeError, ValueError, OverflowError):
            return None, "invalid_frame_reference"
        if self._latest_session_id is None:
            return None, "clock_history_unavailable"
        if session_id != self._latest_session_id:
            return None, "stream_session_mismatch"
        match = self._records.get((session_id, frame_id, video_pts))
        if match is None:
            return None, "frame_not_in_clock_history"
        if (ref_num, ref_den) != (
            match["video_time_base_num"],
            match["video_time_base_den"],
        ):
            return None, "video_time_base_mismatch"
        return match, None

    def _resolve_snapshot(self, frame_ref: dict) -> tuple[dict | None, str | None]:
        if self.path is None:
            return None, "clock_snapshot_unavailable"
        snapshot = read_json(self.path)
        if not isinstance(snapshot, dict) or snapshot.get("schema_version") != 1:
            return None, "clock_snapshot_unavailable"
        if snapshot.get("stream_session_id") != frame_ref.get("stream_session_id"):
            return None, "stream_session_mismatch"
        try:
            frame_id = int(frame_ref["frame_id"])
            video_pts = int(frame_ref["video_pts"])
            ref_num = int(frame_ref.get("video_time_base_num", 1))
            ref_den = int(frame_ref.get("video_time_base_den", 90_000))
            clock_num = int(snapshot.get("video_time_base_num", 1))
            clock_den = int(snapshot.get("video_time_base_den", 90_000))
        except (KeyError, TypeError, ValueError, OverflowError):
            return None, "invalid_frame_reference"
        if (ref_num, ref_den) != (clock_num, clock_den):
            return None, "video_time_base_mismatch"
        match = None
        frames = snapshot.get("frames")
        if isinstance(frames, list):
            for candidate in reversed(frames):
                if not isinstance(candidate, dict):
                    continue
                if candidate.get("frame_id") == frame_id and candidate.get("video_pts") == video_pts:
                    match = candidate
                    break
        if match is None:
            return None, "frame_not_in_clock_history"
        try:
            capture = int(match["capture_monotonic_us"]) / 1_000_000.0
        except (KeyError, TypeError, ValueError, OverflowError):
            return None, "invalid_capture_timestamp"
        return {
            "capture_monotonic_at": capture,
            "stream_session_id": snapshot["stream_session_id"],
            "frame_id": frame_id,
            "video_pts": video_pts,
            "video_time_base_num": clock_num,
            "video_time_base_den": clock_den,
        }, None

    def resolve(self, frame_ref: dict, monotonic_now: float) -> tuple[dict | None, str | None]:
        match = None
        error = None
        if self._socket is not None:
            match, error = self._resolve_memory(frame_ref)
        if match is None and self.path is not None and (
            self._socket is None
            or error in {"clock_history_unavailable", "frame_not_in_clock_history"}
        ):
            match, error = self._resolve_snapshot(frame_ref)
        if match is None:
            return None, error or "clock_history_unavailable"
        try:
            capture = float(match["capture_monotonic_at"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return None, "invalid_capture_timestamp"
        if not math.isfinite(capture):
            return None, "invalid_capture_timestamp"
        age = float(monotonic_now) - capture
        if age < -self.future_tolerance_seconds:
            return None, "capture_timestamp_in_future"
        if age > self.max_age_seconds:
            return None, "capture_timestamp_stale"
        return {
            "capture_monotonic_at": capture,
            "capture_age_seconds": max(0.0, age),
            "stream_session_id": match["stream_session_id"],
            "frame_id": int(match["frame_id"]),
            "video_pts": int(match["video_pts"]),
            "video_time_base_num": int(match["video_time_base_num"]),
            "video_time_base_den": int(match["video_time_base_den"]),
        }, None

    def snapshot(self, monotonic_now: float | None = None) -> dict:
        now = time.monotonic() if monotonic_now is None else float(monotonic_now)
        self._drain_socket()
        return {
            "transport": "unix_datagram" if self._socket is not None else "json_snapshot",
            "socket_path": str(self.socket_path) if self.socket_path is not None else None,
            "sample_count": len(self._records),
            "history_seconds": self.history_seconds,
            "stream_session_id": self._latest_session_id,
            "latest_capture_age_seconds": (
                max(0.0, now - self._latest_capture_monotonic_at)
                if self._latest_capture_monotonic_at is not None
                else None
            ),
            "received_datagrams": self.received_datagrams,
            "invalid_datagrams": self.invalid_datagrams,
            "out_of_order_datagrams": self.out_of_order_datagrams,
            "session_changes": self.session_changes,
        }
