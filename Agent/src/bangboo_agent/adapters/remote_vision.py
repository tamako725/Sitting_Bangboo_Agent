from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import time

from ..state_io import read_json
from ..video_frame_clock import VideoFrameClock
from .camera import neutral_state


class RemoteVisionInput:
    """Read the receiver's latest-only snapshot and apply Pi-local TTL."""

    def __init__(self, config: dict):
        self.snapshot_path = Path(config["snapshot"])
        self.ttl_seconds = max(0.01, float(config.get("vision_ttl_seconds", 0.5)))
        self.allowed_source = str(config.get("allowed_source", "orin"))
        self.require_frame_timestamp = bool(
            config.get("require_frame_timestamp", False)
        )
        clock_path = config.get("frame_clock_snapshot")
        clock_socket = config.get("frame_clock_socket")
        self.frame_clock = (
            VideoFrameClock(
                clock_path,
                socket_path=clock_socket,
                history_seconds=float(
                    config.get("frame_clock_history_seconds", 8.0)
                ),
                max_age_seconds=float(
                    config.get("frame_timestamp_max_age_seconds", 0.75)
                ),
                future_tolerance_seconds=float(
                    config.get("frame_timestamp_future_tolerance_seconds", 0.05)
                ),
            )
            if clock_path or clock_socket
            else None
        )

    def _clock_diagnostics(self, now: float) -> dict | None:
        return self.frame_clock.snapshot(now) if self.frame_clock is not None else None

    def read(self, monotonic_now: float | None = None) -> dict:
        now = time.monotonic() if monotonic_now is None else float(monotonic_now)
        snapshot = read_json(self.snapshot_path)
        if not isinstance(snapshot, dict):
            return neutral_state("remote_unavailable", "remote vision snapshot is not ready")
        try:
            received = float(snapshot["received_monotonic"])
            sequence = int(snapshot["sequence"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return neutral_state("remote_invalid", "invalid remote vision snapshot")
        if (
            snapshot.get("schema_version") != 1
            or snapshot.get("source") != self.allowed_source
            or not math.isfinite(received)
            or sequence < 1
            or not isinstance(snapshot.get("state"), dict)
        ):
            return neutral_state("remote_invalid", "invalid remote vision snapshot")
        clock_reset = now < received
        age = max(0.0, now - received)
        if clock_reset or age > self.ttl_seconds:
            state = neutral_state("remote_stale", "remote vision input exceeded TTL")
            state["meta"].update({
                "source": snapshot.get("source"),
                "session_id": snapshot.get("session_id"),
                "sequence": sequence,
                "received_monotonic": received,
                "age_seconds": round(age, 3),
            })
            # Preserve the actual local receive point so Coordinator health
            # reports the same age used for the TTL decision.
            state["meta"]["monotonic_at"] = received
            return state

        frame_ref = snapshot.get("frame_ref")
        resolved_frame = None
        frame_error = None
        if isinstance(frame_ref, dict) and self.frame_clock is not None:
            resolved_frame, frame_error = self.frame_clock.resolve(frame_ref, now)
        elif frame_ref is not None:
            frame_error = "frame_clock_not_configured"
        elif self.require_frame_timestamp:
            frame_error = "frame_reference_missing"

        if frame_error is not None:
            state = neutral_state(
                "remote_stale", f"remote vision frame timestamp rejected: {frame_error}"
            )
            state["meta"].update({
                "source": snapshot.get("source"),
                "session_id": snapshot.get("session_id"),
                "sequence": sequence,
                "received_monotonic": received,
                "frame_ref": frame_ref,
                "frame_timestamp_error": frame_error,
                "frame_clock": self._clock_diagnostics(now),
            })
            state["meta"]["monotonic_at"] = received
            return state

        state = deepcopy(snapshot["state"])
        frame_monotonic_at = (
            float(resolved_frame["capture_monotonic_at"])
            if resolved_frame is not None
            else received
        )
        state["frame_monotonic_at"] = frame_monotonic_at
        state["frame_timestamp_exact"] = resolved_frame is not None
        state["meta"] = {
            "line": "B",
            "status": "ok",
            "error": None,
            "captured_at": snapshot.get("captured_at"),
            # Only this Pi-local clock participates in freshness and face
            # tracking. The Orin monotonic value is diagnostic metadata.
            "monotonic_at": received,
            "remote_monotonic_at": snapshot.get("remote_monotonic_at"),
            "received_at": snapshot.get("received_at"),
            "source": snapshot.get("source"),
            "session_id": snapshot.get("session_id"),
            "sequence": sequence,
            "transport_age_ms": snapshot.get("transport_age_ms"),
            "age_seconds": round(age, 3),
            "frame_timestamp_source": (
                "pi_video_frame_clock" if resolved_frame is not None else "receive_fallback"
            ),
            "frame_ref": frame_ref,
            "frame_capture_monotonic_at": frame_monotonic_at,
            "frame_capture_age_seconds": (
                round(float(resolved_frame["capture_age_seconds"]), 6)
                if resolved_frame is not None
                else round(age, 6)
            ),
            "frame_clock": self._clock_diagnostics(now),
            "recognizer": state.get("recognizer", "remote_orin"),
        }
        return state
