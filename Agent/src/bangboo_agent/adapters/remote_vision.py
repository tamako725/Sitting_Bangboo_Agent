from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import time

from ..state_io import read_json
from .camera import neutral_state


class RemoteVisionInput:
    """Read the receiver's latest-only snapshot and apply Pi-local TTL."""

    def __init__(self, config: dict):
        self.snapshot_path = Path(config["snapshot"])
        self.ttl_seconds = max(0.01, float(config.get("vision_ttl_seconds", 0.5)))
        self.allowed_source = str(config.get("allowed_source", "orin"))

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

        state = deepcopy(snapshot["state"])
        state["frame_monotonic_at"] = received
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
            "recognizer": state.get("recognizer", "remote_orin"),
        }
        return state
