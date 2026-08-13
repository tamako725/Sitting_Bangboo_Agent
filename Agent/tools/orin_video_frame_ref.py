"""Helpers for returning the Pi MPEG-TS frame identity from an Orin PyAV decoder.

This module deliberately does not import PyAV so it can be copied/imported by
the TensorRT vision sender without adding another dependency at import time.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any


def stream_session_id(container: Any) -> str:
    """Read the Pi stream UUID embedded as the MPEG-TS service name."""
    for program in getattr(container, "programs", ()):
        metadata = getattr(program, "metadata", None)
        if isinstance(metadata, dict):
            value = metadata.get("service_name")
            if isinstance(value, str) and value.startswith("pi-camera-"):
                return value
    metadata = getattr(container, "metadata", None)
    if isinstance(metadata, dict):
        value = metadata.get("service_name")
        if isinstance(value, str) and value.startswith("pi-camera-"):
            return value
    raise ValueError("MPEG-TS stream does not expose a Bangboo service/session ID")


def frame_reference(frame: Any, session_id: str, *, fps: float = 20.0) -> dict:
    """Build the exact frame_ref object accepted by the Pi Agent API."""
    pts = getattr(frame, "pts", None)
    time_base = getattr(frame, "time_base", None)
    if isinstance(pts, bool) or not isinstance(pts, int) or pts < 0:
        raise ValueError("decoded frame has no non-negative integer PTS")
    if time_base is None:
        raise ValueError("decoded frame has no time base")
    base = Fraction(time_base)
    if base <= 0:
        raise ValueError("decoded frame time base must be positive")
    exact_frame = Fraction(pts) * base * Fraction(str(float(fps)))
    frame_id = round(float(exact_frame))
    if abs(float(exact_frame) - frame_id) > 0.05:
        raise ValueError("decoded frame PTS is not aligned to the configured frame rate")
    return {
        "stream_session_id": str(session_id),
        "frame_id": frame_id,
        "video_pts": pts,
        "video_time_base_num": base.numerator,
        "video_time_base_den": base.denominator,
    }
