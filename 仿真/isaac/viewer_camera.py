"""Default native Isaac Viewer camera contract for the closed-chain robot."""

from __future__ import annotations


def default_front_camera_view() -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return an eye/target pair centered on the robot's +X front axis."""
    return (0.62, 0.0, 0.24), (0.0, 0.0, 0.10)
