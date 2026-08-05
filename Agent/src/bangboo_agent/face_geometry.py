from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


# These values are the production simulator's URDF chain and the physical face
# display mount.  Coordinates use the robot base frame: +X forward, +Y left,
# +Z up.  Positive face azimuth points right, hence toward -Y.
PITCH_JOINT_ORIGIN = np.array((0.0010634, -0.01017, 0.038796))
ROLL_JOINT_ORIGIN = np.array((0.017387, -0.0053011, -0.0017959))
YAW_JOINT_ORIGIN = np.array((-0.01845, 0.0, 0.0739))
SCREEN_MOUNT_ORIGIN = np.array((0.085, 0.0, 0.036))
SCREEN_MOUNT_PITCH = math.radians(-25.0)
SCREEN_WIDTH = 0.148
SCREEN_HEIGHT = SCREEN_WIDTH * (262.0 / 640.0)
SCREEN_TOP_MIDPOINT_LOCAL = np.array((0.0035, 0.0, SCREEN_HEIGHT * 0.5))
SCREEN_FORWARD_LOCAL = np.array((1.0, 0.0, 0.0))


@dataclass(frozen=True)
class ScreenAimSolution:
    pitch: float
    yaw: float
    error_degrees: float
    reachable: bool
    pitch_saturated: bool
    yaw_saturated: bool


def _translation(offset: Iterable[float]) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = np.asarray(tuple(offset), dtype=np.float64)
    return transform


def _axis_rotation(axis: Iterable[float], angle: float) -> np.ndarray:
    direction = np.asarray(tuple(axis), dtype=np.float64)
    direction /= np.linalg.norm(direction)
    x, y, z = direction
    cosine = math.cos(float(angle))
    sine = math.sin(float(angle))
    complement = 1.0 - cosine
    rotation = np.array(
        [
            [
                cosine + x * x * complement,
                x * y * complement - z * sine,
                x * z * complement + y * sine,
            ],
            [
                y * x * complement + z * sine,
                cosine + y * y * complement,
                y * z * complement - x * sine,
            ],
            [
                z * x * complement - y * sine,
                z * y * complement + x * sine,
                cosine + z * z * complement,
            ],
        ],
        dtype=np.float64,
    )
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    return transform


def screen_transform(pitch: float, roll: float, yaw: float) -> np.ndarray:
    """Return the face-screen transform in the simulator/robot base frame."""
    transform = _translation(PITCH_JOINT_ORIGIN)
    transform @= _axis_rotation((0.0, -1.0, 0.0), pitch)
    transform @= _translation(ROLL_JOINT_ORIGIN)
    transform @= _axis_rotation((-1.0, 0.0, 0.0), roll)
    transform @= _translation(YAW_JOINT_ORIGIN)
    transform @= _axis_rotation((0.0, 0.0, -1.0), yaw)
    transform @= _translation(SCREEN_MOUNT_ORIGIN)
    transform @= _axis_rotation((0.0, 1.0, 0.0), SCREEN_MOUNT_PITCH)
    return transform


def screen_top_and_normal(
    pitch: float, roll: float, yaw: float
) -> tuple[np.ndarray, np.ndarray]:
    transform = screen_transform(pitch, roll, yaw)
    top_homogeneous = np.append(SCREEN_TOP_MIDPOINT_LOCAL, 1.0)
    top = (transform @ top_homogeneous)[:3]
    normal = transform[:3, :3] @ SCREEN_FORWARD_LOCAL
    normal /= np.linalg.norm(normal)
    return top, normal


def _camera_ray(azimuth: float, elevation: float) -> np.ndarray:
    horizontal = math.cos(float(elevation))
    return np.array(
        (
            horizontal * math.cos(float(azimuth)),
            -horizontal * math.sin(float(azimuth)),
            math.sin(float(elevation)),
        ),
        dtype=np.float64,
    )


def face_target_point(
    *,
    azimuth: float,
    elevation: float,
    distance: float,
    coordinate_frame: str,
    fixed_origin: Iterable[float],
    capture_pose: tuple[float, float, float],
) -> np.ndarray:
    """Convert one camera ray into the blue target point in robot-base metres."""
    if not math.isfinite(float(distance)) or float(distance) <= 0.0:
        raise ValueError("face target distance must be positive and finite")
    ray = _camera_ray(azimuth, elevation)
    mode = str(coordinate_frame)
    if mode == "fixed_robot_base":
        origin = np.asarray(tuple(fixed_origin), dtype=np.float64)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("fixed camera origin must contain three finite values")
        # A fixed preview camera reports angular error around the robot's
        # neutral viewing direction. Its centre ray therefore coincides with
        # the neutral screen normal, not the base frame's horizontal +X axis.
        # This transform stays fixed when the commanded head moves.
        neutral_rotation = screen_transform(0.0, 0.0, 0.0)[:3, :3]
        direction = neutral_rotation @ ray
        direction /= np.linalg.norm(direction)
        return origin + float(distance) * direction
    if mode == "head_mounted_screen":
        pitch, roll, yaw = (float(value) for value in capture_pose)
        transform = screen_transform(pitch, roll, yaw)
        top, _ = screen_top_and_normal(pitch, roll, yaw)
        direction = transform[:3, :3] @ ray
        direction /= np.linalg.norm(direction)
        return top + float(distance) * direction
    raise ValueError(f"unsupported face camera coordinate frame: {mode!r}")


def screen_aim_error_degrees(
    pitch: float,
    roll: float,
    yaw: float,
    target: Iterable[float],
) -> float:
    point = np.asarray(tuple(target), dtype=np.float64)
    if point.shape != (3,) or not np.isfinite(point).all():
        return float("inf")
    top, normal = screen_top_and_normal(pitch, roll, yaw)
    direction = point - top
    length = float(np.linalg.norm(direction))
    if length <= 1e-9:
        return float("inf")
    direction /= length
    return math.degrees(
        math.acos(float(np.clip(np.dot(normal, direction), -1.0, 1.0)))
    )


def _direction_angles(vector: np.ndarray) -> np.ndarray:
    unit = vector / np.linalg.norm(vector)
    return np.array(
        (
            math.atan2(float(unit[2]), math.hypot(float(unit[0]), float(unit[1]))),
            math.atan2(float(-unit[1]), float(unit[0])),
        ),
        dtype=np.float64,
    )


def _wrap_angle(value: float) -> float:
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


def _aim_residual(
    pitch: float, roll: float, yaw: float, target: np.ndarray
) -> np.ndarray:
    top, normal = screen_top_and_normal(pitch, roll, yaw)
    direction = target - top
    if float(np.linalg.norm(direction)) <= 1e-9:
        return np.array((math.pi, math.pi), dtype=np.float64)
    normal_angles = _direction_angles(normal)
    target_angles = _direction_angles(direction)
    return np.array(
        (
            normal_angles[0] - target_angles[0],
            _wrap_angle(normal_angles[1] - target_angles[1]),
        ),
        dtype=np.float64,
    )


def solve_screen_aim(
    target: Iterable[float],
    *,
    roll: float,
    initial_pitch: float,
    initial_yaw: float,
    pitch_limits: tuple[float, float],
    yaw_limits: tuple[float, float],
    tolerance_degrees: float = 0.05,
) -> ScreenAimSolution:
    """Solve pitch/yaw so the screen top-midpoint normal passes through target."""
    point = np.asarray(tuple(target), dtype=np.float64)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("face target point must contain three finite values")
    pitch_min, pitch_max = (float(value) for value in pitch_limits)
    yaw_min, yaw_max = (float(value) for value in yaw_limits)
    if pitch_min > pitch_max or yaw_min > yaw_max:
        raise ValueError("face aim limits must be ordered")
    values = np.array(
        (
            float(np.clip(initial_pitch, pitch_min, pitch_max)),
            float(np.clip(initial_yaw, yaw_min, yaw_max)),
        ),
        dtype=np.float64,
    )
    epsilon = 1e-5
    for _ in range(12):
        residual = _aim_residual(values[0], roll, values[1], point)
        if float(np.linalg.norm(residual)) <= math.radians(tolerance_degrees) * 0.5:
            break
        jacobian = np.empty((2, 2), dtype=np.float64)
        for index in range(2):
            shifted = values.copy()
            shifted[index] += epsilon
            plus = _aim_residual(shifted[0], roll, shifted[1], point)
            difference = plus - residual
            difference[1] = _wrap_angle(difference[1])
            jacobian[:, index] = difference / epsilon
        try:
            step = np.linalg.lstsq(jacobian, -residual, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        step = np.clip(step, -math.radians(12.0), math.radians(12.0))
        updated = values + step
        updated[0] = np.clip(updated[0], pitch_min, pitch_max)
        updated[1] = np.clip(updated[1], yaw_min, yaw_max)
        if float(np.linalg.norm(updated - values)) <= 1e-10:
            break
        values = updated

    error = screen_aim_error_degrees(values[0], roll, values[1], point)
    boundary_tolerance = 1e-7
    pitch_saturated = bool(
        abs(values[0] - pitch_min) <= boundary_tolerance
        or abs(values[0] - pitch_max) <= boundary_tolerance
    )
    yaw_saturated = bool(
        abs(values[1] - yaw_min) <= boundary_tolerance
        or abs(values[1] - yaw_max) <= boundary_tolerance
    )
    return ScreenAimSolution(
        pitch=float(values[0]),
        yaw=float(values[1]),
        error_degrees=float(error),
        reachable=bool(error <= float(tolerance_degrees)),
        pitch_saturated=pitch_saturated,
        yaw_saturated=yaw_saturated,
    )
