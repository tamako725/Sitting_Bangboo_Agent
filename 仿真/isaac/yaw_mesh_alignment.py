"""Geometry helpers for calibrating the neck-yaw joint from its visual mesh."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import struct

import numpy as np


def normalized(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=float)
    length = float(np.linalg.norm(value))
    if length <= 1.0e-12:
        raise ValueError("cannot normalize a zero-length vector")
    return value / length


def _binary_stl_triangles(path: Path) -> np.ndarray:
    payload = path.read_bytes()
    if len(payload) < 84:
        raise ValueError(f"STL is too short: {path}")
    triangle_count = struct.unpack_from("<I", payload, 80)[0]
    expected_size = 84 + 50 * triangle_count
    if len(payload) != expected_size:
        raise ValueError(f"expected a binary STL ({expected_size} bytes): {path}")
    record_dtype = np.dtype(
        [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
    )
    records = np.frombuffer(payload, dtype=record_dtype, offset=84, count=triangle_count)
    return records["vertices"].astype(float)


def dominant_face_normal(path: Path, *, decimals: int = 4) -> np.ndarray:
    """Return the area-dominant, upward-facing planar normal of a binary STL."""
    triangles = _binary_stl_triangles(Path(path))
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    valid = double_area > 1.0e-14
    normals = cross[valid] / double_area[valid, None]
    areas = 0.5 * double_area[valid]

    # STL surfaces contain both winding directions.  Treat +/-n as one plane
    # and choose the direction with positive Z for the ground-normal reference.
    normals[normals[:, 2] < 0.0] *= -1.0
    grouped_area: dict[tuple[float, float, float], float] = defaultdict(float)
    grouped_vector: dict[tuple[float, float, float], np.ndarray] = defaultdict(
        lambda: np.zeros(3, dtype=float)
    )
    for normal, area in zip(normals, areas, strict=True):
        key = tuple(np.round(normal, decimals))
        grouped_area[key] += float(area)
        grouped_vector[key] += normal * float(area)
    if not grouped_area:
        raise ValueError(f"STL contains no non-degenerate triangles: {path}")
    dominant = max(grouped_area, key=grouped_area.__getitem__)
    return normalized(grouped_vector[dominant])


def dominant_face_long_axis(path: Path) -> np.ndarray:
    """Return the principal in-plane axis of an STL's area-dominant face.

    The normal alone cannot distinguish an upright plate from the same plate
    rolled inside its own vertical plane.  Area-weighted PCA over the dominant
    planar triangles supplies the visual long axis needed for that distinction.
    The sign is intentionally unspecified; callers should compare its absolute
    alignment with their desired world axis.
    """
    triangles = _binary_stl_triangles(Path(path))
    face_normal = dominant_face_normal(path)
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    valid = double_area > 1.0e-14
    normals = np.zeros_like(cross)
    normals[valid] = cross[valid] / double_area[valid, None]
    selected = valid & (np.abs(normals @ face_normal) > 0.9999)
    if not np.any(selected):
        raise ValueError(f"STL contains no triangles on its dominant face: {path}")

    points = triangles[selected].reshape(-1, 3)
    weights = np.repeat(0.5 * double_area[selected], 3)
    centroid = np.average(points, axis=0, weights=weights)
    centered = points - centroid
    covariance = (centered * weights[:, None]).T @ centered / float(weights.sum())
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    long_axis = eigenvectors[:, int(np.argmax(eigenvalues))]
    # Numerical noise and small coplanar details can leave a normal component.
    long_axis -= face_normal * float(np.dot(long_axis, face_normal))
    return normalized(long_axis)


def rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the minimum-angle rotation matrix mapping source onto target."""
    source = normalized(source)
    target = normalized(target)
    cosine = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if cosine > 1.0 - 1.0e-12:
        return np.eye(3)
    if cosine < -1.0 + 1.0e-12:
        basis = np.eye(3)[int(np.argmin(np.abs(source)))]
        axis = normalized(np.cross(source, basis))
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    cross = np.cross(source, target)
    skew = np.array(
        ((0.0, -cross[2], cross[1]), (cross[2], 0.0, -cross[0]), (-cross[1], cross[0], 0.0))
    )
    return np.eye(3) + skew + skew @ skew * ((1.0 - cosine) / float(np.dot(cross, cross)))


def neck_yaw_joint_frames(mesh_normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build shared yaw frames and the RSS platform's calibrated zero rotation.

    USD's revolute axis remains joint-frame +X.  Both joint bodies share the
    same mounting-face normal, so both joint frames map +X to that normal and
    retain zero relative rotation.  The RSS solver rotates the parent platform
    by ``neutral_rotation`` so the face and yaw axis become world vertical.
    """
    x_axis = np.asarray((1.0, 0.0, 0.0))
    world_up = np.asarray((0.0, 0.0, 1.0))
    mesh_normal = normalized(mesh_normal)
    joint_frame = rotation_between(x_axis, mesh_normal)
    neutral_rotation = rotation_between(mesh_normal, world_up)
    return joint_frame, joint_frame.copy(), neutral_rotation


def matrix_to_quaternion_wxyz(matrix: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 rotation matrix to a normalized wxyz quaternion."""
    matrix = np.asarray(matrix, dtype=float)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        quaternion = np.asarray(
            (0.25 * scale, (matrix[2, 1] - matrix[1, 2]) / scale,
             (matrix[0, 2] - matrix[2, 0]) / scale, (matrix[1, 0] - matrix[0, 1]) / scale)
        )
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            scale = 2.0 * np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
            quaternion = np.asarray(
                ((matrix[2, 1] - matrix[1, 2]) / scale, 0.25 * scale,
                 (matrix[0, 1] + matrix[1, 0]) / scale, (matrix[0, 2] + matrix[2, 0]) / scale)
            )
        elif index == 1:
            scale = 2.0 * np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
            quaternion = np.asarray(
                ((matrix[0, 2] - matrix[2, 0]) / scale, (matrix[0, 1] + matrix[1, 0]) / scale,
                 0.25 * scale, (matrix[1, 2] + matrix[2, 1]) / scale)
            )
        else:
            scale = 2.0 * np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
            quaternion = np.asarray(
                ((matrix[1, 0] - matrix[0, 1]) / scale, (matrix[0, 2] + matrix[2, 0]) / scale,
                 (matrix[1, 2] + matrix[2, 1]) / scale, 0.25 * scale)
            )
    return normalized(quaternion)
