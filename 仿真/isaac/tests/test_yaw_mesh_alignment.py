from __future__ import annotations

import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np


ISAAC_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ISAAC_DIR.parents[1]
sys.path.insert(0, str(ISAAC_DIR))

from yaw_mesh_alignment import (  # noqa: E402
    dominant_face_normal,
    neck_yaw_joint_frames,
)


YAW_MESH = (
    REPO_ROOT
    / "complete_robot_usd_mjcf_portable/assets/visual_meshes/neck yaw.STL"
)


def test_neck_yaw_mesh_dominant_face_is_the_vertical_reference() -> None:
    mesh_normal = dominant_face_normal(YAW_MESH)

    np.testing.assert_allclose(
        mesh_normal,
        (-0.0095976, -0.1600406, 0.9870639),
        atol=2.0e-5,
    )
    assert math.degrees(math.acos(float(mesh_normal[2]))) > 9.0


def test_shared_joint_frames_rely_on_rss_platform_leveling() -> None:
    mesh_normal = dominant_face_normal(YAW_MESH)
    parent_frame, child_frame, neutral_rotation = neck_yaw_joint_frames(mesh_normal)

    world_up = np.asarray((0.0, 0.0, 1.0))
    joint_axis = np.asarray((1.0, 0.0, 0.0))
    np.testing.assert_allclose(parent_frame @ joint_axis, mesh_normal, atol=1.0e-10)
    np.testing.assert_allclose(child_frame @ joint_axis, mesh_normal, atol=1.0e-10)
    np.testing.assert_allclose(neutral_rotation @ mesh_normal, world_up, atol=1.0e-10)
    np.testing.assert_allclose(parent_frame, child_frame, atol=1.0e-10)
    np.testing.assert_allclose(neutral_rotation @ parent_frame @ joint_axis, world_up, atol=1.0e-10)


def test_portable_mjcf_shares_rss_platform_yaw_frame() -> None:
    mjcf = REPO_ROOT / "complete_robot_usd_mjcf_portable/models/complete_robot_closed_chain.xml"
    body = ET.parse(mjcf).find(".//body[@name='neck_yaw']")
    assert body is not None
    joint = body.find("./joint[@name='neck_yaw']")
    assert joint is not None

    w, x, y, z = (float(value) for value in body.attrib.get("quat", "1 0 0 0").split())
    body_rotation = np.asarray(
        (
            (1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)),
            (2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)),
            (2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)),
        )
    )
    mesh_normal = dominant_face_normal(YAW_MESH)
    local_joint_axis = np.asarray([float(value) for value in joint.attrib["axis"].split()])
    world_up = np.asarray((0.0, 0.0, 1.0))
    # The child has no private leveling rotation; its mounting face and axis
    # match the RSS parent.  The task-space solver levels both as one assembly.
    np.testing.assert_allclose(body_rotation @ mesh_normal, mesh_normal, atol=1.0e-10)
    np.testing.assert_allclose(body_rotation @ local_joint_axis, mesh_normal, atol=1.0e-10)
