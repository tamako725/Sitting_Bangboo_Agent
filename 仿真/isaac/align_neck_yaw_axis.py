#!/usr/bin/env python3
"""Align neck-yaw joint frames to the shared RSS/yaw mounting-face normal."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_USD = ROOT / "complete_robot_usd_mjcf_portable/models/complete_robot_closed_chain.usd"
DEFAULT_MESH = ROOT / "complete_robot_usd_mjcf_portable/assets/visual_meshes/neck yaw.STL"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--usd", type=Path, default=DEFAULT_USD)
parser.add_argument("--mesh", type=Path, default=DEFAULT_MESH)
parser.add_argument("--dry-run", action="store_true")
AppLauncher.add_app_launcher_args(parser)
ARGS = parser.parse_args()
ARGS.usd = ARGS.usd.resolve()
ARGS.mesh = ARGS.mesh.resolve()
if not ARGS.usd.is_file():
    parser.error(f"USD does not exist: {ARGS.usd}")
if not ARGS.mesh.is_file():
    parser.error(f"yaw mesh does not exist: {ARGS.mesh}")

APP = AppLauncher(ARGS).app

import omni.usd  # noqa: E402
from isaaclab.sim import utils as sim_utils  # noqa: E402
from pxr import Gf, UsdPhysics  # noqa: E402

from yaw_mesh_alignment import (  # noqa: E402
    dominant_face_normal,
    matrix_to_quaternion_wxyz,
    neck_yaw_joint_frames,
)


def gf_quaternion(matrix) -> Gf.Quatf:
    quaternion = matrix_to_quaternion_wxyz(matrix)
    return Gf.Quatf(
        float(quaternion[0]),
        Gf.Vec3f(float(quaternion[1]), float(quaternion[2]), float(quaternion[3])),
    )


def main() -> int:
    if not sim_utils.open_stage(str(ARGS.usd)):
        raise RuntimeError(f"Could not open {ARGS.usd}")
    stage = omni.usd.get_context().get_stage()
    matches = [
        prim for prim in stage.Traverse()
        if prim.GetName() == "neck_yaw" and prim.IsA(UsdPhysics.RevoluteJoint)
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one neck_yaw revolute joint; found {len(matches)}")

    joint = UsdPhysics.RevoluteJoint(matches[0])
    before0 = joint.GetLocalRot0Attr().Get()
    before1 = joint.GetLocalRot1Attr().Get()
    mesh_normal = dominant_face_normal(ARGS.mesh)
    parent_matrix, child_matrix, neutral_matrix = neck_yaw_joint_frames(mesh_normal)
    parent_frame = gf_quaternion(parent_matrix)
    child_frame = gf_quaternion(child_matrix)
    neutral_frame = gf_quaternion(neutral_matrix)

    # Both bodies share the same physical mounting-face normal, so their joint
    # frames must be equal and retain zero relative rotation.  The task-space
    # solver holds the RSS parent at neutral_matrix, making both Mesh faces and
    # this bearing axis vertical in world coordinates.
    joint.CreateAxisAttr().Set(UsdPhysics.Tokens.x)
    joint.CreateLocalRot0Attr().Set(parent_frame)
    joint.CreateLocalRot1Attr().Set(child_frame)
    if not ARGS.dry_run:
        stage.GetRootLayer().Save()
    print(
        f"neck_yaw={matches[0].GetPath()} dry_run={ARGS.dry_run} "
        f"mesh_normal={mesh_normal.tolist()} neutral_body_rotation={neutral_frame} "
        f"localRot0={before0}->{parent_frame} localRot1={before1}->{child_frame}",
        flush=True,
    )
    return 0


try:
    raise SystemExit(main())
finally:
    APP.close()
