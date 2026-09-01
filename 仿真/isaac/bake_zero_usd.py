#!/usr/bin/env python3
"""Bake the canonical semantic-zero pose and an optional joint-rebased USD.

The source USD is never modified.  The calibrated output keeps the original
joint coordinates but opens in the solved visual zero pose.  The rebased
output additionally absorbs each active joint's semantic-zero angle into its
child joint frame, so all twelve active DriveAPI targets are zero in that same
pose.  Per-joint solver offsets preserve the existing task-space API.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import time

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "complete_robot_usd_mjcf_portable/models/complete_robot_closed_chain.usd"
DEFAULT_CALIBRATED = ROOT / "complete_robot_usd_mjcf_portable/models/complete_robot_closed_chain_calibrated_zero.usd"
DEFAULT_REBASED = ROOT / "complete_robot_usd_mjcf_portable/models/complete_robot_closed_chain_rebased_zero.usd"
SOLVER_ZERO_OFFSET_KEY = "bangboo:solverZeroOffsetDegrees"
ACTIVE_JOINTS = (
    "Left_arm_1_1", "Left_arm_2_1", "Right_arm_1_1", "Right_arm_2_1",
    "neck_1_1", "neck_2_1", "neck_3_1", "neck_yaw",
    "Left_ear_1_1", "Left_ear_2_1", "Right_ear_1_1", "Right_ear_2_1",
)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
parser.add_argument("--calibrated-output", type=Path, default=DEFAULT_CALIBRATED)
parser.add_argument("--rebased-output", type=Path, default=DEFAULT_REBASED)
parser.add_argument("--settle-seconds", type=float, default=2.0)
AppLauncher.add_app_launcher_args(parser)
ARGS = parser.parse_args()
ARGS.source = ARGS.source.resolve()
ARGS.calibrated_output = ARGS.calibrated_output.resolve()
ARGS.rebased_output = ARGS.rebased_output.resolve()
if not ARGS.source.is_file():
    parser.error(f"source USD does not exist: {ARGS.source}")
if ARGS.source in (ARGS.calibrated_output, ARGS.rebased_output):
    parser.error("outputs must not overwrite the source USD")
if ARGS.calibrated_output == ARGS.rebased_output:
    parser.error("calibrated and rebased outputs must differ")
if ARGS.settle_seconds <= 0.0:
    parser.error("--settle-seconds must be positive")
APP = AppLauncher(ARGS).app


import numpy as np  # noqa: E402
import omni.physics.tensors as physics_tensors  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaaclab.sim import utils as sim_utils  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from task_space_control import nominal_tasks, TaskSpaceSolver  # noqa: E402


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def unique(stage: Usd.Stage, name: str, predicate):
    found = [prim for prim in stage.Traverse() if prim.GetName() == name and predicate(prim)]
    if len(found) != 1:
        raise RuntimeError(f"Expected one {name!r}; found {len(found)}")
    return found[0]


def quatf(value) -> Gf.Quatf:
    imaginary = value.GetImaginary()
    return Gf.Quatf(
        float(value.GetReal()),
        Gf.Vec3f(float(imaginary[0]), float(imaginary[1]), float(imaginary[2])),
    ).GetNormalized()


def frame_axes(world_matrix: Gf.Matrix4d, local_rotation) -> np.ndarray:
    rotation = Gf.Rotation(local_rotation)
    columns = []
    for basis in (Gf.Vec3d(1.0, 0.0, 0.0), Gf.Vec3d(0.0, 1.0, 0.0), Gf.Vec3d(0.0, 0.0, 1.0)):
        direction = world_matrix.TransformDir(rotation.TransformDir(basis)).GetNormalized()
        columns.append(np.asarray(direction, dtype=float))
    return np.column_stack(columns)


def rotation_error_degrees(first: np.ndarray, second: np.ndarray) -> float:
    relative = first.T @ second
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def body_world_matrix(stage: Usd.Stage, path: str) -> Gf.Matrix4d:
    if not path:
        return Gf.Matrix4d(1.0)
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        raise RuntimeError(f"joint body target does not exist: {path}")
    return omni.usd.get_world_transform_matrix(prim)


def rebase_active_joint(stage: Usd.Stage, prim, zero_degrees: float) -> float:
    joint = UsdPhysics.RevoluteJoint(prim)
    body0_targets = joint.GetBody0Rel().GetTargets()
    body1_targets = joint.GetBody1Rel().GetTargets()
    if len(body0_targets) > 1 or len(body1_targets) != 1:
        raise RuntimeError(f"unsupported active joint body relations: {prim.GetPath()}")
    body0 = body_world_matrix(stage, str(body0_targets[0])) if body0_targets else Gf.Matrix4d(1.0)
    body1 = body_world_matrix(stage, str(body1_targets[0]))
    local0 = joint.GetLocalRot0Attr().Get() or Gf.Quatf(1.0)
    local1 = joint.GetLocalRot1Attr().Get() or Gf.Quatf(1.0)
    frame0 = frame_axes(body0, local0)

    # UsdPhysics.RevoluteJoint's schema fallback is X.  Some source joints rely
    # on that fallback and therefore return an empty authored value here.
    axis_name = str(joint.GetAxisAttr().Get() or "X")
    axis = {
        "X": Gf.Vec3d(1.0, 0.0, 0.0),
        "Y": Gf.Vec3d(0.0, 1.0, 0.0),
        "Z": Gf.Vec3d(0.0, 0.0, 1.0),
    }.get(axis_name)
    if axis is None:
        raise RuntimeError(f"unsupported revolute axis {axis_name!r}: {prim.GetPath()}")

    candidates = []
    for sign in (-1.0, 1.0):
        delta = quatf(Gf.Rotation(axis, sign * zero_degrees).GetQuat())
        candidates.extend((quatf(local1 * delta), quatf(delta * local1)))
    scored = [
        (rotation_error_degrees(frame0, frame_axes(body1, candidate)), candidate)
        for candidate in candidates
    ]
    error_degrees, selected = min(scored, key=lambda item: item[0])
    if error_degrees > 0.1:
        raise RuntimeError(
            f"could not rebase {prim.GetPath()} at {zero_degrees:.6f} deg; "
            f"best joint-frame error={error_degrees:.6f} deg"
        )
    joint.GetLocalRot1Attr().Set(selected)
    prim.SetCustomDataByKey(SOLVER_ZERO_OFFSET_KEY, float(zero_degrees))
    drive = UsdPhysics.DriveAPI.Get(prim, UsdPhysics.Tokens.angular)
    drive.CreateTargetPositionAttr().Set(0.0)
    drive.CreateTargetVelocityAttr().Set(0.0)
    return error_degrees


def set_layer_metadata(stage: Usd.Stage, mode: str, source: Path) -> None:
    layer = stage.GetRootLayer()
    metadata = dict(layer.customLayerData)
    metadata.update({
        "bangboo:zeroPoseMode": mode,
        "bangboo:zeroPoseSource": source.name,
        "bangboo:zeroPoseCreatedUnix": float(time.time()),
    })
    layer.customLayerData = metadata


def transform_matrix(transform: np.ndarray) -> Gf.Matrix4d:
    position = transform[:3]
    x, y, z, w = transform[3:7]
    matrix = Gf.Matrix4d(1.0)
    matrix.SetRotate(Gf.Quatd(float(w), Gf.Vec3d(float(x), float(y), float(z))))
    matrix.SetTranslateOnly(Gf.Vec3d(*map(float, position)))
    return matrix


def bake_rigid_body_transforms(stage: Usd.Stage, simulation) -> int:
    body_prims = [
        prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    world_matrices = {}
    for prim in body_prims:
        view = simulation.create_rigid_body_view(str(prim.GetPath()))
        transform = np.asarray(view.get_transforms()[0], dtype=float)
        if transform.shape != (7,) or not np.all(np.isfinite(transform)):
            raise RuntimeError(f"invalid PhysX transform for {prim.GetPath()}: {transform}")
        world_matrices[str(prim.GetPath())] = transform_matrix(transform)

    for prim in body_prims:
        parent = prim.GetParent()
        parent_world = world_matrices.get(str(parent.GetPath()))
        if parent_world is None:
            parent_world = omni.usd.get_world_transform_matrix(parent)
        # Gf uses row-vector transform composition: world = local * parent.
        local_matrix = world_matrices[str(prim.GetPath())] * parent_world.GetInverse()
        xformable = UsdGeom.Xformable(prim)
        for prop in list(prim.GetProperties()):
            if prop.GetName().startswith("xformOp:"):
                prim.RemoveProperty(prop.GetName())
        xformable.ClearXformOpOrder()
        xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
            local_matrix.ExtractTranslation()
        )
        xformable.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(
            quatf(Gf.Transform(local_matrix).GetRotation().GetQuat())
        )
    return len(body_prims)


def main() -> None:
    source_digest = digest(ARGS.source)
    if not sim_utils.open_stage(str(ARGS.source)):
        raise RuntimeError(f"Could not open {ARGS.source}")
    stage = omni.usd.get_context().get_stage()
    scenes = [UsdPhysics.Scene(prim) for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
    if len(scenes) != 1:
        raise RuntimeError(f"Expected one PhysicsScene; found {len(scenes)}")
    scenes[0].CreateGravityMagnitudeAttr().Set(0.0)

    targets_rad = TaskSpaceSolver().solve(nominal_tasks())
    targets_deg = {name: math.degrees(targets_rad[name]) for name in ACTIVE_JOINTS}
    for name, target_degrees in targets_deg.items():
        prim = unique(stage, name, lambda value: value.IsA(UsdPhysics.RevoluteJoint))
        drive = UsdPhysics.DriveAPI.Apply(prim, UsdPhysics.Tokens.angular)
        drive.CreateTypeAttr().Set(UsdPhysics.Tokens.force)
        drive.CreateStiffnessAttr().Set(20.0)
        drive.CreateDampingAttr().Set(0.5)
        drive.CreateMaxForceAttr().Set(
            2.0 if name.startswith("neck") else (0.3 if "ear" in name else 0.5)
        )
        drive.CreateTargetPositionAttr().Set(target_degrees)
        drive.CreateTargetVelocityAttr().Set(0.0)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    APP.update()
    simulation = physics_tensors.create_simulation_view("numpy")
    started = time.monotonic()
    while APP.is_running() and time.monotonic() - started < ARGS.settle_seconds:
        APP.update()
    timeline.pause()
    body_count = bake_rigid_body_transforms(stage, simulation)
    print(f"[zero-usd] baked_rigid_bodies={body_count}", flush=True)

    ARGS.calibrated_output.parent.mkdir(parents=True, exist_ok=True)
    set_layer_metadata(stage, "calibrated_semantic_zero", ARGS.source)
    if not stage.Export(str(ARGS.calibrated_output)):
        raise RuntimeError(f"failed to export {ARGS.calibrated_output}")
    print(f"[zero-usd] scheme1={ARGS.calibrated_output}", flush=True)
    print(
        "[zero-usd] nominal_active_degrees="
        + ",".join(f"{name}:{targets_deg[name]:.8f}" for name in ACTIVE_JOINTS),
        flush=True,
    )

    maximum_frame_error = 0.0
    for name in ACTIVE_JOINTS:
        prim = unique(stage, name, lambda value: value.IsA(UsdPhysics.RevoluteJoint))
        maximum_frame_error = max(
            maximum_frame_error,
            rebase_active_joint(stage, prim, targets_deg[name]),
        )
    set_layer_metadata(stage, "rebased_mechanical_zero", ARGS.calibrated_output)
    if not stage.Export(str(ARGS.rebased_output)):
        raise RuntimeError(f"failed to export {ARGS.rebased_output}")
    print(f"[zero-usd] scheme2={ARGS.rebased_output}", flush=True)
    print(f"[zero-usd] max_rebased_frame_error_deg={maximum_frame_error:.8f}", flush=True)

    if digest(ARGS.source) != source_digest:
        raise RuntimeError("source USD changed while baking")
    del simulation
    timeline.stop()
    APP.update()
    APP.close()


if __name__ == "__main__":
    main()
