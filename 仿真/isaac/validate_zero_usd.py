#!/usr/bin/env python3
"""Validate baked/rebased zero-pose invariants directly from a USD asset."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_USD = ROOT / "complete_robot_usd_mjcf_portable/models/complete_robot_closed_chain_rebased_zero.usd"
SOLVER_ZERO_OFFSET_KEY = "bangboo:solverZeroOffsetDegrees"
ACTIVE_JOINTS = (
    "Left_arm_1_1", "Left_arm_2_1", "Right_arm_1_1", "Right_arm_2_1",
    "neck_1_1", "neck_2_1", "neck_3_1", "neck_yaw",
    "Left_ear_1_1", "Left_ear_2_1", "Right_ear_1_1", "Right_ear_2_1",
)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--usd", type=Path, default=DEFAULT_USD)
parser.add_argument("--expect-mode", default="rebased_mechanical_zero")
AppLauncher.add_app_launcher_args(parser)
ARGS = parser.parse_args()
ARGS.usd = ARGS.usd.resolve()
if not ARGS.usd.is_file():
    parser.error(f"USD does not exist: {ARGS.usd}")
APP = AppLauncher(ARGS).app


import omni.usd  # noqa: E402
from isaaclab.sim import utils as sim_utils  # noqa: E402
from pxr import Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402


def unique(stage: Usd.Stage, name: str, predicate):
    found = [prim for prim in stage.Traverse() if prim.GetName() == name and predicate(prim)]
    if len(found) != 1:
        raise RuntimeError(f"Expected one {name!r}; found {len(found)}")
    return found[0]


def main() -> None:
    if not sim_utils.open_stage(str(ARGS.usd)):
        raise RuntimeError(f"Could not open {ARGS.usd}")
    APP.update()
    stage = omni.usd.get_context().get_stage()
    mode = stage.GetRootLayer().customLayerData.get("bangboo:zeroPoseMode")
    if mode != ARGS.expect_mode:
        raise RuntimeError(f"zero pose mode is {mode!r}, expected {ARGS.expect_mode!r}")

    offsets = {}
    for name in ACTIVE_JOINTS:
        prim = unique(stage, name, lambda value: value.IsA(UsdPhysics.RevoluteJoint))
        offset_value = prim.GetCustomDataByKey(SOLVER_ZERO_OFFSET_KEY)
        if offset_value is None:
            raise RuntimeError(f"missing solver zero offset on {prim.GetPath()}")
        offset = float(offset_value)
        if not math.isfinite(offset):
            raise RuntimeError(f"non-finite solver zero offset on {prim.GetPath()}")
        drive = UsdPhysics.DriveAPI.Get(prim, UsdPhysics.Tokens.angular)
        target = float(drive.GetTargetPositionAttr().Get())
        if abs(target) > 1.0e-8:
            raise RuntimeError(f"non-zero drive target on {prim.GetPath()}: {target}")
        offsets[name] = offset

    body_prims = [
        prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    if len(body_prims) != 33:
        raise RuntimeError(f"expected 33 rigid bodies; found {len(body_prims)}")
    for prim in body_prims:
        ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
        names = [op.GetOpName() for op in ops]
        if names != ["xformOp:translate", "xformOp:orient"]:
            raise RuntimeError(f"unexpected xform ops on {prim.GetPath()}: {names}")
        if ops[1].GetAttr().GetTypeName() != Sdf.ValueTypeNames.Quatf:
            raise RuntimeError(f"orient is not quatf on {prim.GetPath()}")

    print(
        f"[zero-usd-validate] usd={ARGS.usd} mode={mode} "
        f"rigid_bodies={len(body_prims)} active_zero_targets={len(offsets)} "
        f"max_abs_solver_offset_deg={max(abs(value) for value in offsets.values()):.8f}",
        flush=True,
    )
    # Isaac 5.1 can stall in SimulationApp.close() when a read-only headless
    # stage never starts a timeline.  No writes or GPU work are pending here,
    # so terminate the isolated validator process after flushing its result.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
