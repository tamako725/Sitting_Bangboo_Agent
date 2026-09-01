#!/usr/bin/env python3
"""Run stationary or low-speed sine validation on the complete robot MJCF."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

import mujoco
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MJCF = PROJECT_DIR / "generated" / "坐姿布-完整机器人_closed_chain.xml"


@dataclass(frozen=True)
class DrivenJoint:
    name: str
    amplitude_deg: float
    phase: float
    stiffness: float
    damping: float
    max_force: float


DRIVEN_JOINTS = (
    DrivenJoint("Left_arm_1_1", 10.0, 0.0, 0.04, 0.002, 0.04),
    DrivenJoint("Left_arm_2_1", 10.0, math.pi / 2.0, 0.04, 0.002, 0.04),
    DrivenJoint("Right_arm_1_1", 10.0, math.pi, 0.04, 0.002, 0.04),
    DrivenJoint("Right_arm_2_1", 10.0, 3.0 * math.pi / 2.0, 0.04, 0.002, 0.04),
    DrivenJoint("neck_1_1", 5.0, 0.0, 0.4, 0.02, 0.4),
    DrivenJoint("neck_2_1", 5.0, 2.0 * math.pi / 3.0, 0.4, 0.02, 0.4),
    DrivenJoint("neck_3_1", 5.0, 4.0 * math.pi / 3.0, 0.4, 0.02, 0.4),
    DrivenJoint("neck_yaw", 10.0, math.pi / 2.0, 0.4, 0.02, 0.4),
    DrivenJoint("Left_ear_1_1", 10.0, math.pi / 4.0, 0.03, 0.0015, 0.03),
    DrivenJoint("Left_ear_2_1", 10.0, 3.0 * math.pi / 4.0, 0.03, 0.0015, 0.03),
    DrivenJoint("Right_ear_1_1", 10.0, 5.0 * math.pi / 4.0, 0.03, 0.0015, 0.03),
    DrivenJoint("Right_ear_2_1", 10.0, 7.0 * math.pi / 4.0, 0.03, 0.0015, 0.03),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument("--mode", choices=("stationary", "sine"), default="stationary")
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--frequency-hz", type=float, default=0.2)
    parser.add_argument("--ramp-seconds", type=float, default=0.5)
    parser.add_argument("--gravity", type=float, default=0.0)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    args.mjcf = args.mjcf.resolve()
    if args.report is not None:
        args.report = args.report.resolve()
    if not args.mjcf.is_file():
        parser.error(f"MJCF does not exist: {args.mjcf}")
    if args.duration <= 0.0 or args.frequency_hz <= 0.0 or args.ramp_seconds < 0.0:
        parser.error("duration/frequency must be positive and ramp must be non-negative")
    return args


def closure_errors(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    result = np.empty(model.neq, dtype=float)
    for equality_id in range(model.neq):
        site1 = model.eq_obj1id[equality_id]
        site2 = model.eq_obj2id[equality_id]
        result[equality_id] = np.linalg.norm(data.site_xpos[site1] - data.site_xpos[site2])
    return result


def main() -> int:
    args = parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.mjcf))
    model.opt.gravity[:] = (0.0, 0.0, -args.gravity)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    initial_xpos = data.xpos.copy()
    peak_closure = closure_errors(model, data)
    max_linear_speed = 0.0
    max_angular_speed = 0.0
    max_driven_joint_displacement = 0.0
    driven: list[tuple[DrivenJoint, int, int]] = []

    if args.mode == "sine":
        for spec in DRIVEN_JOINTS:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, spec.name)
            if joint_id < 0:
                raise RuntimeError(f"missing driven hinge: {spec.name}")
            if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
                raise RuntimeError(f"driven joint is not a hinge: {spec.name}")
            driven.append((spec, int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id])))

    steps = max(1, math.ceil(args.duration / model.opt.timestep))
    finite = True
    for _ in range(steps):
        data.qfrc_applied[:] = 0.0
        if driven:
            envelope = 1.0 if args.ramp_seconds == 0.0 else min(1.0, data.time / args.ramp_seconds)
            omega = 2.0 * math.pi * args.frequency_hz
            for spec, qpos_address, dof_address in driven:
                target = envelope * math.radians(spec.amplitude_deg) * math.sin(
                    omega * data.time + spec.phase
                )
                force = spec.stiffness * (target - data.qpos[qpos_address])
                force -= spec.damping * data.qvel[dof_address]
                data.qfrc_applied[dof_address] = float(np.clip(force, -spec.max_force, spec.max_force))
        mujoco.mj_step(model, data)
        if driven:
            max_driven_joint_displacement = max(
                max_driven_joint_displacement,
                max(abs(float(data.qpos[qpos_address])) for _, qpos_address, _ in driven),
            )
        peak_closure = np.maximum(peak_closure, closure_errors(model, data))
        max_linear_speed = max(max_linear_speed, float(np.linalg.norm(data.cvel[:, 3:], axis=1).max()))
        max_angular_speed = max(max_angular_speed, float(np.linalg.norm(data.cvel[:, :3], axis=1).max()))
        finite = finite and all(
            np.isfinite(array).all()
            for array in (data.qpos, data.qvel, data.qacc, data.xpos, data.xquat)
        )
        if not finite:
            break

    warning_count = int(sum(warning.number for warning in data.warning))
    peak_by_name = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, equality_id): float(error)
        for equality_id, error in enumerate(peak_closure)
    }
    result = {
        "mjcf": str(args.mjcf),
        "mujoco_version": mujoco.__version__,
        "mode": args.mode,
        "duration_s": float(data.time),
        "steps": steps,
        "gravity_m_s2": args.gravity,
        "driven_joints": [spec.name for spec, _, _ in driven],
        "finite": bool(finite),
        "warning_count": warning_count,
        "peak_closure_error_m": float(peak_closure.max(initial=0.0)),
        "peak_closure_error_by_name_m": peak_by_name,
        "max_body_displacement_m": float(np.linalg.norm(data.xpos - initial_xpos, axis=1).max()),
        "max_driven_joint_displacement_rad": max_driven_joint_displacement,
        "max_linear_speed_m_s": max_linear_speed,
        "max_angular_speed_rad_s": max_angular_speed,
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if finite and warning_count == 0 and result["peak_closure_error_m"] < 1.0e-3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
