"""Adapt legacy seven-axis animation targets to the new closed-chain task space."""

from __future__ import annotations

import json
import math
from typing import Mapping

import numpy as np
from scipy.spatial.transform import Rotation


LEGACY_JOINT_NAMES = (
    "pitch_link", "roll_link", "yaw_link", "leftear_pitch_link",
    "leftear_roll_link", "rightear_pitch_link", "rightear_roll_link",
)
TASK_SHAPES = {
    "Left arm": 2,
    "Right arm": 2,
    "Left ear": 2,
    "Right ear": 2,
    "neck": 4,
}

LEGACY_TO_ISAAC = np.asarray(
    ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), dtype=float
)
LEGACY_NECK_ORIGIN_RPY = np.asarray((
    (-1.57079632679487, -1.53292930851537, 1.57079632679487),
    (-1.5707963267949, 0.0, 0.0),
    (1.57079632679513, 0.0, 1.5707963267949),
))
LEGACY_NECK_AXIS = np.asarray((0.0, 0.0, -1.0))
# Total-degree-five response surfaces fitted to the pose-level optimum over the
# complete legacy ear workspace (pitch +/-30 deg, roll -20..+15 deg).  The fit
# reproduces the nonlinear orientation optimizer to <0.007 deg in task space,
# while remaining cheap enough for the 100 Hz trajectory path.
EAR_POLYNOMIAL_EXPONENTS = tuple(
    (pitch_power, total - pitch_power)
    for total in range(6) for pitch_power in range(total + 1)
)
EAR_POLYNOMIAL_COEFFICIENTS = {
    "Left ear": np.asarray((
        (0.038217826916920376, -0.0140289871165678),
        (-0.26668995071657847, 0.0963582451857112),
        (0.18423329391421112, 0.4929425182997471),
        (-0.005047447808883459, 0.01443105821016259),
        (-0.05383972839348001, -0.0010532715083439372),
        (8.029040349208339e-05, -0.00012451257195544345),
        (-0.0006703162334876228, -0.0007789732127322166),
        (0.00620745573416789, -0.014424115535954),
        (0.03248204117697899, 0.012493456521862187),
        (-0.007408519941908213, -0.0028180629019528085),
        (0.00010828507891031617, 7.599792881083851e-06),
        (0.0018625419849116458, -0.0013374335807697082),
        (-0.0005586428330958576, -0.006067388522521835),
        (0.0019231441170060692, 0.002306702617437833),
        (0.0002059356070156667, 0.00019838078280718638),
        (9.576586433741063e-07, -1.6932186787090606e-05),
        (-5.55269981075848e-05, -9.45499054992353e-05),
        (-0.0004701998010654696, 0.0006894316873103701),
        (0.0008673450579777696, 0.0019715993690902576),
        (-0.00113756189979887, -0.0016239666711699789),
        (8.959421565977965e-05, 0.0001628630503681842),
    )),
    "Right ear": np.asarray((
        (0.039605407215163195, 0.013838651132370266),
        (-0.27807227333787654, -0.09842563171134777),
        (0.10491814979645972, -0.47424210092707497),
        (0.004296910447994076, 0.011560361157098117),
        (0.03873768085032836, -0.05275739956865154),
        (-0.04518975775725399, 0.009437792763236752),
        (-0.00019159912680863242, 0.0009939168530120608),
        (0.010975025271737616, 0.01762830349641422),
        (0.02539619453053381, 0.0007382745535428444),
        (-0.002798863338704599, -0.004899102436799424),
        (-0.00012572272296753408, -5.9726865045365136e-05),
        (-0.001253254705596474, -0.0010086499581940301),
        (0.005570504048426315, -0.002853171510726588),
        (-0.002473860095389262, 0.007692156327211996),
        (6.720883135168145e-05, -0.00109238698701907),
        (1.530739070439189e-05, 2.3939396480829395e-05),
        (-0.00015527972194619537, -6.1003388089544264e-05),
        (-0.001319297634837101, -0.0015465140722058205),
        (-0.001014129599656986, -0.000884521999872499),
        (0.0010976868390082746, 0.00018726630549040544),
        (-0.00018905109931784226, 5.89611531783533e-05),
    )),
}
EAR_PITCH_SCALE_RAD = math.radians(30.0)
EAR_ROLL_CENTER_RAD = math.radians(-2.5)
EAR_ROLL_SCALE_RAD = math.radians(17.5)


def _ear_polynomial_features(pitch: float, roll: float) -> np.ndarray:
    normalized_pitch = pitch / EAR_PITCH_SCALE_RAD
    normalized_roll = (roll - EAR_ROLL_CENTER_RAD) / EAR_ROLL_SCALE_RAD
    return np.asarray([
        normalized_pitch ** pitch_power * normalized_roll ** roll_power
        for pitch_power, roll_power in EAR_POLYNOMIAL_EXPONENTS
    ])


EAR_POLYNOMIAL_ZERO = {
    side: _ear_polynomial_features(0.0, 0.0) @ coefficients
    for side, coefficients in EAR_POLYNOMIAL_COEFFICIENTS.items()
}


def _legacy_neck_rotation(angles: tuple[float, float, float]) -> np.ndarray:
    result = np.eye(3)
    for origin_rpy, angle in zip(LEGACY_NECK_ORIGIN_RPY, angles, strict=True):
        result = (
            result
            @ Rotation.from_euler("xyz", origin_rpy).as_matrix()
            @ Rotation.from_rotvec(LEGACY_NECK_AXIS * angle).as_matrix()
        )
    return result


LEGACY_NECK_ZERO_ROTATION = _legacy_neck_rotation((0.0, 0.0, 0.0))


def _legacy_ear_task(side: str, pitch: float, roll: float) -> list[float]:
    task = (
        _ear_polynomial_features(pitch, roll) @ EAR_POLYNOMIAL_COEFFICIENTS[side]
        - EAR_POLYNOMIAL_ZERO[side]
    )
    return [float(task[0]), float(task[1])]


def _legacy_neck_task(values: Mapping[str, float]) -> list[float]:
    current = _legacy_neck_rotation((
        values["pitch_link"], values["roll_link"], values["yaw_link"]
    ))
    relative = current @ LEGACY_NECK_ZERO_ROTATION.T
    converted = LEGACY_TO_ISAAC @ relative @ LEGACY_TO_ISAAC.T
    roll, pitch, yaw = Rotation.from_matrix(converted).as_euler("xyz")
    return [0.0, float(roll), float(pitch), float(yaw)]


def legacy_joints_to_tasks(joints: Mapping[str, float]) -> dict[str, list[float]]:
    values = {name: float(joints[name]) for name in LEGACY_JOINT_NAMES}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("legacy animation contains a non-finite joint target")
    return {
        # Existing BVH assets have no arm tracks.  Neutral is intentional; full
        # task commands may independently replace these values later.
        "Left arm": [0.0, 0.0],
        "Right arm": [0.0, 0.0],
        "Left ear": _legacy_ear_task(
            "Left ear", values["leftear_pitch_link"], values["leftear_roll_link"]
        ),
        "Right ear": _legacy_ear_task(
            "Right ear", values["rightear_pitch_link"], values["rightear_roll_link"]
        ),
        "neck": _legacy_neck_task(values),
    }


def _offset_legacy_joints(
    positions: Mapping[str, float], velocities: Mapping[str, float],
    accelerations: Mapping[str, float], delta_time: float,
) -> dict[str, float]:
    return {
        name: (
            float(positions[name])
            + delta_time * float(velocities[name])
            + 0.5 * delta_time * delta_time * float(accelerations[name])
        )
        for name in LEGACY_JOINT_NAMES
    }


def _mapped_trajectory_derivatives(
    positions: Mapping[str, float], velocities: Mapping[str, float] | None,
    accelerations: Mapping[str, float] | None,
    mapped_positions: Mapping[str, list[float]],
) -> tuple[dict[str, list[float]] | None, dict[str, list[float]] | None]:
    if velocities is None and accelerations is None:
        return None, None
    zero = {name: 0.0 for name in LEGACY_JOINT_NAMES}
    velocity_values = velocities or zero
    acceleration_values = accelerations or zero
    if not all(math.isfinite(float(velocity_values[name])) for name in LEGACY_JOINT_NAMES):
        raise ValueError("legacy animation contains a non-finite joint velocity")
    if not all(math.isfinite(float(acceleration_values[name])) for name in LEGACY_JOINT_NAMES):
        raise ValueError("legacy animation contains a non-finite joint acceleration")

    step = 1.0e-4
    plus_velocity = legacy_joints_to_tasks(
        _offset_legacy_joints(positions, velocity_values, zero, step)
    )
    minus_velocity = legacy_joints_to_tasks(
        _offset_legacy_joints(positions, velocity_values, zero, -step)
    )
    mapped_velocities = {
        name: (
            (np.asarray(plus_velocity[name]) - np.asarray(minus_velocity[name]))
            / (2.0 * step)
        ).tolist()
        for name in TASK_SHAPES
    }
    if accelerations is None:
        return mapped_velocities, None

    plus_acceleration = legacy_joints_to_tasks(
        _offset_legacy_joints(positions, velocity_values, acceleration_values, step)
    )
    minus_acceleration = legacy_joints_to_tasks(
        _offset_legacy_joints(positions, velocity_values, acceleration_values, -step)
    )
    mapped_accelerations = {
        name: (
            (
                np.asarray(plus_acceleration[name])
                - 2.0 * np.asarray(mapped_positions[name])
                + np.asarray(minus_acceleration[name])
            )
            / (step * step)
        ).tolist()
        for name in TASK_SHAPES
    }
    return mapped_velocities, mapped_accelerations


def task_packet(
    joints: Mapping[str, float], sequence: int, context: Mapping | None = None,
    *, velocities: Mapping[str, float] | None = None,
    accelerations: Mapping[str, float] | None = None,
    source_monotonic: float | None = None,
    source: str = "agent_animation_legacy_7d",
) -> bytes:
    tasks = legacy_joints_to_tasks(joints)
    task_velocities, task_accelerations = _mapped_trajectory_derivatives(
        joints, velocities, accelerations, tasks
    )
    payload = {
        "schema_version": 1,
        "sequence": int(sequence),
        "source": str(source),
        "tasks": tasks,
        "context": dict(context or {}),
    }
    if task_velocities is not None:
        payload["task_velocities"] = task_velocities
    if task_accelerations is not None:
        payload["task_accelerations"] = task_accelerations
    if source_monotonic is not None:
        timestamp = float(source_monotonic)
        if not math.isfinite(timestamp):
            raise ValueError("source_monotonic must be finite")
        payload["source_monotonic"] = timestamp
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
