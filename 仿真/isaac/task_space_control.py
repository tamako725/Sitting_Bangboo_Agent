"""Pure task-space command handling for the maximal-coordinate closed-chain robot."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

try:
    from .kinematics import CompleteRobotKinematics, NeckSolution
except ImportError:  # Executed as a script beside closed_chain_ros_bridge.py.
    from kinematics import CompleteRobotKinematics, NeckSolution


TASK_SHAPES = {
    "Left arm": 2,
    "Right arm": 2,
    "Left ear": 2,
    "Right ear": 2,
    "neck": 4,
}

TASK_RATES = {
    "Left arm": np.radians((90.0, 90.0)),
    "Right arm": np.radians((90.0, 90.0)),
    "Left ear": np.radians((120.0, 120.0)),
    "Right ear": np.radians((120.0, 120.0)),
    "neck": np.asarray((0.01, math.radians(45.0), math.radians(45.0), math.radians(90.0))),
}

TASK_AXES = {
    "Left arm": (("roll", "rad"), ("pitch", "rad")),
    "Right arm": (("roll", "rad"), ("pitch", "rad")),
    "Left ear": (("roll", "rad"), ("pitch", "rad")),
    "Right ear": (("roll", "rad"), ("pitch", "rad")),
    "neck": (("z", "m"), ("roll", "rad"), ("pitch", "rad"), ("yaw", "rad")),
}

# Numerically verified, independent-axis operating envelopes around the
# calibrated semantic zero.  These are intentionally inside the first IK
# singularity / branch boundary.  A simultaneous multi-axis command remains a
# coupled workspace query and is projected separately by the controller.
TASK_WORKSPACE = {
    "Left arm": np.radians(((-45.0, 45.0), (-45.0, 45.0))),
    "Right arm": np.radians(((-45.0, 45.0), (-45.0, 45.0))),
    "Left ear": np.radians(((-60.0, 60.0), (-60.0, 60.0))),
    "Right ear": np.radians(((-60.0, 60.0), (-60.0, 60.0))),
    "neck": np.asarray((
        (-0.004, 0.004),
        (math.radians(-9.0), math.radians(9.0)),
        (math.radians(-7.0), math.radians(9.0)),
        (math.radians(-90.0), math.radians(90.0)),
    )),
}


def nominal_tasks() -> dict[str, np.ndarray]:
    return {name: np.zeros(size, dtype=float) for name, size in TASK_SHAPES.items()}


def validate_tasks(value: Mapping[str, Sequence[float]]) -> dict[str, np.ndarray]:
    if not isinstance(value, Mapping) or set(value) != set(TASK_SHAPES):
        raise ValueError(f"tasks must contain exactly {tuple(TASK_SHAPES)}")
    parsed: dict[str, np.ndarray] = {}
    for name, size in TASK_SHAPES.items():
        items = np.asarray(value[name], dtype=float)
        if items.shape != (size,) or not np.all(np.isfinite(items)):
            raise ValueError(f"task {name!r} must contain {size} finite values")
        parsed[name] = items.copy()
    return parsed


def workspace_snapshot() -> dict:
    ranges = []
    for mechanism, axes in TASK_AXES.items():
        for index, (axis, unit) in enumerate(axes):
            minimum, maximum = TASK_WORKSPACE[mechanism][index]
            ranges.append({
                "mechanism": mechanism,
                "axis": axis,
                "unit": unit,
                "minimum": float(minimum),
                "maximum": float(maximum),
            })
    return {
        "definition": "independent_axis_at_neutral",
        "coupled_workspace": True,
        "ranges": ranges,
    }


def clip_tasks_to_workspace(
    tasks: Mapping[str, Sequence[float]],
) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Clip only independently out-of-range axes; never rescale a full pose."""
    requested = validate_tasks(tasks)
    applied: dict[str, np.ndarray] = {}
    events: list[dict] = []
    for mechanism, values in requested.items():
        bounds = TASK_WORKSPACE[mechanism]
        clipped = np.clip(values, bounds[:, 0], bounds[:, 1])
        applied[mechanism] = clipped
        for index in np.flatnonzero(np.abs(clipped - values) > 1.0e-12):
            axis, unit = TASK_AXES[mechanism][int(index)]
            events.append({
                "mechanism": mechanism,
                "axis": axis,
                "unit": unit,
                "minimum": float(bounds[index, 0]),
                "maximum": float(bounds[index, 1]),
                "requested": float(values[index]),
                "applied": float(clipped[index]),
                "reason": "axis_limit",
            })
    return applied, events


def clip_coupled_tasks_to_workspace(
    tasks: Mapping[str, Sequence[float]],
) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Project z/roll/pitch into a verified 3-RRS L1 workspace envelope."""
    applied = validate_tasks(tasks)
    events: list[dict] = []
    neck = applied["neck"]
    coupled = neck[:3].copy()
    bounds = TASK_WORKSPACE["neck"][:3]
    directional_limits = np.where(coupled >= 0.0, bounds[:, 1], -bounds[:, 0])
    normalized_radius = float(np.sum(np.abs(coupled) / directional_limits))
    if normalized_radius <= 1.0 + 1.0e-12:
        return applied, events
    projected = coupled / normalized_radius
    neck[:3] = projected
    for index in np.flatnonzero(np.abs(projected - coupled) > 1.0e-10):
        axis, unit = TASK_AXES["neck"][int(index)]
        events.append({
            "mechanism": "neck",
            "axis": axis,
            "unit": unit,
            "minimum": float(bounds[index, 0]),
            "maximum": float(bounds[index, 1]),
            "requested": float(coupled[index]),
            "applied": float(projected[index]),
            "reason": "coupled_workspace",
        })
    return applied, events


def slew_tasks(
    current: Mapping[str, np.ndarray], desired: Mapping[str, np.ndarray], delta_time: float
) -> dict[str, np.ndarray]:
    delta_time = max(0.0, float(delta_time))
    return {
        name: np.asarray(current[name]) + np.clip(
            np.asarray(desired[name]) - np.asarray(current[name]),
            -TASK_RATES[name] * delta_time,
            TASK_RATES[name] * delta_time,
        )
        for name in TASK_SHAPES
    }


class TaskSpaceSolver:
    """Stateful IK wrapper that remains on one continuous assembly branch."""

    def __init__(self) -> None:
        self.robot = CompleteRobotKinematics()
        self.previous_active: dict[str, np.ndarray] = {}
        self.neck_seed: NeckSolution | None = None

    def _mechanism_reachable(self, name: str, values: np.ndarray) -> bool:
        try:
            if name == "neck":
                self.robot.neck.inverse(
                    *values, seed=self.neck_seed, compute_jacobian=False
                )
            else:
                self.robot.five_bars[name].inverse(
                    *values, seed_active_rad=self.previous_active.get(name)
                )
        except ValueError:
            return False
        return True

    def solve_with_workspace(
        self,
        requested: Mapping[str, Sequence[float]],
        current: Mapping[str, Sequence[float]],
    ) -> tuple[dict[str, float], dict[str, np.ndarray], list[dict]]:
        """Solve a command, projecting only an unreachable coupled mechanism.

        Independent axis limits are applied first.  If a multi-axis tuple is
        still unreachable, only that mechanism is moved along the segment from
        its last valid task to the requested task; other mechanisms retain the
        authored values exactly.
        """
        applied, events = clip_tasks_to_workspace(requested)
        applied, coupled_events = clip_coupled_tasks_to_workspace(applied)
        events.extend(coupled_events)
        previous = validate_tasks(current)
        try:
            return self.solve(applied), applied, events
        except ValueError:
            # The analytical envelope covers normal animation control.  Keep a
            # numerical fallback for future geometry/calibration changes.
            pass
        for mechanism in TASK_SHAPES:
            target = applied[mechanism]
            if self._mechanism_reachable(mechanism, target):
                continue
            start = previous[mechanism]
            if not self._mechanism_reachable(mechanism, start):
                raise ValueError(f"current task for {mechanism!r} is unreachable")
            low, high = 0.0, 1.0
            for _ in range(28):
                fraction = (low + high) * 0.5
                trial = start + fraction * (target - start)
                if self._mechanism_reachable(mechanism, trial):
                    low = fraction
                else:
                    high = fraction
            # Leave a tiny numerical margin inside the first branch boundary.
            fraction = max(0.0, low - 1.0e-5)
            projected = start + fraction * (target - start)
            applied[mechanism] = projected
            bounds = TASK_WORKSPACE[mechanism]
            for index in np.flatnonzero(np.abs(projected - target) > 1.0e-10):
                axis, unit = TASK_AXES[mechanism][int(index)]
                events.append({
                    "mechanism": mechanism,
                    "axis": axis,
                    "unit": unit,
                    "minimum": float(bounds[index, 0]),
                    "maximum": float(bounds[index, 1]),
                    "requested": float(target[index]),
                    "applied": float(projected[index]),
                    "reason": "coupled_workspace",
                })
        return self.solve(applied), applied, events

    def solve(self, tasks: Mapping[str, Sequence[float]]) -> dict[str, float]:
        values = validate_tasks(tasks)
        joint_targets: dict[str, float] = {}
        next_active: dict[str, np.ndarray] = {}
        for name, mechanism in self.robot.five_bars.items():
            solution = mechanism.inverse(
                *values[name], seed_active_rad=self.previous_active.get(name)
            )
            next_active[name] = solution.active_rad
            joint_targets.update(zip(
                mechanism.geometry.active_joint_names,
                solution.active_rad,
                strict=True,
            ))
        neck = self.robot.neck.inverse(
            *values["neck"], seed=self.neck_seed, compute_jacobian=False
        )
        next_active["neck"] = neck.active_rad
        joint_targets.update(zip(
            self.robot.neck.geometry.active_joint_names,
            neck.active_rad,
            strict=True,
        ))
        self.previous_active = next_active
        self.neck_seed = neck
        return joint_targets
