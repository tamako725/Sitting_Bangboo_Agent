from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np


ISAAC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ISAAC_DIR))

from task_space_control import (  # noqa: E402
    clip_tasks_to_workspace,
    nominal_tasks,
    TaskSpaceSolver,
    workspace_snapshot,
)


def test_workspace_does_not_scale_an_in_range_animation_sample() -> None:
    requested = nominal_tasks()
    requested["Left ear"][:] = np.radians((12.5, -19.0))
    requested["neck"][:] = (0.0, math.radians(3.2), math.radians(-2.7), math.radians(31.0))

    applied, events = clip_tasks_to_workspace(requested)

    for name in requested:
        np.testing.assert_array_equal(applied[name], requested[name])
    assert events == []


def test_workspace_clips_only_the_axis_that_exceeds_its_independent_range() -> None:
    requested = nominal_tasks()
    requested["neck"][:] = (0.0, math.radians(12.0), math.radians(2.0), math.radians(30.0))

    applied, events = clip_tasks_to_workspace(requested)

    np.testing.assert_allclose(
        applied["neck"],
        (0.0, math.radians(9.0), math.radians(2.0), math.radians(30.0)),
    )
    assert events == [{
        "mechanism": "neck",
        "axis": "roll",
        "unit": "rad",
        "minimum": -math.radians(9.0),
        "maximum": math.radians(9.0),
        "requested": math.radians(12.0),
        "applied": math.radians(9.0),
        "reason": "axis_limit",
    }]


def test_workspace_snapshot_exposes_every_axis_and_units() -> None:
    snapshot = workspace_snapshot()

    assert snapshot["definition"] == "independent_axis_at_neutral"
    assert snapshot["coupled_workspace"] is True
    assert len(snapshot["ranges"]) == 12
    neck_z = next(
        item for item in snapshot["ranges"]
        if item["mechanism"] == "neck" and item["axis"] == "z"
    )
    assert neck_z == {
        "mechanism": "neck",
        "axis": "z",
        "unit": "m",
        "minimum": -0.004,
        "maximum": 0.004,
    }


def test_coupled_unreachable_pose_is_projected_without_touching_other_mechanisms() -> None:
    solver = TaskSpaceSolver()
    current = nominal_tasks()
    requested = nominal_tasks()
    requested["Left ear"][:] = np.radians((20.0, -15.0))
    # Every component is inside its independent range, but this positive-Z,
    # tilted corner lies beyond the coupled 3-RRS workspace.
    requested["neck"][:] = (
        0.004,
        math.radians(-8.0),
        math.radians(-6.0),
        math.radians(60.0),
    )

    _, applied, events = solver.solve_with_workspace(requested, current)

    np.testing.assert_array_equal(applied["Left ear"], requested["Left ear"])
    assert not np.array_equal(applied["neck"], requested["neck"])
    assert any(event["reason"] == "coupled_workspace" for event in events)
    # The projected point is itself solvable on the same continuous branch.
    solver.solve(applied)
