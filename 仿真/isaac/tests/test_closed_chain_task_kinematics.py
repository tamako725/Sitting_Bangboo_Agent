from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


ISAAC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ISAAC_DIR))

from kinematics import CompleteRobotKinematics  # noqa: E402
from yaw_mesh_alignment import dominant_face_long_axis  # noqa: E402


MESH_ROOT = ISAAC_DIR.parents[1] / "complete_robot_usd_mjcf_portable/assets/visual_meshes"


@pytest.fixture(scope="module")
def robot() -> CompleteRobotKinematics:
    return CompleteRobotKinematics()


@pytest.mark.parametrize("name", ("Left arm", "Right arm", "Left ear", "Right ear"))
def test_five_bar_nominal_and_round_trip(robot: CompleteRobotKinematics, name: str) -> None:
    mechanism = robot.five_bars[name]
    nominal = mechanism.inverse(0.0, 0.0)
    if "ear" in name:
        # Ear semantic zero is visually vertical and therefore intentionally
        # maps to non-zero physical root hinges.
        assert np.max(np.abs(nominal.active_rad)) < math.radians(15.0)
    else:
        np.testing.assert_allclose(nominal.active_rad, 0.0, atol=2.0e-6)
    assert nominal.residual_m < 1.0e-9

    target = np.radians((5.0, -4.0))
    inverse = mechanism.inverse(*target, seed_active_rad=nominal.active_rad)
    forward = mechanism.forward(inverse.active_rad, seed_task_rad=target)
    np.testing.assert_allclose(forward.task_rad, target, atol=2.0e-7)
    assert inverse.residual_m < 1.0e-8
    assert np.all(np.isfinite(inverse.jacobian_active_per_task))
    assert inverse.condition_number < 20.0


@pytest.mark.parametrize(
    ("name", "output_face_normal"),
    (
        ("Left ear", (-0.9876814132, -0.0874271775, 0.1297764024)),
        ("Right ear", (0.9573730652, -0.2526189378, 0.1400731464)),
    ),
)
def test_ear_semantic_zero_is_vertical_without_changing_reported_values(
    robot: CompleteRobotKinematics,
    name: str,
    output_face_normal: tuple[float, float, float],
) -> None:
    solution = robot.five_bars[name].inverse(0.0, 0.0)
    world_normal = (
        robot.neck.platform_zero_rotation
        @ solution.output_rotation
        @ np.asarray(output_face_normal)
    )

    # A vertical plane has a horizontal normal.  Calibration is internal: the
    # public task still reports semantic roll=0 and pitch=0.
    assert abs(float(world_normal[2])) < 2.0e-4
    np.testing.assert_allclose(solution.task_rad, 0.0, atol=1.0e-12)


@pytest.mark.parametrize("side", ("Left", "Right"))
def test_ear_semantic_zero_has_upright_visual_long_axis(
    robot: CompleteRobotKinematics,
    side: str,
) -> None:
    solution = robot.five_bars[f"{side} ear"].inverse(0.0, 0.0)
    local_long_axis = dominant_face_long_axis(MESH_ROOT / f"{side} ear 1-3.STL")
    world_long_axis = (
        robot.neck.platform_zero_rotation @ solution.output_rotation @ local_long_axis
    )

    assert abs(float(world_long_axis[2])) > math.cos(math.radians(0.1))
    np.testing.assert_allclose(solution.task_rad, 0.0, atol=1.0e-12)


def test_neck_nominal_and_round_trip(robot: CompleteRobotKinematics) -> None:
    neck = robot.neck
    nominal = neck.inverse(0.0, 0.0, 0.0, 0.0)
    # Calibrated task zero levels the real STL mounting face, so the three RSS
    # roots intentionally hold non-zero angles instead of preserving STL-axis
    # identity.  The pose must remain comfortably inside the mechanism range.
    assert np.max(np.abs(nominal.active_rad)) < math.radians(15.0)
    platform_normal = robot.neck.geometry.platform_face_normal
    platform_rotation = Rotation.from_rotvec(nominal.state.platform_rotvec).as_matrix()
    np.testing.assert_allclose(platform_rotation @ platform_normal, (0.0, 0.0, 1.0), atol=2.0e-4)
    assert nominal.closure_error_m < 1.0e-9

    target = np.asarray((0.0002, math.radians(0.5), math.radians(-0.5), math.radians(2.0)))
    inverse = neck.inverse(*target, seed=nominal)
    forward = neck.forward(inverse.active_rad[:3], inverse.active_rad[3], seed_state=inverse.state)
    np.testing.assert_allclose(forward.task, target, atol=2.0e-7)
    assert inverse.closure_error_m < 1.0e-8
    assert inverse.jacobian_active_per_scaled_task is not None
    assert np.all(np.isfinite(inverse.jacobian_active_per_scaled_task))
    assert inverse.condition_number is not None and inverse.condition_number < 100.0


def test_pure_yaw_keeps_rss_platform_level(robot: CompleteRobotKinematics) -> None:
    neck = robot.neck
    solution = neck.inverse(0.0, 0.0, 0.0, math.radians(10.0))

    # "Level" is defined by the actual mounting face shared by neck_1_3 and
    # neck_yaw, not by either STL's local +Z axis.
    platform_face_normal = np.asarray((-0.0095973701, -0.1600370970, 0.9870643434))
    platform_rotation = Rotation.from_rotvec(solution.state.platform_rotvec).as_matrix()
    np.testing.assert_allclose(
        platform_rotation @ platform_face_normal,
        (0.0, 0.0, 1.0),
        atol=2.0e-4,
    )


def test_joint_limit_guard(robot: CompleteRobotKinematics) -> None:
    with pytest.raises(ValueError, match="180"):
        robot.five_bars["Left arm"].inverse(math.pi + 1.0e-3, 0.0)
    with pytest.raises(ValueError, match="180"):
        robot.neck.inverse(0.0, 0.0, 0.0, math.pi + 1.0e-3)


def test_recommended_sine_path_stays_on_one_assembly_branch(
    robot: CompleteRobotKinematics,
) -> None:
    previous = {name: np.zeros(2) for name in robot.five_bars}
    neck_seed = None
    for sample, phase in enumerate(np.linspace(0.0, 2.0 * math.pi, 161)):
        targets = {
            "Left arm": np.radians((3.0 * math.sin(phase), 3.0 * math.cos(phase))),
            "Right arm": np.radians((-3.0 * math.sin(phase), -3.0 * math.cos(phase))),
            "Left ear": np.radians((3.0 * math.sin(phase + math.pi / 4.0), 3.0 * math.sin(phase + 3.0 * math.pi / 4.0))),
            "Right ear": np.radians((3.0 * math.sin(phase + 5.0 * math.pi / 4.0), 3.0 * math.sin(phase + 7.0 * math.pi / 4.0))),
        }
        for name, target in targets.items():
            solution = robot.five_bars[name].inverse(*target, seed_active_rad=previous[name])
            if sample:
                assert np.max(np.abs(solution.active_rad - previous[name])) < math.radians(2.0)
            previous[name] = solution.active_rad
        neck_target = (
            0.0001 * math.sin(phase),
            math.radians(0.3) * math.sin(phase),
            math.radians(0.3) * math.sin(phase),
            math.radians(2.0) * math.sin(phase),
        )
        neck = robot.neck.inverse(*neck_target, seed=neck_seed, compute_jacobian=False)
        if neck_seed is not None:
            assert np.max(np.abs(neck.active_rad - neck_seed.active_rad)) < math.radians(2.0)
        neck_seed = neck
