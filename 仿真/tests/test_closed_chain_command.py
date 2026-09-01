from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
ISAAC = Path(__file__).resolve().parents[1] / "isaac"
sys.path.insert(0, str(ISAAC))

from closed_chain_command import legacy_joints_to_tasks, task_packet  # noqa: E402
from kinematics.closed_chain_kinematics import CompleteRobotKinematics  # noqa: E402


LEGACY_TO_ISAAC = np.asarray(((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))


def legacy_neck_orientation(values: dict[str, float]) -> np.ndarray:
    urdf = Path(__file__).resolve().parents[1] / "public/model/small_head_ear.urdf"
    root = ET.parse(urdf).getroot()
    joints = {joint.attrib["name"]: joint for joint in root.findall("joint")}

    def chain_rotation(targets: dict[str, float]) -> np.ndarray:
        result = np.eye(3)
        for name in ("neck_pitch_1", "neck_row_2", "neck_yaw_3"):
            joint = joints[name]
            origin = np.fromstring(joint.find("origin").attrib["rpy"], sep=" ")
            axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
            result = (
                result
                @ Rotation.from_euler("xyz", origin).as_matrix()
                @ Rotation.from_rotvec(axis * targets[name]).as_matrix()
            )
        return result

    current = chain_rotation({
        "neck_pitch_1": values["pitch_link"],
        "neck_row_2": values["roll_link"],
        "neck_yaw_3": values["yaw_link"],
    })
    neutral = chain_rotation({
        "neck_pitch_1": 0.0,
        "neck_row_2": 0.0,
        "neck_yaw_3": 0.0,
    })
    relative = current @ neutral.T
    return LEGACY_TO_ISAAC @ relative @ LEGACY_TO_ISAAC.T


def legacy_ear_orientation(side: str, pitch: float, roll: float) -> np.ndarray:
    urdf = Path(__file__).resolve().parents[1] / "public/model/small_head_ear.urdf"
    root = ET.parse(urdf).getroot()
    joints = {joint.attrib["name"]: joint for joint in root.findall("joint")}
    names = (
        ("ear_left_pitch_7", "ear_left_row_6")
        if side == "Left ear"
        else ("ear_right_pitch4", "ear_right_row_5")
    )

    def chain_rotation(angles: tuple[float, float]) -> np.ndarray:
        result = np.eye(3)
        for name, angle in zip(names, angles, strict=True):
            joint = joints[name]
            origin = np.fromstring(joint.find("origin").attrib["rpy"], sep=" ")
            axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
            result = (
                result
                @ Rotation.from_euler("xyz", origin).as_matrix()
                @ Rotation.from_rotvec(axis * angle).as_matrix()
            )
        return result

    relative = chain_rotation((pitch, roll)) @ chain_rotation((0.0, 0.0)).T
    return LEGACY_TO_ISAAC @ relative @ LEGACY_TO_ISAAC.T


class ClosedChainCommandTests(unittest.TestCase):
    def test_legacy_zero_maps_to_exact_calibrated_semantic_zero(self):
        tasks = legacy_joints_to_tasks({name: 0.0 for name in (
            "pitch_link", "roll_link", "yaw_link", "leftear_pitch_link",
            "leftear_roll_link", "rightear_pitch_link", "rightear_roll_link",
        )})
        self.assertEqual(tasks["Left ear"], [0.0, 0.0])
        self.assertEqual(tasks["Right ear"], [0.0, 0.0])
        self.assertEqual(tasks["neck"], [0.0, 0.0, 0.0, 0.0])

    def test_neck_task_preserves_legacy_serial_end_orientation(self):
        values = {
            "pitch_link": math.radians(17.0),
            "roll_link": math.radians(-6.0),
            "yaw_link": math.radians(23.0),
            "leftear_pitch_link": 0.0,
            "leftear_roll_link": 0.0,
            "rightear_pitch_link": 0.0,
            "rightear_roll_link": 0.0,
        }

        tasks = legacy_joints_to_tasks(values)

        expected = legacy_neck_orientation(values)
        actual = Rotation.from_euler("xyz", tasks["neck"][1:]).as_matrix()
        error = Rotation.from_matrix(actual.T @ expected).magnitude()
        self.assertLess(error, 1.0e-10)

    def test_ear_tasks_best_preserve_each_legacy_serial_output_orientation(self):
        samples = {
            "Left ear": (-0.2, 0.18),
            "Right ear": (0.25, -0.15),
        }
        values = {
            "pitch_link": 0.0,
            "roll_link": 0.0,
            "yaw_link": 0.0,
            "leftear_pitch_link": samples["Left ear"][0],
            "leftear_roll_link": samples["Left ear"][1],
            "rightear_pitch_link": samples["Right ear"][0],
            "rightear_roll_link": samples["Right ear"][1],
        }

        tasks = legacy_joints_to_tasks(values)
        robot = CompleteRobotKinematics()
        for side, (pitch, roll) in samples.items():
            mechanism = robot.five_bars[side]
            _, neutral = mechanism.output_pose(np.zeros(2))
            desired = legacy_ear_orientation(side, pitch, roll) @ neutral
            _, mapped = mechanism.output_pose(np.asarray(tasks[side]))
            _, direct = mechanism.output_pose(np.asarray((roll, pitch)))
            mapped_error = Rotation.from_matrix(desired.T @ mapped).magnitude()
            direct_error = Rotation.from_matrix(desired.T @ direct).magnitude()
            self.assertLess(mapped_error, direct_error * 0.4, side)

    def test_task_packet_derivatives_follow_the_nonlinear_pose_mapping(self):
        positions = {
            "pitch_link": 0.12,
            "roll_link": -0.07,
            "yaw_link": 0.2,
            "leftear_pitch_link": -0.18,
            "leftear_roll_link": 0.11,
            "rightear_pitch_link": 0.16,
            "rightear_roll_link": -0.09,
        }
        velocities = {name: (index + 1) * 0.03 for index, name in enumerate(positions)}
        accelerations = {name: -(index + 1) * 0.04 for index, name in enumerate(positions)}

        packet = json.loads(task_packet(
            positions, 1, velocities=velocities, accelerations=accelerations
        ))

        step = 1.0e-4
        plus_velocity = {
            name: positions[name] + step * velocities[name] for name in positions
        }
        minus_velocity = {
            name: positions[name] - step * velocities[name] for name in positions
        }
        plus_acceleration = {
            name: positions[name] + step * velocities[name]
            + 0.5 * step * step * accelerations[name]
            for name in positions
        }
        minus_acceleration = {
            name: positions[name] - step * velocities[name]
            + 0.5 * step * step * accelerations[name]
            for name in positions
        }
        mapped = legacy_joints_to_tasks(positions)
        mapped_plus_v = legacy_joints_to_tasks(plus_velocity)
        mapped_minus_v = legacy_joints_to_tasks(minus_velocity)
        mapped_plus_a = legacy_joints_to_tasks(plus_acceleration)
        mapped_minus_a = legacy_joints_to_tasks(minus_acceleration)

        for mechanism in ("Left ear", "Right ear", "neck"):
            expected_velocity = (
                np.asarray(mapped_plus_v[mechanism]) - np.asarray(mapped_minus_v[mechanism])
            ) / (2.0 * step)
            expected_acceleration = (
                np.asarray(mapped_plus_a[mechanism]) - 2.0 * np.asarray(mapped[mechanism])
                + np.asarray(mapped_minus_a[mechanism])
            ) / (step * step)
            np.testing.assert_allclose(
                packet["task_velocities"][mechanism], expected_velocity,
                rtol=2.0e-4, atol=2.0e-4,
            )
            np.testing.assert_allclose(
                packet["task_accelerations"][mechanism], expected_acceleration,
                rtol=2.0e-3, atol=2.0e-3,
            )

    def test_legacy_animation_does_not_invent_arm_motion(self):
        tasks = legacy_joints_to_tasks({
            "pitch_link": 0.1,
            "roll_link": -0.2,
            "yaw_link": 0.3,
            "leftear_pitch_link": -0.4,
            "leftear_roll_link": 0.5,
            "rightear_pitch_link": 0.6,
            "rightear_roll_link": -0.7,
        })
        self.assertEqual(tasks["Left arm"], [0.0, 0.0])
        self.assertEqual(tasks["Right arm"], [0.0, 0.0])

    def test_non_finite_legacy_target_is_rejected(self):
        values = {name: 0.0 for name in (
            "pitch_link", "roll_link", "yaw_link", "leftear_pitch_link",
            "leftear_roll_link", "rightear_pitch_link", "rightear_roll_link",
        )}
        values["yaw_link"] = math.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            legacy_joints_to_tasks(values)


if __name__ == "__main__":
    unittest.main()
