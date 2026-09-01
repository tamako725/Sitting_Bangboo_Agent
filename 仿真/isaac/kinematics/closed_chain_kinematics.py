#!/usr/bin/env python3
"""Task-space kinematics for the complete closed-chain USD mechanism.

The four arm/ear mechanisms expose two universal-joint coordinates (roll and
pitch) while two branch root hinges are actuated.  The neck exposes end-frame
z, roll, pitch, and yaw while the three RRS branch roots and neck-yaw hinge are
actuated.  All joint solutions are bounded to [-pi, pi].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Callable

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


JOINT_LIMIT_RAD = math.pi
CHARACTERISTIC_LENGTH_M = 0.05


# Backward-compatible geometry for the original single closed-chain model.
# Several retained workspace and visualization tools import this API.  Keeping
# it here also makes the newer complete-robot solver additive rather than a
# breaking replacement.
ROD_LENGTH = 0.035031753248237
UNIVERSAL_CENTER = np.array((0.0, 0.0135040659649183, 0.0575), dtype=float)
_LEG_PLATFORM_YZ = (-0.021825494242533, -0.0099841229186911)


@dataclass(frozen=True)
class LegGeometry:
    base_center: np.ndarray
    axis: np.ndarray
    crank_vector: np.ndarray
    platform_point: np.ndarray


LEGS = (
    LegGeometry(
        np.array((-0.00129, 0.013496, 0.0225)),
        np.array((1.0, 0.0, 0.0)),
        np.array((-0.0035, -0.0218174282776147, -0.0100158761669281)),
        np.array((-0.00479, *_LEG_PLATFORM_YZ)),
    ),
    LegGeometry(
        np.array((0.00129, 0.013496, 0.0225)),
        np.array((-1.0, 0.0, 0.0)),
        np.array((0.0035, -0.0218174282776145, -0.0100158761669283)),
        np.array((0.00479, *_LEG_PLATFORM_YZ)),
    ),
)


def safe_name(name: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_]", "_", name)
    result = re.sub(r"_+", "_", result).strip("_")
    return result


def normalized(values: tuple[float, float, float]) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-12:
        raise ValueError(f"zero-length axis: {values}")
    return vector / norm


def axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    return Rotation.from_rotvec(axis * angle).as_matrix()


def rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the minimum-angle rotation matrix mapping source onto target."""
    source = normalized(source)
    target = normalized(target)
    cosine = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if cosine > 1.0 - 1.0e-12:
        return np.eye(3)
    if cosine < -1.0 + 1.0e-12:
        basis = np.eye(3)[int(np.argmin(np.abs(source)))]
        axis = normalized(np.cross(source, basis))
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    cross = np.cross(source, target)
    skew = np.array(
        ((0.0, -cross[2], cross[1]), (cross[2], 0.0, -cross[0]), (-cross[1], cross[0], 0.0))
    )
    return np.eye(3) + skew + skew @ skew * (
        (1.0 - cosine) / float(np.dot(cross, cross))
    )


def wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def output_rotation(row_angle: float, pitch_angle: float) -> np.ndarray:
    return axis_rotation(np.array((0.0, 1.0, 0.0)), row_angle) @ axis_rotation(
        np.array((1.0, 0.0, 0.0)), pitch_angle
    )


def actuator_sphere_position(leg: LegGeometry, actuator_angle: float) -> np.ndarray:
    return leg.base_center + axis_rotation(leg.axis, actuator_angle) @ leg.crank_vector


def platform_sphere_position(
    leg: LegGeometry, row_angle: float, pitch_angle: float
) -> np.ndarray:
    return UNIVERSAL_CENTER + output_rotation(row_angle, pitch_angle) @ leg.platform_point


def leg_constraint_error(
    leg: LegGeometry, actuator_angle: float, row_angle: float, pitch_angle: float
) -> float:
    return float(
        np.linalg.norm(
            platform_sphere_position(leg, row_angle, pitch_angle)
            - actuator_sphere_position(leg, actuator_angle)
        )
        - ROD_LENGTH
    )


def _leg_inverse_candidates(
    leg: LegGeometry, row_angle: float, pitch_angle: float
) -> tuple[float, ...]:
    target = platform_sphere_position(leg, row_angle, pitch_angle)
    axis = leg.axis / np.linalg.norm(leg.axis)
    parallel = axis * float(np.dot(axis, leg.crank_vector))
    cosine_vector = leg.crank_vector - parallel
    sine_vector = np.cross(axis, cosine_vector)
    reduced = target - leg.base_center - parallel
    coefficient_cosine = float(np.dot(reduced, cosine_vector))
    coefficient_sine = float(np.dot(reduced, sine_vector))
    right_hand_side = 0.5 * (
        float(np.dot(reduced, reduced))
        + float(np.dot(cosine_vector, cosine_vector))
        - ROD_LENGTH * ROD_LENGTH
    )
    amplitude = math.hypot(coefficient_cosine, coefficient_sine)
    if amplitude <= 1.0e-14 or abs(right_hand_side / amplitude) > 1.0 + 1.0e-10:
        return ()
    phase = math.atan2(coefficient_sine, coefficient_cosine)
    offset = math.acos(np.clip(right_hand_side / amplitude, -1.0, 1.0))
    return tuple(wrap_to_pi(value) for value in (phase + offset, phase - offset))


def inverse_kinematics(
    row_angle: float,
    pitch_angle: float,
    seed_angles: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    solutions: list[float] = []
    for leg, seed in zip(LEGS, seed_angles, strict=True):
        candidates = _leg_inverse_candidates(leg, row_angle, pitch_angle)
        if not candidates:
            raise ValueError(
                f"unreachable output pose: row={row_angle:g}, pitch={pitch_angle:g}"
            )
        solutions.append(min(candidates, key=lambda value: abs(wrap_to_pi(value - seed))))
    return tuple(solutions)


def _align_positive_z(direction: np.ndarray) -> np.ndarray:
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    z_axis = np.array((0.0, 0.0, 1.0))
    cosine = float(np.clip(direction[2], -1.0, 1.0))
    if cosine > 1.0 - 1.0e-12:
        return np.eye(3)
    if cosine < -1.0 + 1.0e-12:
        return np.diag((1.0, -1.0, -1.0))
    rotation_axis = np.cross(z_axis, direction)
    rotation_axis /= np.linalg.norm(rotation_axis)
    return axis_rotation(rotation_axis, math.acos(cosine))


def link_transforms(
    row_angle: float, pitch_angle: float, joint1: float, joint2: float
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    output = output_rotation(row_angle, pitch_angle)
    actuator_rotations = (
        axis_rotation(LEGS[0].axis, joint1),
        axis_rotation(LEGS[1].axis, joint2),
    )
    spheres = tuple(
        leg.base_center + rotation @ leg.crank_vector
        for leg, rotation in zip(LEGS, actuator_rotations, strict=True)
    )
    platforms = tuple(
        UNIVERSAL_CENTER + output @ leg.platform_point for leg in LEGS
    )
    pitch_on_output = np.array((0.00479, 0.021825494242533, 0.0099841229186911))
    return {
        "base_link": (np.eye(3), np.zeros(3)),
        "Arm1_1": (actuator_rotations[0], LEGS[0].base_center),
        "Arm1_2": (_align_positive_z(platforms[0] - spheres[0]), spheres[0]),
        "Arm1_3": (output, UNIVERSAL_CENTER - output @ pitch_on_output),
        "Arm2_1": (actuator_rotations[1], LEGS[1].base_center),
        "Arm2_2": (_align_positive_z(platforms[1] - spheres[1]), spheres[1]),
        "Ram_Row": (axis_rotation(np.array((0.0, 1.0, 0.0)), row_angle), UNIVERSAL_CENTER),
    }


def demo_output_angles(
    time_seconds: float, amplitude_rad: float, period_seconds: float
) -> tuple[float, float]:
    phase = 2.0 * math.pi * time_seconds / period_seconds
    return amplitude_rad * math.sin(phase), amplitude_rad * math.sin(2.0 * phase)


def wrapped_angle_error(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    return (actual - expected + math.pi) % (2.0 * math.pi) - math.pi


def finite_difference(
    function: Callable[[np.ndarray], np.ndarray],
    point: np.ndarray,
    step: np.ndarray,
) -> np.ndarray:
    output = np.asarray(function(point), dtype=float)
    jacobian = np.empty((output.size, point.size), dtype=float)
    for column in range(point.size):
        plus = point.copy()
        minus = point.copy()
        plus[column] += step[column]
        minus[column] -= step[column]
        jacobian[:, column] = (function(plus) - function(minus)) / (2.0 * step[column])
    return jacobian


@dataclass(frozen=True)
class FiveBarGeometry:
    name: str
    root_body: str
    active_origins: np.ndarray
    active_axes: np.ndarray
    lower_anchor_offsets: np.ndarray
    rod_upper_offsets: np.ndarray
    output_anchor_offsets: np.ndarray
    roll_origin: np.ndarray
    roll_axis: np.ndarray
    pitch_anchor_output: np.ndarray
    pitch_axis: np.ndarray
    task_zero_offset_rad: np.ndarray

    @property
    def active_joint_names(self) -> tuple[str, str]:
        return safe_name(f"{self.name} 1-1"), safe_name(f"{self.name} 2-1")


@dataclass(frozen=True)
class FiveBarSolution:
    task_rad: np.ndarray
    active_rad: np.ndarray
    output_position: np.ndarray
    output_rotation: np.ndarray
    residual_m: float
    jacobian_active_per_task: np.ndarray
    condition_number: float


class FiveBarKinematics:
    def __init__(self, geometry: FiveBarGeometry):
        self.geometry = geometry
        self.rod_lengths = np.linalg.norm(geometry.rod_upper_offsets, axis=1)
        # The authored all-zero joint pose is semantic ``-offset``.  Ear
        # mechanisms use a calibrated semantic zero, while arm offsets remain
        # exactly zero.
        nominal = self._constraint_residual(
            np.zeros(2), -geometry.task_zero_offset_rad
        )
        if np.linalg.norm(nominal) > 2.0e-9:
            raise ValueError(f"{geometry.name} nominal closure mismatch: {nominal}")

    def output_pose(self, task_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        roll, pitch = np.asarray(task_rad, dtype=float)
        roll += float(self.geometry.task_zero_offset_rad[0])
        pitch += float(self.geometry.task_zero_offset_rad[1])
        rotation = axis_rotation(self.geometry.roll_axis, roll) @ axis_rotation(
            self.geometry.pitch_axis, pitch
        )
        position = self.geometry.roll_origin - rotation @ self.geometry.pitch_anchor_output
        return position, rotation

    def _constraint_residual(self, active_rad: np.ndarray, task_rad: np.ndarray) -> np.ndarray:
        output_position, output_rotation = self.output_pose(task_rad)
        residual = np.empty(2, dtype=float)
        for branch in range(2):
            lower_rotation = axis_rotation(
                self.geometry.active_axes[branch], float(active_rad[branch])
            )
            lower_anchor = (
                self.geometry.active_origins[branch]
                + lower_rotation @ self.geometry.lower_anchor_offsets[branch]
            )
            upper_anchor = (
                output_position
                + output_rotation @ self.geometry.output_anchor_offsets[branch]
            )
            residual[branch] = np.linalg.norm(upper_anchor - lower_anchor) - self.rod_lengths[branch]
        return residual

    def inverse(
        self,
        roll_rad: float,
        pitch_rad: float,
        seed_active_rad: np.ndarray | None = None,
    ) -> FiveBarSolution:
        task = np.asarray((roll_rad, pitch_rad), dtype=float)
        if np.any(np.abs(task) > JOINT_LIMIT_RAD + 1.0e-12):
            raise ValueError(f"{self.geometry.name} task exceeds +/-180 degrees: {task}")
        seed = np.zeros(2) if seed_active_rad is None else np.asarray(seed_active_rad, dtype=float)
        result = least_squares(
            lambda active: self._constraint_residual(active, task),
            np.clip(seed, -JOINT_LIMIT_RAD, JOINT_LIMIT_RAD),
            bounds=(-JOINT_LIMIT_RAD, JOINT_LIMIT_RAD),
            xtol=1.0e-13,
            ftol=1.0e-13,
            gtol=1.0e-13,
            max_nfev=200,
        )
        residual = self._constraint_residual(result.x, task)
        max_residual = float(np.abs(residual).max())
        if not result.success or max_residual > 1.0e-7:
            raise ValueError(
                f"{self.geometry.name} target is unreachable from the selected branch: "
                f"task={task}, residual={residual}, status={result.message}"
            )
        jacobian = self._inverse_jacobian(result.x, task)
        condition_number = (
            math.inf
            if not np.all(np.isfinite(jacobian))
            else float(np.linalg.cond(jacobian))
        )
        output_position, output_rotation = self.output_pose(task)
        return FiveBarSolution(
            task,
            result.x,
            output_position,
            output_rotation,
            max_residual,
            jacobian,
            condition_number,
        )

    def _inverse_jacobian(self, active: np.ndarray, task: np.ndarray) -> np.ndarray:
        q_step = np.full(2, 1.0e-6)
        task_step = np.full(2, 1.0e-6)
        f_q = finite_difference(lambda q: self._constraint_residual(q, task), active, q_step)
        f_task = finite_difference(lambda x: self._constraint_residual(active, x), task, task_step)
        if np.linalg.cond(f_q) > 1.0e10:
            return np.full((2, 2), np.nan)
        return -np.linalg.solve(f_q, f_task)

    def forward(
        self,
        active_rad: np.ndarray,
        seed_task_rad: np.ndarray | None = None,
    ) -> FiveBarSolution:
        active = np.asarray(active_rad, dtype=float)
        if np.any(np.abs(active) > JOINT_LIMIT_RAD + 1.0e-12):
            raise ValueError(f"{self.geometry.name} active angle exceeds +/-180 degrees")
        seed = np.zeros(2) if seed_task_rad is None else np.asarray(seed_task_rad, dtype=float)
        result = least_squares(
            lambda task: self._constraint_residual(active, task),
            np.clip(seed, -JOINT_LIMIT_RAD, JOINT_LIMIT_RAD),
            bounds=(-JOINT_LIMIT_RAD, JOINT_LIMIT_RAD),
            xtol=1.0e-13,
            ftol=1.0e-13,
            gtol=1.0e-13,
            max_nfev=200,
        )
        residual = self._constraint_residual(active, result.x)
        max_residual = float(np.abs(residual).max())
        if not result.success or max_residual > 1.0e-7:
            raise ValueError(
                f"{self.geometry.name} forward solve failed: active={active}, residual={residual}"
            )
        jacobian = self._inverse_jacobian(active, result.x)
        condition_number = (
            math.inf
            if not np.all(np.isfinite(jacobian))
            else float(np.linalg.cond(jacobian))
        )
        output_position, output_rotation = self.output_pose(result.x)
        return FiveBarSolution(
            result.x,
            active,
            output_position,
            output_rotation,
            max_residual,
            jacobian,
            condition_number,
        )


@dataclass(frozen=True)
class NeckGeometry:
    root_origins: np.ndarray
    root_axes: np.ndarray
    elbow_offsets: np.ndarray
    elbow_axes: np.ndarray
    rod_upper_offsets: np.ndarray
    platform_anchor_offsets: np.ndarray
    platform_face_normal: np.ndarray
    yaw_origin: np.ndarray
    yaw_axis: np.ndarray

    @property
    def active_joint_names(self) -> tuple[str, str, str, str]:
        return "neck_1_1", "neck_2_1", "neck_3_1", "neck_yaw"


@dataclass(frozen=True)
class NeckState:
    passive_rad: np.ndarray
    platform_position: np.ndarray
    platform_rotvec: np.ndarray


@dataclass(frozen=True)
class NeckSolution:
    task: np.ndarray  # z [m], roll/pitch/yaw [rad]
    active_rad: np.ndarray  # three branch roots + yaw hinge
    state: NeckState
    end_position: np.ndarray
    end_rotation: np.ndarray
    closure_error_m: float
    task_error: np.ndarray
    jacobian_active_per_scaled_task: np.ndarray | None
    condition_number: float | None


class NeckKinematics:
    def __init__(self, geometry: NeckGeometry):
        self.geometry = geometry
        self.nominal_platform_position = (
            geometry.root_origins[0]
            + geometry.elbow_offsets[0]
            + geometry.rod_upper_offsets[0]
        )
        self.nominal_state = NeckState(
            np.zeros(3), self.nominal_platform_position.copy(), np.zeros(3)
        )
        # Both neck_1_3.STL and neck_yaw.STL use this mounting-face normal.
        # Semantic zero is the physical RSS platform pose that maps that face
        # onto world/platform +Z, not an identity rotation of the STL axes.
        self.platform_zero_rotation = rotation_between(
            geometry.platform_face_normal, np.asarray((0.0, 0.0, 1.0))
        )
        self.nominal_end_position = (
            self.nominal_platform_position
            + self.platform_zero_rotation @ geometry.yaw_origin
        )
        error = self._closure_residual(np.zeros(3), self.nominal_state)
        if np.linalg.norm(error) > 2.0e-9:
            raise ValueError(f"neck nominal closure mismatch: {error.reshape(3, 3)}")

    def _closure_residual(self, active: np.ndarray, state: NeckState) -> np.ndarray:
        platform_rotation = Rotation.from_rotvec(state.platform_rotvec).as_matrix()
        residual: list[float] = []
        for branch in range(3):
            root_rotation = axis_rotation(
                self.geometry.root_axes[branch], float(active[branch])
            )
            elbow_rotation = axis_rotation(
                self.geometry.elbow_axes[branch], float(state.passive_rad[branch])
            )
            upper = (
                self.geometry.root_origins[branch]
                + root_rotation @ self.geometry.elbow_offsets[branch]
                + root_rotation @ elbow_rotation @ self.geometry.rod_upper_offsets[branch]
            )
            platform_anchor = (
                state.platform_position
                + platform_rotation @ self.geometry.platform_anchor_offsets[branch]
            )
            residual.extend(upper - platform_anchor)
        return np.asarray(residual)

    @staticmethod
    def _state_from_vector(vector: np.ndarray) -> NeckState:
        return NeckState(vector[:3], vector[3:6], vector[6:9])

    @staticmethod
    def _state_vector(state: NeckState) -> np.ndarray:
        return np.concatenate((state.passive_rad, state.platform_position, state.platform_rotvec))

    def end_pose(self, state: NeckState, yaw_rad: float) -> tuple[np.ndarray, np.ndarray]:
        platform_rotation = Rotation.from_rotvec(state.platform_rotvec).as_matrix()
        end_position = state.platform_position + platform_rotation @ self.geometry.yaw_origin
        # Express the command in the calibrated mounting-face frame.  At zero,
        # platform_rotation == platform_zero_rotation and the semantic frame is
        # identity.  The physical yaw hinge rotates around the face normal;
        # after calibration that is exactly semantic +Z.
        end_rotation = (
            platform_rotation
            @ self.platform_zero_rotation.T
            @ axis_rotation(self.geometry.yaw_axis, yaw_rad)
        )
        return end_position, end_rotation

    def task_from_pose(
        self, state: NeckState, yaw_rad: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        end_position, end_rotation = self.end_pose(state, yaw_rad)
        roll, pitch, yaw = Rotation.from_matrix(end_rotation).as_euler("xyz")
        task = np.asarray(
            (end_position[2] - self.nominal_end_position[2], roll, pitch, yaw), dtype=float
        )
        return task, end_position, end_rotation

    def forward(
        self,
        branch_active_rad: np.ndarray,
        yaw_rad: float,
        seed_state: NeckState | None = None,
    ) -> NeckSolution:
        active = np.asarray(branch_active_rad, dtype=float)
        if np.any(np.abs(active) > JOINT_LIMIT_RAD + 1.0e-12) or abs(yaw_rad) > JOINT_LIMIT_RAD + 1.0e-12:
            raise ValueError("neck active angle exceeds +/-180 degrees")
        seed = self.nominal_state if seed_state is None else seed_state
        x0 = self._state_vector(seed)
        lower = np.r_[-np.full(3, JOINT_LIMIT_RAD), np.full(3, -1.0), -np.full(3, JOINT_LIMIT_RAD)]
        upper = np.r_[np.full(3, JOINT_LIMIT_RAD), np.full(3, 1.0), np.full(3, JOINT_LIMIT_RAD)]
        result = least_squares(
            lambda vector: self._closure_residual(active, self._state_from_vector(vector)),
            np.clip(x0, lower, upper),
            bounds=(lower, upper),
            xtol=1.0e-13,
            ftol=1.0e-13,
            gtol=1.0e-13,
            max_nfev=500,
        )
        state = self._state_from_vector(result.x)
        closure = self._closure_residual(active, state).reshape(3, 3)
        closure_error = float(np.linalg.norm(closure, axis=1).max())
        if not result.success or closure_error > 1.0e-7:
            raise ValueError(
                f"neck forward solve failed: active={active}, closure={closure}, status={result.message}"
            )
        task, end_position, end_rotation = self.task_from_pose(state, yaw_rad)
        return NeckSolution(
            task,
            np.r_[active, yaw_rad],
            state,
            end_position,
            end_rotation,
            closure_error,
            np.zeros(4),
            None,
            None,
        )

    def inverse(
        self,
        z_m: float,
        roll_rad: float,
        pitch_rad: float,
        yaw_rad: float,
        seed: NeckSolution | None = None,
        compute_jacobian: bool = True,
    ) -> NeckSolution:
        target = np.asarray((z_m, roll_rad, pitch_rad, yaw_rad), dtype=float)
        if np.any(np.abs(target[1:]) > JOINT_LIMIT_RAD + 1.0e-12):
            raise ValueError(f"neck orientation target exceeds +/-180 degrees: {target}")
        if abs(z_m) > 0.2:
            raise ValueError(f"neck z target exceeds the 0.2 m safety bound: {z_m}")
        if seed is None:
            x0 = np.r_[np.zeros(3), self._state_vector(self.nominal_state), 0.0]
        else:
            x0 = np.r_[seed.active_rad[:3], self._state_vector(seed.state), seed.active_rad[3]]
        lower = np.r_[
            -np.full(3, JOINT_LIMIT_RAD),
            -np.full(3, JOINT_LIMIT_RAD),
            np.full(3, -1.0),
            -np.full(3, JOINT_LIMIT_RAD),
            -JOINT_LIMIT_RAD,
        ]
        upper = np.r_[
            np.full(3, JOINT_LIMIT_RAD),
            np.full(3, JOINT_LIMIT_RAD),
            np.full(3, 1.0),
            np.full(3, JOINT_LIMIT_RAD),
            JOINT_LIMIT_RAD,
        ]
        target_rotation = Rotation.from_euler("xyz", target[1:4])

        def residual(vector: np.ndarray) -> np.ndarray:
            active = vector[:3]
            state = self._state_from_vector(vector[3:12])
            hinge_yaw = float(vector[12])
            closure = self._closure_residual(active, state)
            end_position, end_rotation = self.end_pose(state, hinge_yaw)
            z_error = end_position[2] - self.nominal_end_position[2] - target[0]
            orientation_error = (
                target_rotation.inv() * Rotation.from_matrix(end_rotation)
            ).as_rotvec()
            return np.r_[closure, z_error, CHARACTERISTIC_LENGTH_M * orientation_error]

        result = least_squares(
            residual,
            np.clip(x0, lower, upper),
            bounds=(lower, upper),
            xtol=1.0e-12,
            ftol=1.0e-12,
            gtol=1.0e-12,
            max_nfev=1000,
        )
        active = result.x[:3]
        state = self._state_from_vector(result.x[3:12])
        hinge_yaw = float(result.x[12])
        closure = self._closure_residual(active, state).reshape(3, 3)
        closure_error = float(np.linalg.norm(closure, axis=1).max())
        actual_task, end_position, end_rotation = self.task_from_pose(state, hinge_yaw)
        task_error = np.r_[
            actual_task[0] - target[0], wrapped_angle_error(actual_task[1:], target[1:])
        ]
        if (
            not result.success
            or closure_error > 2.0e-7
            or abs(task_error[0]) > 2.0e-7
            or np.max(np.abs(task_error[1:])) > 2.0e-5
        ):
            raise ValueError(
                "neck target is unreachable from the selected branch: "
                f"target={target}, actual={actual_task}, closure={closure_error:g}, "
                f"task_error={task_error}, status={result.message}"
            )
        solution = NeckSolution(
            target,
            np.r_[active, hinge_yaw],
            state,
            end_position,
            end_rotation,
            closure_error,
            task_error,
            None,
            None,
        )
        if not compute_jacobian:
            return solution
        jacobian = self.inverse_jacobian(target, solution)
        return NeckSolution(
            solution.task,
            solution.active_rad,
            solution.state,
            solution.end_position,
            solution.end_rotation,
            solution.closure_error_m,
            solution.task_error,
            jacobian,
            float(np.linalg.cond(jacobian)),
        )

    def inverse_jacobian(self, task: np.ndarray, seed: NeckSolution) -> np.ndarray:
        scaled = np.asarray(task, dtype=float).copy()
        scaled[0] /= CHARACTERISTIC_LENGTH_M
        step = np.full(4, 1.0e-5)

        def solve_scaled(scaled_task: np.ndarray) -> np.ndarray:
            unscaled = scaled_task.copy()
            unscaled[0] *= CHARACTERISTIC_LENGTH_M
            return self.inverse(*unscaled, seed=seed, compute_jacobian=False).active_rad

        return finite_difference(solve_scaled, scaled, step)


def five_bar_geometries() -> dict[str, FiveBarGeometry]:
    entries = (
        FiveBarGeometry(
            "Left arm",
            "base_link",
            np.array(((0.01155, -0.085792, -0.01625), (-0.01155, -0.085792, -0.01625))),
            np.array(((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0))),
            np.array(((-0.004675, 0.015888, 0.012149), (0.004675, 0.015888, 0.012149))),
            np.array(((0.0, -0.049415, 0.034031), (0.0, -0.049415, 0.034031))),
            np.array(((0.0, 0.0, 0.0), (-0.01375, 0.0, 0.0))),
            np.array((0.0, -0.13521, 0.017781)),
            normalized((0.0, -1.0, 0.0)),
            np.array((-0.006875, -0.015891, -0.012149)),
            normalized((1.0, 0.0, 0.0)),
            np.zeros(2),
        ),
        FiveBarGeometry(
            "Right arm",
            "base_link",
            np.array(((0.01155, 0.085792, -0.01625), (-0.01155, 0.085792, -0.01625))),
            np.array(((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0))),
            np.array(((-0.004675, -0.015888, 0.012149), (0.004675, -0.015888, 0.012149))),
            np.array(((0.0, 0.049415, 0.034031), (0.0, 0.049415, 0.034031))),
            np.array(((0.0, 0.0, 0.0), (-0.01375, 0.0, 0.0))),
            np.array((0.0, 0.13521, 0.017781)),
            normalized((0.0, 1.0, 0.0)),
            np.array((-0.006875, 0.015891, -0.012149)),
            normalized((1.0, 0.0, 0.0)),
            np.zeros(2),
        ),
        FiveBarGeometry(
            "Left ear",
            "neck_yaw",
            np.array(((0.0032919, -0.059697, 0.017474), (0.00095722, -0.036611, 0.021194))),
            np.array((normalized((0.099349, -0.98238, -0.15831)), normalized((-0.099349, 0.98238, 0.15831)))),
            np.array(((0.015652, 0.0073444, -0.010801), (0.017848, -0.00063165, -0.0098303))),
            np.array(((0.014044, -0.0045455, 0.037177), (0.0135085485496401, -0.00484424655973081, 0.0373370109560927))),
            np.array(((0.0, 0.0, 0.0), (-0.0006741314503599, 0.0148112034402692, 0.0048507109560927))),
            np.array((0.01372, -0.052262, 0.052101)),
            normalized((0.93828, 0.14546, -0.3138)),
            np.array((-0.0192679, 0.0046361, 0.008251)),
            normalized((-0.043178, 0.94943, 0.311)),
            # Semantic zero aligns the visual ear plate's principal long axis
            # with world Z after the calibrated neck-platform rotation.
            np.array((-0.25530642618994237, -0.15083944259844362)),
        ),
        FiveBarGeometry(
            "Right ear",
            "neck_yaw",
            np.array(((0.0019157, 0.051189, 0.035439), (0.00015458, 0.02806, 0.031672))),
            np.array((normalized((0.074941, 0.98422, 0.1603)), normalized((-0.074941, -0.98422, -0.1603)))),
            np.array(((0.019487, -0.0050559, -0.0033328), (0.018959, 0.0036369, -0.006552))),
            np.array(((0.012255, -0.0093906, 0.0369), (0.0118781546841769, -0.00878092454230478, 0.0371726352960336))),
            np.array(((0.0, 0.0, 0.0), (-0.0026659653158231, -0.0138265245423048, -0.0067135647039664))),
            np.array((0.01266, 0.033457, 0.065987)),
            normalized((0.94029, -0.016221, -0.33999)),
            np.array((-0.0209977, -0.0032855, -0.0030192)),
            normalized((0.1709, 0.88632, 0.43037)),
            np.array((-0.2076070392909243, 0.19142875689945316)),
        ),
    )
    return {entry.name: entry for entry in entries}


def neck_geometry() -> NeckGeometry:
    return NeckGeometry(
        root_origins=np.array(
            ((0.05885, 0.02905, 0.01), (-0.062155, 0.021072, 0.01), (-0.021072, -0.062155, 0.01))
        ),
        root_axes=np.array(
            (normalized((0.0, 1.0, 0.0)), normalized((-0.70711, -0.70711, 0.0)), normalized((0.70711, -0.70711, 0.0)))
        ),
        elbow_offsets=np.array(
            ((-0.0221547282059921, -0.02905, 0.0202279019702648), (0.033138, 0.0079454, 0.024139), (-0.0025497, 0.038533, 0.015893))
        ),
        elbow_axes=np.array(
            (normalized((0.0, 1.0, 0.0)), normalized((0.70711, 0.70711, 0.0)), normalized((0.70711, -0.70711, 0.0)))
        ),
        rod_upper_offsets=np.array(
            ((-0.0044062, 0.0, 0.042774), (0.006656602082, -0.006656603046, 0.041956875371), (0.001310539758, 0.001310540716, 0.042960039074))
        ),
        platform_anchor_offsets=np.array(
            ((0.0, 0.0, 0.0), (-0.054649469712, 0.022360796954, 0.003093973401), (-0.054600232036, -0.022311459284, -0.004148862897))
        ),
        # Area-dominant mounting face shared by neck 1-3.STL and neck yaw.STL.
        # It is tilted 9.226 degrees from the STL local +Z axis.
        platform_face_normal=normalized((-0.0095973701, -0.1600370970, 0.9870643434)),
        yaw_origin=np.array((-0.032544, -0.0090756, 0.055756)),
        # Semantic yaw is about the calibrated mounting-face +Z axis.
        yaw_axis=np.array((0.0, 0.0, 1.0)),
    )


class CompleteRobotKinematics:
    def __init__(self):
        self.five_bars = {
            name: FiveBarKinematics(geometry)
            for name, geometry in five_bar_geometries().items()
        }
        self.neck = NeckKinematics(neck_geometry())


if __name__ == "__main__":
    robot = CompleteRobotKinematics()
    for name, mechanism in robot.five_bars.items():
        solution = mechanism.inverse(math.radians(5.0), math.radians(5.0))
        print(name, np.degrees(solution.active_rad), solution.condition_number)
    # The z/tilt workspace is coupled.  This deliberately conservative combined
    # target is used as a deterministic smoke test; +/-pi remains the joint limit,
    # not a promise that every Cartesian combination is reachable.
    neck = robot.neck.inverse(0.0002, math.radians(0.5), math.radians(0.5), math.radians(2.0))
    print("neck", np.r_[neck.active_rad[:3] * 180.0 / math.pi, neck.active_rad[3] * 180.0 / math.pi])
