from pathlib import Path

import numpy as np

from bangboo_agent.motion import (
    ActionAssets,
    JOINT_LIMITS,
    MotionPlayer,
    _adaptive_quintic_bridge,
    _close_sleep_loop_seam,
    _curve_peak_dynamics,
    _hermite_state,
    _interpolate,
    _limited_tangents,
    _smooth_noncyclic_ear_endpoints,
    _smooth_pitch_dynamic_peaks,
)


class _Library:
    def __init__(self):
        self.path = Path("slow-motion.bvh")
        self.actions = {
            "M1U0I0E0": ActionAssets(
                "M1U0I0E0", Path("slow-motion"), (self.path,), None, ()
            )
        }
        targets = np.zeros((2, 7), dtype=np.float64)
        targets[1] = np.arange(1.0, 8.0)
        self._motion = {"targets": targets, "fps": 10.0, "duration": 0.2}

    def variant_motion(self, code, variant):
        return None, None

    def motion(self, path):
        assert path == self.path
        return self._motion


class _SegmentedLibrary:
    def __init__(self):
        self.entry_path = Path("entry-motion.bvh")
        self.loop_path = Path("loop-motion.bvh")
        self.actions = {
            "M1U0I0E0": ActionAssets(
                "M1U0I0E0", Path("segmented-motion"),
                (self.entry_path, self.loop_path), None, (),
            )
        }
        entry_targets = np.zeros((2, 7), dtype=np.float64)
        entry_targets[-1, 3:] = np.deg2rad([2.0, -3.0, 1.0, -2.0])
        loop_targets = np.zeros((2, 7), dtype=np.float64)
        loop_targets[0, 3:] = np.deg2rad([8.0, -9.0, 7.0, -8.0])
        loop_targets[1, 3:] = np.deg2rad([9.0, -8.0, 6.0, -7.0])
        self._motions = {
            self.entry_path: {
                "targets": entry_targets, "fps": 10.0, "duration": 0.2,
            },
            self.loop_path: {
                "targets": loop_targets, "fps": 10.0, "duration": 0.2,
            },
        }

    def variant_motion(self, code, variant):
        return None, None

    def motion(self, path):
        return self._motions[path]


def test_motion_player_interpolates_between_native_bvh_frames():
    player = MotionPlayer(_Library(), blend_seconds=0.0)
    player.request("M1U0I0E0", now=0.0)

    sample = player.sample(0.05)  # Halfway between frame 0 and frame 1 at 10 FPS.

    assert sample["frame"] == 0  # Discrete expression/audio frame remains unchanged.
    np.testing.assert_allclose(sample["joints"], np.arange(1.0, 8.0) * 0.5)


def test_motion_amplitude_scale_applies_to_every_joint_and_keeps_limits():
    player = MotionPlayer(
        _Library(), blend_seconds=0.0, motion_amplitude_scale=1.2
    )
    player.request("M1U0I0E0", now=0.0)

    sample = player.sample(0.05)

    expected = np.clip(
        np.arange(1.0, 8.0) * 0.5 * 1.2,
        JOINT_LIMITS[:, 0],
        JOINT_LIMITS[:, 1],
    )
    np.testing.assert_allclose(sample["joints"], expected)


def test_ear_motion_amplitude_scale_uses_physical_axis_direction():
    scales = {
        "left_roll_negative": 1.1,
        "left_roll_positive": 1.2,
        "left_pitch_negative": 1.3,
        "left_pitch_positive": 1.4,
        "right_roll_negative": 1.5,
        "right_roll_positive": 1.6,
        "right_pitch_negative": 1.7,
        "right_pitch_positive": 1.8,
    }
    cases = (
        (
            [0.2, -0.2, 0.2, 0.2, -0.2, -0.2, 0.2],
            [0.125, -0.125, 0.125, 0.13, -0.11, -0.17, 0.16],
        ),
        (
            [0.2, -0.2, 0.2, -0.2, 0.2, 0.2, -0.2],
            [0.125, -0.125, 0.125, -0.14, 0.12, 0.18, -0.15],
        ),
    )
    for targets, expected in cases:
        library = _Library()
        library._motion["targets"][1] = np.array(targets)
        player = MotionPlayer(
            library,
            blend_seconds=0.0,
            motion_amplitude_scale=1.25,
            ear_motion_amplitude_scale=scales,
        )
        player.request("M1U0I0E0", now=0.0)

        sample = player.sample(0.05)

        np.testing.assert_allclose(sample["joints"], expected)


def test_cyclic_interpolation_wraps_from_last_frame_to_first():
    values = np.array([[0.0], [10.0], [20.0]])
    np.testing.assert_allclose(_interpolate(values, 2.5, cyclic=True), [10.0])
    np.testing.assert_allclose(_interpolate(values, 2.5, cyclic=False), [20.0])


def test_limited_hermite_preserves_keys_and_does_not_overshoot_extrema():
    values = np.array([[0.0], [1.0], [0.25], [0.75]], dtype=np.float64)
    tangents = _limited_tangents(values, cyclic=False)
    for frame, expected in enumerate(values):
        position, _, _, _ = _hermite_state(values, tangents, float(frame), False)
        np.testing.assert_allclose(position, expected)
    for position in np.linspace(0.0, len(values) - 1, 301):
        value, _, _, _ = _hermite_state(values, tangents, position, False)
        lower = int(min(len(values) - 2, np.floor(position)))
        segment_limits = sorted((values[lower, 0], values[lower + 1, 0]))
        assert segment_limits[0] - 1e-12 <= value[0] <= segment_limits[1] + 1e-12


def test_periodic_seam_shaping_closes_position_and_velocity():
    targets = np.zeros((20, 7), dtype=np.float64)
    targets[:, 6] = np.linspace(0.0, np.deg2rad(1.67), len(targets))
    shaped = _close_sleep_loop_seam(targets, fps=24.0, seam_seconds=0.4)
    tangents = _limited_tangents(shaped, cyclic=True)
    np.testing.assert_allclose(shaped[0, 3:], shaped[-1, 3:], atol=1e-12)
    np.testing.assert_allclose(tangents[0, 3:], tangents[-1, 3:], atol=1e-12)


def test_periodic_seam_shaping_distributes_both_boundary_corrections():
    targets = np.zeros((30, 7), dtype=np.float64)
    targets[:, 4] = np.linspace(np.deg2rad(12.0), np.deg2rad(-8.0), len(targets))

    shaped = _close_sleep_loop_seam(targets, fps=24.0, seam_seconds=0.4)
    seam = 0.5 * (targets[0, 4] + targets[-1, 4])

    np.testing.assert_allclose(shaped[[0, -1], 4], seam, atol=1e-12)
    # Both windows must be progressively corrected. This specifically catches
    # an in-place alias bug that used to change frame zero and leave frame one
    # at its original value, producing a large artificial velocity spike.
    assert shaped[1, 4] != targets[1, 4]
    assert shaped[-2, 4] != targets[-2, 4]
    assert abs(shaped[1, 4] - shaped[0, 4]) < abs(targets[1, 4] - seam)
    assert abs(shaped[-1, 4] - shaped[-2, 4]) < abs(seam - targets[-2, 4])


def test_noncyclic_endpoint_smoothing_eases_ears_and_preserves_boundaries():
    targets = np.zeros((12, 7), dtype=np.float64)
    targets[:, 0] = np.linspace(0.0, 1.0, len(targets))
    targets[:, 3:] = np.linspace(0.0, 1.0, len(targets))[:, None]

    shaped = _smooth_noncyclic_ear_endpoints(
        targets, fps=24.0, smoothing_seconds=0.12
    )

    np.testing.assert_allclose(shaped[[0, -1], 3:], targets[[0, -1], 3:])
    np.testing.assert_allclose(shaped[:, :3], targets[:, :3])
    assert np.max(np.abs(shaped[1, 3:] - shaped[0, 3:])) < np.max(
        np.abs(targets[1, 3:] - targets[0, 3:])
    )
    assert np.max(np.abs(shaped[-1, 3:] - shaped[-2, 3:])) < np.max(
        np.abs(targets[-1, 3:] - targets[-2, 3:])
    )


def test_pitch_peak_smoothing_is_local_fixed_time_and_bounded():
    targets = np.zeros((41, 7), dtype=np.float64)
    baseline = np.linspace(0.0, np.deg2rad(10.0), len(targets))
    targets[:, 3] = baseline
    targets[:, 5] = baseline
    targets[20, 3] += np.deg2rad(18.0)
    targets[20, 5] -= np.deg2rad(18.0)

    shaped, report = _smooth_pitch_dynamic_peaks(
        targets,
        fps=24.0,
        cyclic=False,
        velocity_limit_deg_s=200.0,
        acceleration_limit_deg_s2=6000.0,
        jerk_limit_deg_s3=150000.0,
        window_seconds=0.2,
    )

    assert shaped.shape == targets.shape
    assert report["windows"] == ((12, 27),)
    np.testing.assert_array_equal(shaped[:12], targets[:12])
    np.testing.assert_array_equal(shaped[28:], targets[28:])
    np.testing.assert_array_equal(shaped[:, [0, 1, 2, 4, 6]], targets[:, [0, 1, 2, 4, 6]])
    # Two fixed samples on both sides retain boundary position and velocity.
    np.testing.assert_array_equal(shaped[[12, 13, 26, 27]], targets[[12, 13, 26, 27]])
    velocity, acceleration, jerk = _curve_peak_dynamics(
        shaped, _limited_tangents(shaped, cyclic=False), 24.0, cyclic=False
    )
    pitch = np.asarray((3, 5))
    assert np.rad2deg(np.max(velocity[pitch])) <= 200.0
    assert np.rad2deg(np.max(acceleration[pitch])) <= 6000.0
    assert np.rad2deg(np.max(jerk[pitch])) <= 150000.0


def test_pitch_peak_smoothing_leaves_normal_trajectory_unchanged():
    targets = np.zeros((41, 7), dtype=np.float64)
    targets[:, 3] = np.linspace(0.0, np.deg2rad(5.0), len(targets))
    targets[:, 5] = np.linspace(0.0, np.deg2rad(-5.0), len(targets))

    shaped, report = _smooth_pitch_dynamic_peaks(
        targets,
        fps=24.0,
        cyclic=False,
        velocity_limit_deg_s=200.0,
        acceleration_limit_deg_s2=6000.0,
        jerk_limit_deg_s3=150000.0,
        window_seconds=0.2,
    )

    np.testing.assert_array_equal(shaped, targets)
    assert report["windows"] == ()
    assert report["smoothed_frames"] == 0


def test_adaptive_minimum_jerk_bridge_preserves_q_v_a_and_limits():
    q0 = np.zeros(7)
    q1 = np.zeros(7)
    q1[3:] = np.deg2rad([14.52, -8.0, 4.0, -12.0])
    zero = np.zeros(7)
    bridge = _adaptive_quintic_bridge(
        q0, zero, zero, q1, zero, zero,
        started_at=10.0,
        minimum_seconds=0.12,
        maximum_seconds=0.8,
        velocity_limit=np.deg2rad(90.0),
        acceleration_limit=np.deg2rad(500.0),
        jerk_limit=np.deg2rad(4000.0),
        target_path=None,
        target_phase="exit",
    )
    start = bridge.sample(10.0)
    end = bridge.sample(10.0 + bridge.duration)
    np.testing.assert_allclose(start[0], q0, atol=1e-12)
    np.testing.assert_allclose(start[1], zero, atol=1e-12)
    np.testing.assert_allclose(start[2], zero, atol=1e-10)
    np.testing.assert_allclose(end[0], q1, atol=1e-10)
    np.testing.assert_allclose(end[1], zero, atol=1e-10)
    np.testing.assert_allclose(end[2], zero, atol=1e-9)
    samples = [bridge.sample(10.0 + value * bridge.duration) for value in np.linspace(0, 1, 201)]
    assert max(np.max(np.abs(sample[1][3:])) for sample in samples) <= np.deg2rad(90.0) * 1.001
    assert max(np.max(np.abs(sample[2][3:])) for sample in samples) <= np.deg2rad(500.0) * 1.001
    assert max(np.max(np.abs(sample[3][3:])) for sample in samples) <= np.deg2rad(4000.0) * 1.001


def test_entry_to_loop_transition_uses_state_continuous_bridge():
    library = _SegmentedLibrary()
    player = MotionPlayer(
        library,
        blend_seconds=0.0,
        ear_trajectory_enabled=True,
        ear_bridge_min_seconds=0.12,
        ear_bridge_max_seconds=0.8,
    )
    player.request("M1U0I0E0", now=0.0)
    initial = player.sample(0.0)
    action_started_at = initial["bridge_duration_seconds"]
    entry_last_at = action_started_at + 0.19
    entry_last = player.sample(entry_last_at)
    player.commit_output_pose(entry_last["joints"], now=entry_last_at)

    boundary_at = action_started_at + 0.2
    boundary = player.sample(boundary_at)

    assert boundary["phase"] == "bridge"
    assert boundary["bridge_active"] is True
    assert boundary["motion_path"] == str(library.loop_path)
    np.testing.assert_allclose(boundary["joints"], entry_last["joints"], atol=1e-12)

    bridge_end = boundary_at + boundary["bridge_duration_seconds"]
    before_loop = player.sample(bridge_end - 1e-6)
    loop_first = player.sample(bridge_end)

    assert loop_first["phase"] == "loop"
    assert loop_first["bridge_active"] is False
    np.testing.assert_allclose(
        loop_first["joints"], library.motion(library.loop_path)["targets"][0],
        atol=1e-12,
    )
    np.testing.assert_allclose(before_loop["joints"], loop_first["joints"], atol=1e-4)


def test_initial_action_uses_state_continuous_bridge_to_first_frame():
    player = MotionPlayer(
        _SegmentedLibrary(),
        blend_seconds=0.0,
        ear_trajectory_enabled=True,
        ear_bridge_min_seconds=0.12,
        ear_bridge_max_seconds=0.8,
    )

    player.request("M1U0I0E0", now=0.0)
    first = player.sample(0.0)

    assert first["phase"] == "bridge"
    assert first["bridge_active"] is True
    np.testing.assert_allclose(first["joints"], np.zeros(7), atol=1e-12)


def test_committed_acceleration_uses_previous_final_output_velocity():
    library = _SegmentedLibrary()
    player = MotionPlayer(library, blend_seconds=0.0)
    player.request("M1U0I0E0", now=0.0)

    # Model a 50% overlay: sample() reports a 1 rad/s source velocity while
    # the final mixed position advances steadily at 0.5 rad/s. The old code
    # compared those two different signals every cycle and emitted -50 rad/s².
    player.sample(0.0)
    player.commit_output_pose(np.zeros(7), now=0.0)

    player.sample(0.01)
    player.last_velocity = np.ones(7)
    player.commit_output_pose(np.full(7, 0.005), now=0.01)
    np.testing.assert_array_equal(player.last_acceleration, np.zeros(7))

    player.sample(0.02)
    player.last_velocity = np.ones(7)
    player.commit_output_pose(np.full(7, 0.010), now=0.02)

    np.testing.assert_allclose(player.last_velocity, np.full(7, 0.5))
    np.testing.assert_allclose(player.last_acceleration, np.zeros(7), atol=1e-12)
