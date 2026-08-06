from pathlib import Path

import numpy as np

from bangboo_agent.motion import ActionAssets, JOINT_LIMITS, MotionPlayer, _interpolate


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
