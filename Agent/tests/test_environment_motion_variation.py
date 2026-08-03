from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from bangboo_agent.config import load_config
from bangboo_agent.motion import (
    ActionAssets,
    ActionLibrary,
    ENVIRONMENT_MOTION_VARIATION_CODES,
    JOINT_LIMITS,
    MotionPlayer,
)


CONFIG = Path(__file__).parents[1] / "config" / "agent.toml"


class FakeLibrary:
    def __init__(self):
        self.environment = Path("environment.bvh")
        self.social = Path("social.bvh")
        self.actions = {
            "M1U1I0E0": ActionAssets(
                "M1U1I0E0", Path("environment"), (self.environment,), None, ()),
            "M1U0I1E0": ActionAssets(
                "M1U0I1E0", Path("social"), (self.social,), None, ()),
        }
        environment = np.zeros((3, 7), dtype=np.float64)
        environment[:, 2] = np.radians([0.25, -40.0, 20.0])
        social = np.zeros((3, 7), dtype=np.float64)
        social[:, 2] = np.radians([0.25, 10.0, -10.0])
        self.motions = {
            self.environment: {"targets": environment, "fps": 10.0, "duration": 0.3},
            self.social: {"targets": social, "fps": 10.0, "duration": 0.3},
        }

    def motion(self, path):
        return self.motions[path]

    def variant_motion(self, code, variant):
        return None, None


def player(library, seed=7, scale=1.15):
    return MotionPlayer(
        library,
        blend_seconds=0.0,
        environment_motion_variation_enabled=True,
        environment_yaw_scale_min=scale,
        environment_yaw_scale_max=scale,
        environment_yaw_limit_degrees=30.0,
        random_seed=seed,
    )


def test_environment_motion_configuration_and_scope():
    output = load_config(CONFIG)["output"]
    assert output["environment_motion_variation_enabled"] is True
    assert output["environment_yaw_scale_min"] == 0.85
    assert output["environment_yaw_scale_max"] == 1.15
    assert output["environment_yaw_limit_degrees"] == 30.0
    assert ENVIRONMENT_MOTION_VARIATION_CODES == {
        "M1U0I0E0", "M1U0I0E1", "M1U1I0E0", "M1U1I0E1",
        "M2U1I0E0", "M2U1I0E1",
    }


def test_variation_changes_only_yaw_and_respects_limit():
    library = FakeLibrary()
    motion_player = player(library)
    motion_player.request("M1U1I0E0", 0.0)
    sample = motion_player.sample(0.1)
    canonical = library.motion(library.environment)["targets"][1]

    assert sample["environment_motion"]["active"] is True
    assert math.isclose(abs(math.degrees(sample["joints"][2])), 30.0)
    np.testing.assert_allclose(sample["joints"][:2], canonical[:2])
    np.testing.assert_allclose(sample["joints"][3:], canonical[3:])
    assert JOINT_LIMITS[2, 0] <= sample["joints"][2] <= JOINT_LIMITS[2, 1]


def test_reentry_alternates_direction_and_social_action_is_unchanged():
    library = FakeLibrary()
    motion_player = player(library, scale=1.0)
    motion_player.request("M1U1I0E0", 0.0)
    first = motion_player.sample(0.1)["environment_motion"]
    motion_player.request("M1U0I1E0", 0.2)
    social = motion_player.sample(0.2)
    motion_player.request("M1U1I0E0", 0.3)
    second = motion_player.sample(0.4)["environment_motion"]

    assert social["environment_motion"]["active"] is False
    np.testing.assert_allclose(
        social["joints"], library.motion(library.social)["targets"][0])
    assert second["instance_id"] != first["instance_id"]
    assert second["direction_multiplier"] == -first["direction_multiplier"]


def test_all_real_environment_actions_preserve_non_yaw_joints():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    neutral_yaw = math.radians(0.25)
    for code in ENVIRONMENT_MOTION_VARIATION_CODES:
        motion = library.motion(library.actions[code].motions[0])
        targets = motion["targets"]
        frame = int(np.argmax(np.abs(targets[:, 2] - neutral_yaw)))
        motion_player = player(library, seed=19)
        motion_player.request(code, 0.0)
        sample = motion_player.sample(frame / motion["fps"])
        canonical = targets[sample["frame"]]

        assert sample["environment_motion"]["active"] is True, code
        assert motion["clipped_frames"] == 0, code
        np.testing.assert_allclose(sample["joints"][:2], canonical[:2], err_msg=code)
        np.testing.assert_allclose(sample["joints"][3:], canonical[3:], err_msg=code)
