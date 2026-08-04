from __future__ import annotations

import inspect
import math
from pathlib import Path

import numpy as np

from bangboo_agent.face_attention import EyeGazeController, FaceAttentionController
from bangboo_agent.motion import (
    ActionAssets,
    ActionLibrary,
    ENVIRONMENT_MOTION_VARIATION_CODES,
    JOINT_LIMITS,
    MotionPlayer,
)
from bangboo_agent.config import load_config
from bangboo_agent import output_service


CONFIG = Path(__file__).parents[1] / "config" / "agent.toml"


class FakeLibrary:
    def __init__(self):
        self.once_path = Path("environment-once.bvh")
        self.entry_path = Path("environment-entry.bvh")
        self.loop_path = Path("environment-loop.bvh")
        self.exit_path = Path("environment-exit.bvh")
        self.neutral_path = Path("social-action.bvh")
        self.actions = {
            "M1U1I0E0": ActionAssets(
                "M1U1I0E0", Path("environment-once"),
                (self.once_path,), None, (),
            ),
            "M1U1I0E1": ActionAssets(
                "M1U1I0E1", Path("environment-segmented"),
                (self.entry_path, self.loop_path, self.exit_path), None, (),
            ),
            "M1U0I1E0": ActionAssets(
                "M1U0I1E0", Path("social-action"),
                (self.neutral_path,), None, (),
            ),
        }
        once = np.zeros((3, 7), dtype=np.float64)
        once[:, 2] = np.radians([0.25, -40.0, 20.0])
        entry = np.zeros((2, 7), dtype=np.float64)
        entry[:, 2] = np.radians([0.25, -20.0])
        loop = np.zeros((2, 7), dtype=np.float64)
        loop[:, 2] = math.radians(-20.0)
        exit_targets = np.zeros((2, 7), dtype=np.float64)
        exit_targets[:, 2] = np.radians([-20.0, 0.25])
        social = np.zeros((3, 7), dtype=np.float64)
        social[:, 2] = np.radians([0.25, 10.0, -10.0])
        self._motions = {
            self.once_path: {"targets": once, "fps": 10.0, "duration": 0.3},
            self.entry_path: {"targets": entry, "fps": 10.0, "duration": 0.2},
            self.loop_path: {"targets": loop, "fps": 10.0, "duration": 0.2},
            self.exit_path: {
                "targets": exit_targets, "fps": 10.0, "duration": 0.2,
            },
            self.neutral_path: {"targets": social, "fps": 10.0, "duration": 0.3},
        }

    def motion(self, path: Path) -> dict:
        return self._motions[path]

    def variant_motion(self, code: str, variant: str | None):
        return None, None


def _player(
    library: FakeLibrary,
    *,
    seed: int = 7,
    scale_min: float = 0.85,
    scale_max: float = 1.15,
) -> MotionPlayer:
    return MotionPlayer(
        library,
        blend_seconds=0.0,
        environment_motion_variation_enabled=True,
        environment_yaw_scale_min=scale_min,
        environment_yaw_scale_max=scale_max,
        environment_yaw_limit_degrees=30.0,
        random_seed=seed,
    )


def test_environment_motion_scope_contains_only_the_five_confirmed_actions():
    assert ENVIRONMENT_MOTION_VARIATION_CODES == {
        "M1U0I0E0",
        "M1U0I0E1",
        "M1U1I0E0",
        "M1U1I0E1",
        "M2U1I0E1",
    }


def test_runtime_enables_the_confirmed_variation_range_and_snapshot_diagnostics():
    output = load_config(CONFIG)["output"]
    assert output["environment_motion_variation_enabled"] is True
    assert output["environment_yaw_scale_min"] == 0.85
    assert output["environment_yaw_scale_max"] == 1.15
    assert output["environment_yaw_limit_degrees"] == 30.0

    source = inspect.getsource(output_service.output_worker)
    assert '"environment_motion": sample["environment_motion"]' in source


def test_one_instance_mirrors_and_scales_only_yaw_with_a_thirty_degree_cap():
    library = FakeLibrary()
    player = _player(library, scale_min=1.15, scale_max=1.15)
    player.request("M1U1I0E0", 0.0)

    sample = player.sample(0.1)
    variation = sample["environment_motion"]
    canonical = library.motion(library.once_path)["targets"][1]

    assert variation["active"] is True
    assert variation["direction_multiplier"] in {-1, 1}
    assert variation["yaw_scale"] == 1.15
    assert variation["yaw_limit_degrees"] == 30.0
    assert math.isclose(abs(math.degrees(sample["joints"][2])), 30.0)
    np.testing.assert_allclose(sample["joints"][:2], canonical[:2])
    np.testing.assert_allclose(sample["joints"][3:], canonical[3:])
    assert JOINT_LIMITS[2, 0] <= sample["joints"][2] <= JOINT_LIMITS[2, 1]


def test_same_instance_keeps_one_profile_across_frames_loop_and_exit():
    library = FakeLibrary()
    player = _player(library)
    player.request("M1U1I0E1", 0.0)

    entry = player.sample(0.1)["environment_motion"]
    player.request("M1U1I0E1", 0.15)
    loop = player.sample(0.25)
    assert loop["phase"] == "loop"
    assert loop["environment_motion"] == entry

    player.request("M1U0I1E0", 0.3)
    exiting = player.sample(0.3)
    assert exiting["phase"] == "exit"
    assert exiting["environment_motion"] == entry


def test_reentering_the_same_action_forces_the_starting_side_to_change():
    library = FakeLibrary()
    player = _player(library)
    player.request("M1U1I0E0", 0.0)
    first = player.sample(0.1)["environment_motion"]

    player.request("M1U0I1E0", 0.2)
    player.sample(0.2)
    player.request("M1U1I0E0", 0.3)
    second = player.sample(0.4)["environment_motion"]

    assert second["instance_id"] != first["instance_id"]
    assert second["direction_multiplier"] == -first["direction_multiplier"]
    assert 0.85 <= first["yaw_scale"] <= 1.15
    assert 0.85 <= second["yaw_scale"] <= 1.15


def test_non_environment_action_keeps_the_canonical_motion():
    library = FakeLibrary()
    player = _player(library)
    player.request("M1U0I1E0", 0.0)
    sample = player.sample(0.1)

    assert sample["environment_motion"]["active"] is False
    np.testing.assert_allclose(
        sample["joints"], library.motion(library.neutral_path)["targets"][1]
    )


def test_fixed_seed_reproduces_the_first_instance_profile():
    library = FakeLibrary()
    first = _player(library, seed=41)
    second = _player(library, seed=41)
    first.request("M1U1I0E0", 0.0)
    second.request("M1U1I0E0", 0.0)

    assert (
        first.sample(0.0)["environment_motion"]
        == second.sample(0.0)["environment_motion"]
    )


def test_all_five_real_actions_vary_the_parsed_yaw_without_changing_other_joints():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    neutral_yaw = math.radians(0.25)

    for code in ENVIRONMENT_MOTION_VARIATION_CODES:
        assets = library.actions[code]
        motion = library.motion(assets.motions[0])
        canonical_targets = motion["targets"]
        frame = int(np.argmax(np.abs(canonical_targets[:, 2] - neutral_yaw)))
        player = MotionPlayer(
            library,
            blend_seconds=0.0,
            environment_motion_variation_enabled=True,
            environment_yaw_scale_min=1.15,
            environment_yaw_scale_max=1.15,
            environment_yaw_limit_degrees=30.0,
            random_seed=19,
        )
        player.request(code, 0.0)
        sample = player.sample(frame / motion["fps"])
        canonical = canonical_targets[sample["frame"]]
        variation = sample["environment_motion"]
        expected_yaw = neutral_yaw + (
            variation["direction_multiplier"]
            * variation["yaw_scale"]
            * (canonical[2] - neutral_yaw)
        )
        expected_yaw = float(
            np.clip(expected_yaw, math.radians(-30.0), math.radians(30.0))
        )

        assert variation["active"] is True, code
        assert motion["clipped_frames"] == 0, code
        assert math.isclose(sample["joints"][2], expected_yaw), code
        np.testing.assert_allclose(sample["joints"][:2], canonical[:2], err_msg=code)
        np.testing.assert_allclose(sample["joints"][3:], canonical[3:], err_msg=code)


def test_angry_response_keeps_its_canonical_yaw():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    motion = library.motion(library.actions["M2U1I0E0"].motions[0])
    canonical_targets = motion["targets"]
    frame = int(np.argmax(np.abs(canonical_targets[:, 2])))
    player = MotionPlayer(
        library,
        blend_seconds=0.0,
        environment_motion_variation_enabled=True,
        environment_yaw_scale_min=1.15,
        environment_yaw_scale_max=1.15,
        environment_yaw_limit_degrees=30.0,
        random_seed=19,
    )
    player.request("M2U1I0E0", 0.0)
    sample = player.sample(frame / motion["fps"])

    assert sample["environment_motion"]["active"] is False
    np.testing.assert_allclose(
        sample["joints"], canonical_targets[sample["frame"]]
    )


def test_cautious_face_and_eye_tracking_override_the_random_environment_pose():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    motion = library.motion(library.actions["M1U1I0E0"].motions[0])
    player = MotionPlayer(
        library,
        blend_seconds=0.0,
        environment_motion_variation_enabled=True,
        environment_yaw_scale_min=1.15,
        environment_yaw_scale_max=1.15,
        environment_yaw_limit_degrees=30.0,
        random_seed=23,
    )
    player.request("M1U1I0E0", 0.0)
    sample = player.sample(70 / motion["fps"])
    controller = FaceAttentionController(
        {
            "enabled": True,
            "target_filter_seconds": 0.0,
            "acquire_seconds": 0.0,
            "lost_hold_seconds": 0.2,
            "return_seconds": 0.0,
            "weight_smooth_seconds": 0.0,
            "max_pitch_degrees": 22.0,
            "max_yaw_degrees": 25.0,
            "gaze_smoothing_seconds": 0.0,
        },
        random_seed=7,
    )
    controller.update_from_perception(
        {
            "sequence": 1,
            "monotonic_at": 1.0,
            "lines": {
                "B": {
                    "available": True,
                    "stale": False,
                    "age_seconds": 0.0,
                    "data": {
                        "primary_user_track_id": "user_1",
                        "face_target_screen": {
                            "azimuth_degrees": 20.0,
                            "elevation_degrees": 0.0,
                        },
                    },
                }
            },
        },
        1.0,
    )

    attended, state = controller.apply(sample["joints"], sample, 1.0)
    gaze = EyeGazeController(
        {
            "enabled": True,
            "gaze_enabled": True,
            "max_yaw_degrees": 25.0,
            "max_pitch_degrees": 22.0,
            "gaze_smoothing_seconds": 0.0,
        }
    ).update(state, sample, now=1.0)
    face_yaw = math.radians(20.0)

    assert sample["environment_motion"]["active"] is True
    assert state["policy_mode"] == "cautious_lock"
    assert state["active"] is True
    assert abs(attended[2] - face_yaw) < abs(sample["joints"][2] - face_yaw)
    assert gaze["source"] == "face"
