from __future__ import annotations

from pathlib import Path
import threading
import time

import numpy as np

from bangboo_agent.motion import (
    ActionAssets,
    MotionPlayer,
    _seamless_loop_targets,
    _stationary_profile,
)
from bangboo_agent.output_service import _ActionLibraryPreheater


class FakeLibrary:
    def __init__(self):
        self._catalog = None
        self.idle_path = Path("idle-loop.bvh")
        self.action_path = Path("action.bvh")
        self.m1_loop_path = Path("m1-loop.bvh")
        self.moving_path = Path("moving.bvh")
        self.actions = {
            "M4U0I0E1": ActionAssets(
                "M4U0I0E1", Path("idle"), (Path("idle-entry.bvh"), self.idle_path), None, ()),
            "M1U0I0E0": ActionAssets(
                "M1U0I0E0", Path("action"), (self.action_path,), None, ()),
            "M1U0I0E1": ActionAssets(
                "M1U0I0E1", Path("missing-action"), (), None, ()),
            "M1U0I1E0": ActionAssets(
                "M1U0I1E0", Path("looping-action"),
                (Path("m1-entry.bvh"), self.m1_loop_path), None, ()),
            "M2U0I0E0": ActionAssets(
                "M2U0I0E0", Path("moving"), (self.moving_path,), None, ()),
        }
        idle = np.full((12, 7), 0.2, dtype=np.float64)
        stationary = np.full((20, 7), 0.6, dtype=np.float64)
        moving = np.arange(20, dtype=np.float64)[:, None] * np.ones((1, 7)) * 0.02
        self._motions = {
            Path("idle-entry.bvh"): {"targets": idle, "fps": 10.0, "duration": 1.2},
            self.idle_path: {"targets": idle, "fps": 10.0, "duration": 1.2},
            self.action_path: {"targets": stationary, "fps": 10.0, "duration": 2.0},
            Path("m1-entry.bvh"): {"targets": stationary[:5], "fps": 10.0, "duration": 0.5},
            self.m1_loop_path: {"targets": moving[:6], "fps": 10.0, "duration": 0.6},
            self.moving_path: {"targets": moving, "fps": 10.0, "duration": 2.0},
        }

    def motion(self, path: Path) -> dict:
        return self._motions[path]

    def variant_motion(self, code: str, variant: str | None):
        return None, None

    def catalog_source_ids(self, code: str | None = None):
        return ()


def _player(library: FakeLibrary) -> MotionPlayer:
    return MotionPlayer(
        library, blend_seconds=0.0, idle_overlay_enabled=True,
        idle_mix_ratio=0.5, stationary_speed_threshold_degrees=5.0,
        stationary_exit_speed_threshold_degrees=8.0,
        stationary_min_seconds=0.5, stationary_blend_seconds=0.2,
        idle_loop_seam_seconds=0.2,
    )


def test_player_initialization_only_loads_the_idle_loop_profile_source():
    library = FakeLibrary()
    calls = []
    original_motion = library.motion

    def recorded_motion(path: Path) -> dict:
        calls.append(path)
        return original_motion(path)

    library.motion = recorded_motion
    player = _player(library)

    assert calls == [library.idle_path]
    player.idle_overlay.preload_action("M1U0I0E0")
    assert calls == [library.idle_path, library.action_path]


def test_background_preheater_prioritizes_requests_and_completes_all_actions():
    library = FakeLibrary()
    player = _player(library)
    calls = []
    statistics = []
    original_motion = library.motion

    def recorded_motion(path: Path) -> dict:
        calls.append(path)
        return original_motion(path)

    library.motion = recorded_motion
    preheater = _ActionLibraryPreheater(
        library,
        player,
        threading.Event(),
        on_complete=statistics.append,
        initial_delay_seconds=0.0,
    )
    preheater.prioritize("M2U0I0E0")
    preheater.start()
    deadline = time.monotonic() + 1.0
    while preheater.snapshot()["status"] != "complete" and time.monotonic() < deadline:
        time.sleep(0.001)
    snapshot = preheater.snapshot()
    preheater.close()

    assert calls[0] == library.moving_path
    assert snapshot["status"] == "complete"
    assert snapshot["ready_actions"] == snapshot["total_actions"]
    assert snapshot["errors"] == {}
    assert statistics


def test_stationary_profile_requires_half_second_and_caps_weight_at_half():
    short = np.zeros((5, 7), dtype=np.float64)
    weights, _ = _stationary_profile(short, 10.0, False, 5.0, 8.0, 0.5, 0.2, 0.5)
    assert not np.any(weights)

    long = np.zeros((20, 7), dtype=np.float64)
    weights, _ = _stationary_profile(long, 10.0, False, 5.0, 8.0, 0.5, 0.2, 0.5)
    assert np.max(weights) == 0.5
    assert weights[0] == weights[-1] == 0.0


def test_stationary_action_mixes_equally_with_continuous_idle():
    library = FakeLibrary()
    player = _player(library)
    player.request("M1U0I0E0", 0.0)
    sample = player.sample(1.0)
    np.testing.assert_allclose(sample["joints"], np.full(7, 0.4))
    assert sample["idle_overlay_active"] is True
    assert sample["idle_mix_weight"] == 0.5


def test_idle_dm_scale_affects_only_direct_idle_and_keeps_ears_unchanged():
    library = FakeLibrary()
    kwargs = {
        "blend_seconds": 0.0,
        "idle_overlay_enabled": True,
        "idle_mix_ratio": 0.5,
        "stationary_speed_threshold_degrees": 5.0,
        "stationary_exit_speed_threshold_degrees": 8.0,
        "stationary_min_seconds": 0.5,
        "stationary_blend_seconds": 0.2,
        "idle_loop_seam_seconds": 0.2,
        "idle_dm_motion_amplitude_scale": {
            "pitch": 1.3,
            "roll": 1.4,
            "yaw": 1.5,
        },
    }
    direct_player = MotionPlayer(library, **kwargs)
    direct_player.request("M4U0I0E1", 0.0)

    direct = direct_player.sample(0.1)

    np.testing.assert_allclose(direct["joints"][:3], [0.26, 0.28, 0.30])
    np.testing.assert_allclose(direct["joints"][3:], np.full(4, 0.2))

    overlay_player = MotionPlayer(library, **kwargs)
    overlay_player.request("M1U0I0E0", 0.0)

    overlaid = overlay_player.sample(1.0)

    assert overlaid["idle_overlay_active"] is True
    np.testing.assert_allclose(overlaid["joints"], np.full(7, 0.4))


def test_moving_and_safety_outputs_bypass_idle_overlay():
    library = FakeLibrary()
    player = _player(library)
    player.request("M2U0I0E0", 0.0)
    moving = player.sample(1.0)
    assert moving["idle_overlay_active"] is False
    assert moving["idle_mix_weight"] == 0.0

    player.request("SAFETY_OVERRIDE", 1.1)
    safe = player.sample(1.2)
    np.testing.assert_array_equal(safe["joints"], np.zeros(7))
    assert safe["idle_overlay_active"] is False


def test_finished_non_looping_action_blends_idle_during_terminal_hold():
    library = FakeLibrary()
    player = _player(library)
    player.request("M2U0I0E0", 0.0)

    before_threshold = player.sample(2.3)
    assert before_threshold["terminal_hold_seconds"] < 0.5
    assert before_threshold["idle_overlay_active"] is False

    held = player.sample(2.7)
    assert held["terminal_hold_active"] is True
    assert held["idle_mix_weight"] == 0.5
    np.testing.assert_allclose(held["joints"], np.full(7, 0.29))


def test_finished_m1_action_holds_last_frame_and_blends_idle_without_changing_action():
    library = FakeLibrary()
    player = _player(library)
    player.request("M1U0I0E0", 0.0)

    held = player.sample(2.7)
    assert held["code"] == "M1U0I0E0"
    assert held["phase"] == "once"
    assert held["frame"] == 19
    assert held["terminal_hold_active"] is True
    assert held["idle_mix_weight"] == 0.5
    np.testing.assert_allclose(held["joints"], np.full(7, 0.4))

    player.request("M1U0I0E0", 2.8)
    assert player.sample(3.0)["code"] == "M1U0I0E0"


def test_m1_with_loop_segment_repeats_that_segment_without_changing_action():
    library = FakeLibrary()
    player = _player(library)
    player.request("M1U0I1E0", 0.0)

    first_loop = player.sample(0.6)
    later_loop = player.sample(2.0)
    assert first_loop["code"] == later_loop["code"] == "M1U0I1E0"
    assert first_loop["phase"] == later_loop["phase"] == "loop"
    assert 0 <= later_loop["frame"] < 6


def test_missing_m1_motion_remains_unavailable_without_switching_to_idle():
    library = FakeLibrary()
    player = _player(library)
    player.request("M1U0I0E1", 0.0)

    missing = player.sample(0.0)
    assert missing["code"] == "M1U0I0E1"
    assert missing["phase"] == "unavailable"


def test_idle_loop_crossfade_closes_the_seam():
    targets = np.zeros((12, 7), dtype=np.float64)
    targets[-1] = 1.0
    result = _seamless_loop_targets(targets, 10.0, 0.2)
    np.testing.assert_array_equal(result[-1], result[0])
    np.testing.assert_array_equal(targets[-1], np.ones(7))
