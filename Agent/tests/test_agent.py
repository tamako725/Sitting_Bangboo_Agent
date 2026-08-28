from __future__ import annotations

import inspect
import math
from pathlib import Path
from http.server import ThreadingHTTPServer
from copy import deepcopy
import json
import threading
import time
from urllib.request import urlopen

import numpy as np
import pytest

from bangboo_agent.config import load_config, with_runtime_overrides
from bangboo_agent.adapters.physical import simulation_payload_to_state
from bangboo_agent.api import StateApiHandler
from bangboo_agent.adapters.audio import AdaptiveAudioFeatures
from bangboo_agent.asr import (UtteranceSegmenter, classify_intent, detect_keyword,
                               extract_emotion)
from bangboo_agent.decision import RuleEngine
from bangboo_agent.legacy_decision import action_code_to_audio_id
from bangboo_agent.motion import (ActionLibrary, JOINT_LIMITS,
                                  LOTTIE_FRAME_REPLACEMENTS, MotionPlayer,
                                  _safe_lottie_frame, display_frame, load_bvh,
                                  validate_expression_mapping,
                                  validate_lottie_animation, validate_lottie_catalog)
from bangboo_agent.output_service import (ActionAudioTrigger, EarSendIntervalMonitor,
                                          EarFinalContinuityGuard,
                                          EarTrajectoryLowPass, action_frame,
                                          ear_payload, ear_stream_payload,
                                          display_command, display_snapshot,
                                          gaze_command, load_audio_timing,
                                          physical_targets)


CONFIG = Path(__file__).parents[1] / "config" / "agent.toml"


def _snapshot(*, vision=None, audio=None, physical=None, sequence=1):
    def line(data):
        return {"available": True, "stale": False, "age_seconds": 0.0, "data": data or {}}
    return {"sequence": sequence, "lines": {
        "B": line(vision), "C": line(audio), "D": line(physical),
    }}


def test_user_library_is_enabled_by_default():
    config = load_config(CONFIG)
    assert config["user_library"]["enabled"] is True
    assert config["user_library"]["store_photos"] is False


def test_paths_resolve_outside_agent_but_action_library_is_not_copied():
    config = load_config(CONFIG)
    assert Path(config["paths"]["action_library"]).name == "动作集"
    assert Path(config["paths"]["runtime"]).parent.name == "Agent"
    assert not any(Path(config["agent_root"]).rglob("*.bvh"))


def test_realtime_scheduling_is_enabled_only_for_hardware():
    config = load_config(CONFIG)
    assert config["realtime"] == {
        "enabled": False,
        "strict": True,
        "ear_output_cpu": 2,
        "ear_output_policy": "rr",
        "ear_output_priority": 40,
        "physical_output_cpu": 2,
        "physical_output_policy": "rr",
        "physical_output_priority": 35,
        "preheat_cpu": 3,
        "preheat_nice": 10,
    }
    hardware = with_runtime_overrides(config, enable_hardware=True)
    assert hardware["realtime"]["enabled"] is True


def test_all_bvh_and_expression_assets_are_valid():
    config = load_config(CONFIG)
    library = ActionLibrary(config["paths"]["action_library"])
    assert len(library.actions) == 32
    assert sum(len(item.motions) for item in library.actions.values()) == 62
    assert library.catalog_errors == []
    assert library.catalog_source_ids() == (
        "aggrieved", "dizzy", "excited", "happy", "normal", "serious", "sleepy",
    )
    assert {
        code for code, assets in library.actions.items() if assets.emote_lottie
    } == {
        "M1U0I1E0", "M1U0I1E1", "M2U0I1E0", "M2U1I1E0",
        "M2U1I1E1", "M3U1I1E0", "M3U1I1E1", "M4U0I0E0",
        "M4U0I0E1", "M4U0I1E0",
    }
    for assets in library.actions.values():
        for path in assets.motions:
            motion = library.motion(path)
            assert motion["targets"].shape[1] == 7
            assert np.isfinite(motion["targets"]).all()
            assert np.all(motion["targets"] >= JOINT_LIMITS[:, 0])
            assert np.all(motion["targets"] <= JOINT_LIMITS[:, 1])
            if assets.code in {
                "M1U0I0E1",
                "M1U1I0E0",
                "M1U1I0E1",
                "M1U1I1E0",
                "M1U1I1E1",
            }:
                assert motion["clipped_frames"] == 0
        if assets.emote_mapping:
            assert validate_expression_mapping(assets, library.mapping(assets.emote_mapping)) == []
        if assets.emote_lottie:
            animation = json.loads(assets.emote_lottie.read_text(encoding="utf-8"))
            assert validate_lottie_animation(animation) == []
            assert library.lottie(assets.emote_lottie)["frame_count"] > 0


def test_decision_audio_ids_match_action_music_assets():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    for code, assets in library.actions.items():
        expected = int(assets.music[0].stem) if assets.music else None
        assert action_code_to_audio_id(code) == expected


def test_agent_loads_the_web_reviewers_audio_timing_as_its_single_source():
    action_root = load_config(CONFIG)["paths"]["action_library"]
    rules = load_audio_timing(action_root)
    assert len(rules) == 26
    assert rules["M2U0I1E1"] == {
        "enabled": True, "start_frame": 20, "timing_specified": True,
    }
    assert rules["M3U0I1E1"]["start_frame"] == 103
    assert rules["M4U0I0E0"] == {
        "enabled": True,
        "start_frame": 287,
        "timing_specified": True,
        "trigger_action": "M4U0I1E0",
    }
    assert rules["M4U0I1E0"]["start_frame"] == 287
    assert rules["M2U1I1E0"]["enabled"] is False
    assert rules["M2U1I0E0"] == {
        "enabled": True, "start_frame": 0, "timing_specified": True,
    }
    assert rules["M1U1I1E1"] == {
        "enabled": False, "start_frame": 0, "timing_specified": False,
    }
    assert "M3U1I1E1" not in rules


def test_agent_audio_trigger_uses_global_action_frames_and_fires_once():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    assets = library.actions["M4U0I1E0"]
    loop_path = next(path for path in assets.motions if "110~287" in path.name)
    exit_path = next(path for path in assets.motions if "287~354" in path.name)
    trigger = ActionAudioTrigger(load_audio_timing(library.root))

    waiting = {
        "code": assets.code, "variant": None, "frame": 176,
        "motion_path": str(loop_path),
    }
    assert action_frame(waiting) == 286
    command, state = trigger.update(waiting, assets.music[0])
    assert command == "stop"
    assert state == {
        "status": "waiting", "action_frame": 286, "start_frame": 287,
        "timing_specified": True, "document_enabled": True, "triggered": False,
    }

    due = {**waiting, "frame": 0, "motion_path": str(exit_path)}
    assert action_frame(due) == 287
    command, state = trigger.update(due, assets.music[0])
    assert command == f"play {assets.music[0]}"
    assert state["status"] == "triggered"
    assert state["triggered"] is True
    assert trigger.update({**due, "frame": 1}, assets.music[0])[0] is None


def test_agent_audio_trigger_keeps_undocumented_audio_immediate_and_disabled_rules_silent():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    trigger = ActionAudioTrigger(load_audio_timing(library.root))
    undocumented = library.actions["M3U1I1E1"]
    sample = {
        "code": undocumented.code, "variant": None, "frame": 0, "motion_path": None,
    }
    command, state = trigger.update(sample, undocumented.music[0])
    assert command == f"play {undocumented.music[0]}"
    assert state["start_frame"] == 0
    assert state["timing_specified"] is False

    silent = {**sample, "code": "M2U1I1E0"}
    command, state = trigger.update(silent, Path("must-not-play.mp3"))
    assert command == "stop"
    assert state["status"] == "silent"

    command, state = trigger.update(
        {**sample, "code": "COMMAND_STOP"}, None)
    assert command == "stop"
    assert state["status"] == "silent"


def test_angry_m2_audio_starts_with_the_thumbs_down_action():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    assets = library.actions["M2U1I0E0"]
    assert [path.name for path in assets.music] == ["11.mp3"]
    assert action_code_to_audio_id(assets.code) == 11

    trigger = ActionAudioTrigger(load_audio_timing(library.root))
    sample = {
        "code": assets.code,
        "variant": None,
        "frame": 0,
        "motion_path": str(assets.motions[0]),
    }
    command, state = trigger.update(sample, assets.music[0], now=100.0)

    assert command == f"play {assets.music[0]}"
    assert state["status"] == "triggered"
    assert state["start_frame"] == 0
    assert state["triggered"] is True
    assert state["document_enabled"] is True


def test_agent_audio_trigger_cools_down_each_audio_for_five_seconds_without_delayed_replay():
    trigger = ActionAudioTrigger({})
    first_audio = Path("voice-a.mp3")
    second_audio = Path("voice-b.mp3")

    first = {"code": "M1U0I0E0", "variant": None, "frame": 0, "motion_path": None}
    command, state = trigger.update(first, first_audio, now=100.0)
    assert command == f"play {first_audio}"
    assert state["status"] == "triggered"

    repeated = {**first, "code": "M1U0I0E1"}
    command, state = trigger.update(repeated, first_audio, now=101.0)
    assert command is None
    assert state["status"] == "cooldown"
    assert state["triggered"] is False

    different = {**first, "code": "M1U0I1E0"}
    command, state = trigger.update(different, second_audio, now=102.0)
    assert command == f"play {second_audio}"
    assert state["status"] == "triggered"

    after_cooldown = {**first, "code": "M1U0I1E1"}
    command, state = trigger.update(after_cooldown, first_audio, now=105.0)
    assert command == f"play {first_audio}"
    assert state["status"] == "triggered"

    # A suppressed trigger is dropped, rather than replayed late when its
    # cooldown expires while the same action remains active.
    drop_trigger = ActionAudioTrigger({})
    assert drop_trigger.update(first, first_audio, now=200.0)[0] == f"play {first_audio}"
    assert drop_trigger.update(repeated, first_audio, now=201.0)[0] is None
    assert drop_trigger.update(repeated, first_audio, now=206.0)[0] is None


def test_bvh_ear_roll_is_reversed_from_bone_local_x(tmp_path):
    fixture = tmp_path / "ear-roll.bvh"
    fixture.write_text("""HIERARCHY
ROOT Root
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Bone.002
  {
    OFFSET 0 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site { OFFSET 0 0 0 }
  }
  JOINT Bone.003
  {
    OFFSET 0 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site { OFFSET 0 0 0 }
  }
}
MOTION
Frames: 2
Frame Time: 0.1
0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 10 0 0 -10 0
""", encoding="utf-8")
    targets = load_bvh(fixture)["targets"][1]
    assert targets[4] < 0
    assert targets[6] > 0


def test_expression_timeline_returns_real_file_for_sleep():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    player = MotionPlayer(library, blend_seconds=0.0)
    player.request("M4U0I0E0", 10.0)
    sample = player.sample(10.2)
    display = display_frame(library, sample)
    assert display is not None and display["type"] == "lottie"
    assert display["path"].is_file()
    assert display["path"] == library.actions["M4U0I0E0"].emote_lottie.resolve()
    assert display["sync_mode"] == "phase_source_time"
    assert display["effective_fps"] == display["source_fps"] == 25.0
    assert display["action_frame"] == display["motion_start_frame"] + display["motion_frame"]


def test_half_awake_to_sleep_enters_the_nearest_sleep_loop_frame_directly():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    player = MotionPlayer(library, blend_seconds=0.0)
    player.request("M4U0I1E0", 0.0)
    before = player.sample(6.0)
    before_pose = before["joints"].copy()

    sleep_assets = library.actions["M4U0I0E0"]
    loop_index = next(
        index for index, phase in enumerate(sleep_assets.phases) if phase == "loop")
    loop_path = sleep_assets.motions[loop_index]
    loop_targets = library.motion(loop_path)["targets"]
    expected_frame = int(np.argmin(np.sum((loop_targets - before_pose[None, :]) ** 2, axis=1)))

    player.request("M4U0I0E0", 6.0)
    after = player.sample(6.0)
    assert after["code"] == "M4U0I0E0"
    assert after["phase"] == "loop"
    assert after["motion_path"] == str(loop_path)
    assert after["frame"] == expected_frame
    assert player.pending is None
    np.testing.assert_allclose(after["joints"], loop_targets[expected_frame])


def test_sleep_wake_starts_directly_at_the_half_awake_exit_clip():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    player = MotionPlayer(library, blend_seconds=0.0)
    player.request("M4U0I0E0", 0.0)
    player.sample(6.0)

    half_awake_assets = library.actions["M4U0I1E0"]
    exit_index = next(
        index for index, phase in enumerate(half_awake_assets.phases) if phase == "exit")
    exit_path = half_awake_assets.motions[exit_index]
    exit_motion = library.motion(exit_path)

    player.request("M4U0I1E0", 6.0)
    first = player.sample(6.0)
    assert first["code"] == "M4U0I1E0"
    assert first["audio_code"] == "M4U0I0E0"
    assert first["phase"] == "exit"
    assert first["motion_path"] == str(exit_path)
    assert first["frame"] == 0
    assert action_frame(first) == 287
    first_display = display_frame(library, first)
    assert first_display["path"] == half_awake_assets.emote_lottie.resolve()
    assert first_display["motion_start_frame"] == 287
    assert first_display["action_frame"] == first_display["frame"] == 287

    trigger = ActionAudioTrigger(load_audio_timing(library.root))
    sleep_audio = library.actions["M4U0I0E0"].music[0]
    command, state = trigger.update(first, sleep_audio)
    assert command == f"play {sleep_audio}"
    assert state["start_frame"] == 287
    assert state["triggered"] is True

    held = player.sample(6.0 + exit_motion["duration"] + 0.1)
    assert held["phase"] == "exit"
    assert held["motion_path"] == str(exit_path)
    assert held["frame"] == len(exit_motion["targets"]) - 1


def test_shared_lottie_catalog_maps_single_alias_and_source_time():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    assets = library.actions["M2U0I0E0"]
    motion = library.motion(assets.motions[0])

    display = display_frame(library, {
        "code": assets.code,
        "phase": "once",
        "frame": 24,
        "frame_count": len(motion["targets"]),
        "fps": motion["fps"],
        "motion_path": str(assets.motions[0]),
    })

    assert display is not None
    assert display["type"] == "lottie"
    assert display["source"] == "normal"
    assert display["clip"] == "cycle"
    assert display["playback"] == "source_time"
    assert display["frame"] == 25
    assert display_command(display) == f"lottie {display['path']} 25"
    assert library._mapping_cache == {}


def test_new_m1_motion_assets_are_scanned_in_playback_order():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    expected = {
        "M1U0I0E1": (("once",), (251,), ("主动发现感",)),
        "M1U1I0E0": (("once",), (251,), ("谨慎环境确认",)),
        "M1U1I0E1": (
            ("entry", "loop", "exit"), (63, 33, 26),
            ("渐入0~62", "循环62~94", "渐出94~119"),
        ),
        "M1U1I1E0": (("once",), (251,), ("害羞偷看",)),
        "M1U1I1E1": (("once",), (401,), ("害羞主动发起",)),
    }

    for code, (phases, frame_counts, name_parts) in expected.items():
        assets = library.actions[code]
        assert assets.phases == phases
        assert assets.emote_catalog is True
        assert all(part in path.name for part, path in zip(name_parts, assets.motions))
        motions = tuple(library.motion(path) for path in assets.motions)
        assert tuple(len(motion["targets"]) for motion in motions) == frame_counts
        assert all(motion["clipped_frames"] == 0 for motion in motions)
        if code in {"M1U0I0E1", "M1U1I0E0", "M1U1I1E0"}:
            assert round(motions[0]["duration"], 2) == 10.46
        if code == "M1U1I1E1":
            assert math.isclose(
                motions[0]["duration"], 16.708467,
                rel_tol=0.0, abs_tol=1e-12,
            )


def test_new_m1_motion_assets_resolve_their_shared_lottie_profiles():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    samples = (
        ("M1U0I0E1", 0, "once", 24, "single", "normal", "cycle", "source_time", 25),
        ("M1U1I0E0", 0, "once", 11, "single", "serious", "enter", "fit", 18),
        ("M1U1I0E1", 0, "entry", 0, "entry", "excited", "enter", "fit", 17),
        ("M1U1I0E1", 1, "loop", 0, "loop", "serious", "active", "source_time", 28),
        ("M1U1I0E1", 2, "exit", 0, "exit", "serious", "exit", "fit", 62),
        ("M1U1I1E0", 0, "once", 24, "single", "normal", "cycle", "source_time", 25),
        ("M1U1I1E1", 0, "once", 24, "single", "normal", "cycle", "source_time", 25),
    )

    for code, motion_index, phase, frame, resolved_phase, source, clip, playback, \
            lottie_frame in samples:
        assets = library.actions[code]
        motion_path = assets.motions[motion_index]
        motion = library.motion(motion_path)
        display = display_frame(library, {
            "code": code,
            "phase": phase,
            "frame": frame,
            "frame_count": len(motion["targets"]),
            "fps": motion["fps"],
            "motion_path": str(motion_path),
        })
        assert display is not None
        assert display["phase"] == resolved_phase
        assert display["source"] == source
        assert display["clip"] == clip
        assert display["playback"] == playback
        assert display["frame"] == lottie_frame


def test_direct_lottie_uses_global_bvh_frames_across_motion_clips():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    assets = library.actions["M2U1I1E0"]
    expected_starts = [0, 113, 173]
    for motion_path, expected_start in zip(assets.motions, expected_starts):
        motion = library.motion(motion_path)
        first = display_frame(library, {
            "code": assets.code,
            "frame": 0,
            "fps": motion["fps"],
            "motion_path": str(motion_path),
        })
        assert first["frame"] == expected_start
        assert first["motion_start_frame"] == expected_start
        assert first["action_frame"] == expected_start

    entry_last = display_frame(library, {
        "code": assets.code, "frame": 113,
        "fps": library.motion(assets.motions[0])["fps"],
        "motion_path": str(assets.motions[0]),
    })
    loop_first = display_frame(library, {
        "code": assets.code, "frame": 0,
        "fps": library.motion(assets.motions[1])["fps"],
        "motion_path": str(assets.motions[1]),
    })
    assert entry_last["frame"] == loop_first["frame"] == 113


def test_direct_lottie_clamps_exclusive_out_point_to_the_final_frame():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    assets = library.actions["M4U0I0E0"]
    exit_path = assets.motions[-1]
    motion = library.motion(exit_path)
    last = display_frame(library, {
        "code": assets.code,
        "frame": len(motion["targets"]) - 1,
        "fps": motion["fps"],
        "motion_path": str(exit_path),
    })
    assert last["action_frame"] == 240
    assert last["frame"] == 239
    assert last["local_frame"] == 239
    assert last["end_behavior"] == "hold_last"


def test_sleep_loop_native_clock_stays_in_complete_sleep_span_until_exit():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    assets = library.actions["M4U0I0E0"]
    loop_path = next(
        path for path, phase in zip(assets.motions, assets.phases)
        if phase == "loop"
    )
    loop_motion = library.motion(loop_path)
    penultimate_loop = display_frame(library, {
        "code": assets.code,
        "phase": "loop",
        "frame": len(loop_motion["targets"]) - 2,
        "frame_count": len(loop_motion["targets"]),
        "fps": loop_motion["fps"],
        "motion_path": str(loop_path),
    })
    last_loop = display_frame(library, {
        "code": assets.code,
        "phase": "loop",
        "frame": len(loop_motion["targets"]) - 1,
        "frame_count": len(loop_motion["targets"]),
        "fps": loop_motion["fps"],
        "motion_path": str(loop_path),
    })

    exit_path = next(
        path for path, phase in zip(assets.motions, assets.phases)
        if phase == "exit"
    )
    exit_motion = library.motion(exit_path)
    first_exit = display_frame(library, {
        "code": assets.code,
        "phase": "exit",
        "frame": 0,
        "frame_count": len(exit_motion["targets"]),
        "fps": exit_motion["fps"],
        "motion_path": str(exit_path),
    })

    assert penultimate_loop["action_frame"] == 207
    assert 22 <= penultimate_loop["frame"] <= 206
    assert last_loop["action_frame"] == 208
    assert 22 <= last_loop["frame"] <= 206
    assert first_exit["action_frame"] == first_exit["frame"] == 208
    assert first_exit["loop_boundary_hold"] is False


def test_direct_lottie_loop_uses_native_clock_from_global_frame_offset():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    assets = library.actions["M4U0I0E1"]
    motion = library.motion(assets.motions[1])
    first = display_frame(library, {
        "code": assets.code, "frame": 0, "fps": motion["fps"],
        "motion_path": str(assets.motions[1]),
    })
    later = display_frame(library, {
        "code": assets.code, "frame": 0, "fps": motion["fps"],
        "phase_elapsed_seconds": 0.04,
        "motion_path": str(assets.motions[1]),
    })
    assert first["frame"] == 5
    assert later["frame"] == 6
    assert later["effective_fps"] == 25.0
    assert later["motion_fps"] == motion["fps"]


def _lottie_keyframe_sample(value, frame: int):
    if isinstance(value, (int, float)):
        return value
    keyframe = next((
        item for item in reversed(value)
        if float(item.get("t", 0)) <= frame
    ), value[0])
    sample = keyframe.get("s", [0])
    return sample


def _lottie_layer_opacity(animation: dict, layer_name: str, frame: int) -> int:
    layer = next(item for item in animation["layers"] if item.get("nm") == layer_name)
    sample = _lottie_keyframe_sample(layer["ks"]["o"]["k"], frame)
    return int(sample[0] if isinstance(sample, list) else sample)


def test_m2_guarded_loop_keeps_serious_eyes_without_expression_blending():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    animation = json.loads(
        library.actions["M2U1I1E0"].emote_lottie.read_text(encoding="utf-8")
    )

    blink_frames = []
    for frame in range(113, 174):
        serious = _lottie_layer_opacity(animation, "认真左眼", frame)
        closed = _lottie_layer_opacity(animation, "闭眼左眼", frame)
        normal = _lottie_layer_opacity(animation, "常态左眼", frame)
        assert serious in {0, 100}
        assert closed in {0, 100}
        assert serious + closed == 100
        assert normal == 0
        if closed > 0:
            blink_frames.append(frame)

    assert blink_frames == [144, 145, 146]
    assert [
        _lottie_layer_opacity(animation, name, 113)
        for name in ("认真左眼", "闭眼左眼", "常态左眼")
    ] == [
        _lottie_layer_opacity(animation, name, 173)
        for name in ("认真左眼", "闭眼左眼", "常态左眼")
    ] == [100, 0, 0]
    for side in ("左眼", "右眼"):
        serious_layer = next(
            item for item in animation["layers"] if item.get("nm") == f"认真{side}"
        )
        assert (
            _lottie_keyframe_sample(serious_layer["ks"]["p"]["k"], 113)
            == _lottie_keyframe_sample(serious_layer["ks"]["p"]["k"], 173)
        )
        for family in ("认真", "闭眼", "常态"):
            layer = next(
                item for item in animation["layers"]
                if item.get("nm") == f"{family}{side}"
            )
            assert all(
                keyframe.get("h") == 1
                for keyframe in layer["ks"]["o"]["k"]
                if 113 <= keyframe.get("t", -1) <= 173
            )


def test_other_direct_lottie_loops_have_no_blank_or_eye_family_seam():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    cases = (
        ("M3U1I1E0", 108, 168, "开心左眼", None, "常态左眼"),
        ("M4U0I0E1", 5, 117, "常态左眼", "闭眼左眼", None),
    )

    for code, start, end, main_name, blink_name, hidden_name in cases:
        animation = json.loads(
            library.actions[code].emote_lottie.read_text(encoding="utf-8")
        )
        for frame in range(start, end + 1):
            main = _lottie_layer_opacity(animation, main_name, frame)
            blink = (
                _lottie_layer_opacity(animation, blink_name, frame)
                if blink_name else 0
            )
            hidden = (
                _lottie_layer_opacity(animation, hidden_name, frame)
                if hidden_name else 0
            )
            assert main in {0, 100}
            assert blink in {0, 100}
            assert main + blink == 100
            assert hidden == 0
        assert _lottie_layer_opacity(animation, main_name, start) == 100
        assert _lottie_layer_opacity(animation, main_name, end) == 100
        for layer_name in filter(None, (main_name, blink_name, hidden_name)):
            layer = next(
                item for item in animation["layers"] if item.get("nm") == layer_name
            )
            assert all(
                keyframe.get("h") == 1
                for keyframe in layer["ks"]["o"]["k"]
                if start <= keyframe.get("t", -1) <= end
            )


def test_corrected_lottie_blinks_never_leave_only_the_black_background():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    half_awake = json.loads(
        library.actions["M4U0I1E0"].emote_lottie.read_text(encoding="utf-8")
    )
    for frame in range(327, 332):
        normal = _lottie_layer_opacity(half_awake, "常态左眼", frame)
        closed = _lottie_layer_opacity(half_awake, "闭眼左眼", frame)
        assert normal + closed == 100
    assert [
        _lottie_layer_opacity(half_awake, "闭眼左眼", frame)
        for frame in range(328, 331)
    ] == [100, 100, 100]

    aggrieved_source = library.catalog_source("aggrieved")
    aggrieved = json.loads(aggrieved_source["path"].read_text(encoding="utf-8"))
    for frame in range(23, 26):
        normal = _lottie_layer_opacity(aggrieved, "常态左眼", frame)
        changed = _lottie_layer_opacity(aggrieved, "委屈左眼 ", frame)
        assert normal + changed == 100


def test_all_audited_blank_lottie_frames_use_nearby_expression_frames():
    expected_blank_frame_count = 50
    assert sum(map(len, LOTTIE_FRAME_REPLACEMENTS.values())) \
        == expected_blank_frame_count

    for filename, replacements in LOTTIE_FRAME_REPLACEMENTS.items():
        for blank_frame, nearby_frame in replacements.items():
            assert 0 < blank_frame - nearby_frame <= 2
            assert nearby_frame not in replacements
            assert _safe_lottie_frame(filename, blank_frame) == nearby_frame
            assert _safe_lottie_frame(filename, nearby_frame) == nearby_frame


def test_direct_lottie_output_never_publishes_an_audited_blank_frame():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    assets = library.actions["M1U0I1E0"]
    motion = library.motion(assets.motions[0])
    display = display_frame(library, {
        "code": assets.code,
        "phase": "once",
        "frame": 0,
        "fps": motion["fps"],
        "phase_elapsed_seconds": 4 / 25,
    })

    assert display["frame"] == 3
    assert display["local_frame"] == 3
    assert display["replaced_blank_frame"] == 4


def test_catalog_lottie_output_never_publishes_an_audited_blank_frame():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    assets = library.actions["M1U1I0E0"]
    motion = library.motion(assets.motions[0])
    display = display_frame(library, {
        "code": assets.code,
        "phase": "once",
        "frame": 17,
        "frame_count": len(motion["targets"]),
        "fps": motion["fps"],
        "motion_path": str(assets.motions[0]),
    })

    assert display["source"] == "serious"
    assert display["frame"] == 23
    assert display["local_frame"] == 23
    assert display["replaced_blank_frame"] == 24


def test_native_lottie_clock_advances_independently_at_full_motion_rate():
    config = load_config(CONFIG)
    library = ActionLibrary(
        config["paths"]["action_library"], motion_shaping=config["output"]
    )
    player = MotionPlayer(library, blend_seconds=0.0)
    player.request("M4U1I0E1", 0.0)

    first_sample = player.sample(0.0)
    next_sample = player.sample(0.04)
    first_face = display_frame(library, first_sample)
    next_face = display_frame(library, next_sample)

    assert first_sample["frame"] == next_sample["frame"] == 0
    assert first_sample["fps"] == pytest.approx(1.0 / 0.041667)
    assert first_face["frame"] == 0
    assert next_face["frame"] == 1
    assert next_face["effective_fps"] == next_face["source_fps"] == 25.0
    assert next_face["motion_fps"] == next_sample["fps"]
    assert next_face["sync_mode"] == "phase_source_time"


def _loop_wrap_samples(library: ActionLibrary, code: str):
    assets = library.actions[code]
    loop_index = assets.phases.index("loop")
    loop_path = assets.motions[loop_index]
    loop_motion = library.motion(loop_path)
    loop_started_at = sum(
        library.motion(path)["duration"]
        for path in assets.motions[:loop_index]
    )
    player = MotionPlayer(library, blend_seconds=0.0)
    player.request(code, 0.0)
    before = player.sample(
        loop_started_at
        + (len(loop_motion["targets"]) - 0.5) / loop_motion["fps"]
    )
    after = player.sample(
        loop_started_at
        + (len(loop_motion["targets"]) + 0.5) / loop_motion["fps"]
    )
    return before, display_frame(library, before), after, display_frame(library, after)


def test_loop_wrap_keeps_the_active_expression_and_its_continuous_clock():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    before, before_face, after, after_face = _loop_wrap_samples(
        library, "M3U0I1E0"
    )

    assert (before["phase"], before["frame"]) == ("loop", 76)
    assert (after["phase"], after["frame"]) == ("loop", 0)
    assert before_face["source"] == after_face["source"] == "sleepy"
    assert before_face["clip"] == after_face["clip"] == "active"
    assert before["phase_frame"] == 76
    assert after["phase_frame"] == 77
    assert after_face["frame"] != library.catalog_source("sleepy")["clips"]["active"][0]


def test_all_shared_loop_profiles_are_single_source_and_continue_across_wrap():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    loop_codes = (
        "M1U1I0E1", "M2U0I1E1", "M2U1I0E1", "M3U0I1E0",
        "M3U0I1E1", "M3U1I0E0", "M4U0I1E1", "M4U1I0E0",
        "M4U1I1E1",
    )

    for code in loop_codes:
        assets = library.actions[code]
        loop_index = assets.phases.index("loop")
        loop_path = assets.motions[loop_index]
        loop_motion = library.motion(loop_path)
        action = library.catalog_action(code)
        mapped_phase = action.get("clip_phases", {}).get(loop_path.name, "loop")
        rules = action["phases"][mapped_phase]
        assert len(rules) == 1
        assert rules[0]["local_bvh_frames"] == [0, None]
        assert rules[0]["playback"] == "source_time"
        assert rules[0]["clip"] not in {"enter", "exit", "end"}

        before, before_face, after, after_face = _loop_wrap_samples(library, code)
        final_local_frame = len(loop_motion["targets"]) - 1
        assert before["frame"] == before["phase_frame"] == final_local_frame
        assert after["frame"] == 0
        assert after["phase_frame"] == len(loop_motion["targets"])
        assert before_face["path"] == after_face["path"]
        assert before_face["source"] == after_face["source"] == rules[0]["source"]
        assert before_face["clip"] == after_face["clip"] == rules[0]["clip"]

        source = library.catalog_source(after_face["source"])
        source_start, source_end = source["clips"][after_face["clip"]]
        expected_frame = source_start + math.floor(
            after["phase_elapsed_seconds"] * source["source_fps"] + 1e-9
        ) % (source_end - source_start + 1)
        assert after_face["frame"] == expected_frame

    _, _, _, m1_after_face = _loop_wrap_samples(library, "M1U1I0E1")
    assert m1_after_face["frame"] == 62


def test_lottie_timeline_runs_at_native_rate_and_holds_at_phase_end():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    assets = library.actions["M1U0I1E0"]
    assert assets.emote_mapping is None
    assert assets.emote_lottie is not None and assets.emote_lottie.is_file()

    animation = library.lottie(assets.emote_lottie)
    motion = library.motion(assets.motions[0])
    assert animation is not None
    assert animation["source_fps"] == 25.0
    assert animation["in_frame"] == 0
    assert animation["out_frame"] == 141
    assert animation["frame_count"] == 141
    assert len(motion["targets"]) == 251
    assert np.allclose(motion["targets"][141:], motion["targets"][0])

    for elapsed_seconds, expected_lottie_frame in (
        (0.0, 0), (0.04, 1), (5.56, 139), (5.60, 140), (10.0, 140),
    ):
        display = display_frame(library, {
            "code": assets.code,
            "phase": "once",
            "frame": 0,
            "fps": motion["fps"],
            "phase_elapsed_seconds": elapsed_seconds,
        })
        assert display is not None
        assert display["type"] == "lottie"
        assert display["frame"] == expected_lottie_frame
        assert display["motion_frame"] == 0
        assert display["sync_mode"] == "phase_source_time"
        assert display["end_behavior"] == "hold_last"
        assert display["source_fps"] == 25.0
        assert display["effective_fps"] == 25.0
        assert math.isclose(display["motion_fps"], motion["fps"])
        assert display["fps_matched"] is False


def test_display_commands_keep_png_compatibility_and_seek_lottie_by_frame():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])

    legacy_assets = library.actions["M3U0I0E0"]
    legacy_mapping = library.mapping(legacy_assets.emote_mapping)
    legacy_path = (
        legacy_assets.emote_mapping.parent / legacy_mapping["source_frames"][0]["file"]
    ).resolve()
    png_display = {"type": "image", "path": legacy_path, "name": legacy_path.name}
    assert display_command(png_display) == f"image {png_display['path']}"
    assert display_snapshot(png_display)["path"] == str(png_display["path"])

    lottie_assets = library.actions["M1U0I1E0"]
    lottie_display = display_frame(library, {
        "code": lottie_assets.code,
        "phase": "once",
        "frame": 57,
        "fps": library.motion(lottie_assets.motions[0])["fps"],
        "phase_elapsed_seconds": 57 / 25.0,
    })
    assert lottie_display is not None
    assert display_command(lottie_display) == \
        f"lottie {lottie_assets.emote_lottie.resolve()} 57"
    snapshot = display_snapshot(lottie_display)
    assert snapshot == {**lottie_display, "path": str(lottie_display["path"])}
    assert display_command(None) is None

    import bangboo_agent.output_service as output_service

    source = inspect.getsource(output_service.output_worker)
    assert 'publisher.send("display", "clear")' not in source
    assert '"display_clear_policy": "retain_last_valid"' in source
    config = load_config(CONFIG)["output"]
    assert config["display_publish_fps"] == 30.0
    assert config["body_arm_retry_seconds"] == 0.5
    assert "started >= next_body_arm_retry" in source


def test_gaze_protocol_keeps_independent_eyes_and_fixed_pixel_precision():
    assert gaze_command({
        "left_x": -12.5,
        "left_y": 3,
        "right_x": -11.25,
        "right_y": -0.0,
    }) == "gaze -12.500 3.000 -11.250 0.000"
    assert gaze_command(None) == "gaze 0.000 0.000 0.000 0.000"

    config = load_config(CONFIG)
    assert config["output"]["gaze_topic"] == "/esp32/gaze_command"
    assert config["output"]["gaze_publish_fps"] == 30.0
    assert config["face_tracking"]["gaze_max_x_pixels"] == 48.0
    assert config["face_tracking"]["gaze_max_y_pixels"] == 22.0
    assert config["face_tracking"]["gaze_face_full_weight"] == 0.4
    assert config["face_tracking"]["gaze_smoothing_seconds"] == 0.18
    assert config["face_tracking"]["gaze_environment_x_gain"] == 1.4
    assert config["face_tracking"]["gaze_environment_y_gain"] == 0.7
    assert config["face_tracking"]["gaze_environment_max_x_pixels"] == 18.0
    assert config["face_tracking"]["gaze_environment_max_y_pixels"] == 10.0
    assert config["face_tracking"]["angle_smoothing_seconds"] == 0.45
    assert config["face_tracking"]["angle_deadband_degrees"] == 0.8
    assert config["face_tracking"]["max_yaw_speed_degrees_per_second"] == 45.0
    assert config["face_tracking"]["max_pitch_speed_degrees_per_second"] == 30.0
    assert config["face_tracking"]["max_yaw_degrees"] == 20.0
    assert config["face_tracking"]["max_blended_yaw_degrees"] == 20.0
    assert config["face_tracking"]["actual_pose_feedback_enabled"] is True
    assert config["face_tracking"]["actual_pose_topic"] == \
        "/body_control/actual_head_pose"
    assert config["face_tracking"]["actual_pose_history_seconds"] == 5.0
    assert config["face_tracking"]["require_actual_pose_when_hardware"] is True
    assert config["face_tracking"]["alignment_shadow_recording_enabled"] is False
    assert config["face_tracking"]["alignment_shadow_max_samples"] == 200000


def test_gaze_ros_stream_republishes_current_and_zero_offsets():
    import bangboo_agent.output_service as output_service

    publisher_source = inspect.getsource(output_service.Ros2Publisher)
    worker_source = inspect.getsource(output_service.output_worker)
    assert '"gaze": self.node.create_publisher(String, config["gaze_topic"], 2)' \
        in publisher_source
    assert 'if started >= next_gaze:' in worker_source
    assert 'eye_gaze.update(face_tracking_state, sample, now=started)' in worker_source
    assert 'publisher.send("gaze", gaze_payload)' in worker_source
    assert 'publisher.send("gaze", gaze_command(None))' in worker_source


def test_lottie_validator_rejects_timing_and_shape_errors():
    valid = {"fr": 25, "ip": 0, "op": 141, "w": 2200, "h": 900, "layers": [{}]}
    assert validate_lottie_animation(valid) == []
    assert validate_lottie_animation({**valid, "fr": 0}) == ["Lottie fr must be positive"]
    assert "Lottie op must be greater than ip" in validate_lottie_animation(
        {**valid, "op": 0})
    assert "Lottie layers must be a non-empty array" in validate_lottie_animation(
        {**valid, "layers": []})


def test_catalog_validator_rejects_bad_timing_clip_and_rule():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    original = library._catalog
    invalid = deepcopy(original)
    invalid["timing"]["autoplay"] = True
    invalid["sources"]["normal"]["clips"]["cycle"] = [0, 100]
    invalid["actions"]["M2U0I0E0"]["phases"]["single"][0]["playback"] = "free_run"
    library._catalog = invalid
    try:
        errors = validate_lottie_catalog(library)
    finally:
        library._catalog = original

    assert any("timing must declare" in error for error in errors)
    assert any("source 'normal' clip 'cycle'" in error for error in errors)
    assert any("invalid playback 'free_run'" in error for error in errors)


def test_check_json_reports_independent_native_lottie_clock(capsys):
    from bangboo_agent.cli import main as cli_main

    assert cli_main(["--config", str(CONFIG), "check", "--json"]) == 0
    checks = json.loads(capsys.readouterr().out)
    timing = checks["lottie_timing"]["M1U0I1E0"]
    assert checks["ok"] is True
    assert checks["errors"] == []
    assert timing["source_fps"] == 25.0
    assert 0.0 < timing["motion_fps"] <= 1.0 / 0.041667
    assert timing["effective_fps"] == timing["source_fps"] == 25.0
    assert timing["fps_matched"] is False
    assert timing["sync_mode"] == "phase_source_time"
    assert checks["ear_trajectory"]["ok"] is True
    assert (
        checks["ear_trajectory"]["maximum_bridged_20ms_step_degrees"]
        < checks["ear_trajectory"]["maximum_direct_loop_exit_jump_degrees"]
    )
    assert timing["frame_count"] == 141
    assert timing["end_behavior"] == "hold_last"
    assert checks["action_count"] == 32
    assert checks["bvh_count"] == 62
    assert checks["emote_count"] == 32
    assert checks["music_count"] == 28
    assert checks["lottie_catalog"]["action_count"] == 22
    assert checks["lottie_catalog"]["source_count"] == 7
    assert checks["lottie_timing"]["M3U1I1E0"]["frame_count"] == 193
    assert checks["lottie_timing"]["M3U1I1E1"]["frame_count"] == 271
    sleep_timing = checks["lottie_timing"]["M4U0I0E0"]
    assert sleep_timing["frame_count"] == 240
    assert sleep_timing["sync_mode"] == "phase_source_time"
    assert sleep_timing["end_behavior"] == "hold_last"


def test_m3_front_and_back_touch_select_mutually_exclusive_clips():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    player = MotionPlayer(library, blend_seconds=0.0)
    player.request("M3U0I0E0", 10.0, "front")
    front = player.sample(10.2)
    assert front["phase"] == "front" and "正面" in front["motion_path"]
    front_display = display_frame(library, front)
    assert front_display["type"] == "lottie"
    assert front_display["path"].is_file()

    player.request("M3U0I0E0", 10.3, "back")
    back = player.sample(10.5)
    assert back["phase"] == "back" and "背面" in back["motion_path"]
    back_display = display_frame(library, back)
    assert back_display["type"] == "lottie"
    assert back_display["path"].is_file()


def test_ros2_output_leaves_signals_to_supervisor():
    import bangboo_agent.output_service as output_service

    source = inspect.getsource(output_service.Ros2Publisher)
    assert "signal_handler_options=SignalHandlerOptions.NO" in source
    assert "rclpy.ok(context=self.node.context)" in source


def test_physical_output_order_signs_units_and_limits():
    joints = np.array([0.2, -0.3, 0.4, 0.1, -0.2, 0.3, -0.2])
    result = physical_targets(joints, 0.08)
    assert result["body_payload"] == "-0.349066 0.300000 -0.200000"
    positive_yaw = physical_targets(np.array([0, 0, -1.0, 0, 0, 0, 0]), 0.08)
    assert positive_yaw["body_payload"].startswith("0.349066 ")
    assert math.isclose(result["ears"]["left_pitch"], -3.31 - math.degrees(0.1))
    assert math.isclose(result["ears"]["left_roll"], 0.09 - math.degrees(0.2))
    assert math.isclose(result["ears"]["right_pitch"], -5.80 + math.degrees(0.3))
    assert math.isclose(result["ears"]["right_roll"], 2.20 - math.degrees(0.2))
    assert result["ear_payload"].endswith(" 0.08")
    neutral = physical_targets(np.zeros(7), 0.08)
    assert neutral["ear_payload"] == "0.090 -3.310 2.200 -5.800 0.08"
    limited = physical_targets(np.array([0, 0, 0, 0, 0, 0, 1.0]), 0.08)
    assert math.isclose(limited["ears"]["right_roll"], 11.00)
    limited = physical_targets(np.array([0, 0, 0, 0, 0, 0, -1.0]), 0.08)
    assert math.isclose(limited["ears"]["right_roll"], -13.00)
    limited = physical_targets(np.array([0, 0, 0, 0, 1.0, 0, 0]), 0.08)
    assert math.isclose(limited["ears"]["left_roll"], 17.50)
    limited = physical_targets(np.array([0, 0, 0, 0, -1.0, 0, 0]), 0.08)
    assert math.isclose(limited["ears"]["left_roll"], -13.23)


def test_ear_stream_has_independent_timing_monitor_and_transition():
    config = load_config(CONFIG)
    output = config["output"]
    assert output["ear_filter_seconds"] == 0.04
    assert output["ear_transition_seconds"] == 0.05
    assert output["ear_publish_fps"] == 50.0
    assert output["ear_velocity_limit_enabled"] is False
    assert output["ear_acceleration_limit_enabled"] is False
    assert output["ear_jerk_limit_enabled"] is False
    assert output["ear_endpoint_smoothing_seconds"] == 0.40
    assert output["ear_pitch_peak_smoothing_enabled"] is True
    assert output["ear_final_continuity_guard_enabled"] is True
    assert output["ear_final_position_residual_deg"] == 5.0
    assert output["ear_final_velocity_residual_deg_s"] == 150.0
    assert output["ear_final_acceleration_step_deg_s2"] == 6000.0
    assert output["ear_filter_max_step_seconds"] == 0.02
    assert output["ear_final_max_step_seconds"] == 0.02
    assert output["ear_final_max_position_step_deg"] == 6.0
    assert output["ear_max_velocity_deg_s"] == 120.0
    assert output["ear_max_acceleration_deg_s2"] == 600.0
    assert ear_payload({
        "left_roll": 0.09,
        "left_pitch": -3.31,
        "right_roll": 2.20,
        "right_pitch": -5.80,
    }, output["ear_transition_seconds"]).endswith(" 0.05")

    axes = {name: 0.0 for name in
            ("left_roll", "left_pitch", "right_roll", "right_pitch")}
    payload = ear_stream_payload(
        axes, axes, axes, axes, 7, 123456, "M4U0I0E1", "loop", 12
    )
    assert len(payload.split()) == 22
    assert payload.startswith("stream 7 123456 M4U0I0E1 loop 12")

    monitor = EarSendIntervalMonitor(0.01, window_size=10)
    monitor.record(10.00)
    monitor.record(10.01)
    monitor.record(10.02)
    monitor.record(10.04, missed_deadlines=1)
    timing = monitor.snapshot()
    assert timing["expected_interval_ms"] == 10.0
    assert timing["send_count"] == 4
    assert timing["last_interval_ms"] == 20.0
    assert timing["max_interval_ms"] == 20.0
    assert timing["delayed_interval_count"] == 1
    assert timing["missed_deadlines"] == 1


def test_ear_trajectory_filter_generates_one_consistent_q_v_a_state():
    axes = ("left_roll", "left_pitch", "right_roll", "right_pitch")
    zero = {axis: 0.0 for axis in axes}
    target_position = {axis: 10.0 for axis in axes}
    # Mixed overlays may supply derivatives that are not physically compatible
    # with their final position. The state filter must turn that moving target
    # into one bounded, internally consistent q/v/a trajectory.
    incompatible_velocity = {axis: -900.0 for axis in axes}
    incompatible_acceleration = {axis: 2400.0 for axis in axes}
    trajectory_filter = EarTrajectoryLowPass(0.04, 120.0, 600.0)
    trajectory_filter.update(zero, zero, zero, 10.0)
    previous_position = dict(zero)
    previous_velocity = dict(zero)
    previous_acceleration = dict(zero)
    for step in range(1, 21):
        position, velocity, acceleration = trajectory_filter.update(
            target_position, incompatible_velocity, incompatible_acceleration,
            10.0 + step * 0.01,
        )
        for axis in axes:
            jerk = (
                acceleration[axis] - previous_acceleration[axis]
            ) / 0.01
            assert math.isclose(
                position[axis] - previous_position[axis],
                previous_velocity[axis] * 0.01
                + 0.5 * previous_acceleration[axis] * 0.01 ** 2
                + jerk * 0.01 ** 3 / 6.0,
                abs_tol=1e-10,
            )
            assert math.isclose(
                velocity[axis] - previous_velocity[axis],
                0.5 * (previous_acceleration[axis] + acceleration[axis]) * 0.01,
                abs_tol=1e-10,
            )
            assert abs(velocity[axis]) <= 120.0
            assert abs(acceleration[axis]) <= 600.0 + 1e-9
        previous_position = position
        previous_velocity = velocity
        previous_acceleration = acceleration
    bypassed = trajectory_filter.update(target_position, zero, zero, 10.21, bypass=True)
    assert bypassed[0] == target_position
    assert bypassed[1] == zero


def test_ear_trajectory_low_pass_limits_derivatives_before_publication():
    axes = ("left_roll", "left_pitch", "right_roll", "right_pitch")
    zero = {axis: 0.0 for axis in axes}
    excessive_velocity = {axis: 900.0 for axis in axes}
    excessive_acceleration = {axis: -2400.0 for axis in axes}
    target = {axis: 10.0 for axis in axes}
    trajectory_filter = EarTrajectoryLowPass(0.04, 120.0, 600.0)
    trajectory_filter.update(zero, zero, zero, 10.0)
    _, velocity, acceleration = trajectory_filter.update(
        target, excessive_velocity, excessive_acceleration, 10.01
    )
    assert all(0.0 < value <= 120.0 for value in velocity.values())
    assert all(
        0.0 < value <= 600.0
        for value in acceleration.values()
    )


def test_ear_trajectory_low_pass_bridges_runtime_target_reversal_without_velocity_jump():
    axes = ("left_roll", "left_pitch", "right_roll", "right_pitch")
    zero = {axis: 0.0 for axis in axes}
    positive = {axis: 10.0 for axis in axes}
    negative = {axis: -10.0 for axis in axes}
    trajectory_filter = EarTrajectoryLowPass(0.04)
    trajectory_filter.update(zero, zero, zero, 10.0)
    _, velocity_before, acceleration_before = trajectory_filter.update(
        positive, zero, zero, 10.01
    )
    _, velocity_after, acceleration_after = trajectory_filter.update(
        negative, zero, zero, 10.02
    )

    # A target reversal changes jerk/acceleration first.  Velocity keeps its
    # previous direction for this segment instead of being replaced instantly.
    assert all(value > 0.0 for value in velocity_before.values())
    assert all(value > 0.0 for value in velocity_after.values())
    assert all(
        acceleration_after[axis] < acceleration_before[axis]
        for axis in axes
    )


def test_ear_trajectory_low_pass_does_not_catch_up_in_one_step_after_stall():
    axes = ("left_roll", "left_pitch", "right_roll", "right_pitch")
    zero = {axis: 0.0 for axis in axes}
    target = {axis: 30.0 for axis in axes}
    velocity = {axis: 180.0 for axis in axes}
    acceleration = {axis: 2000.0 for axis in axes}
    stalled = EarTrajectoryLowPass(0.04, max_step_seconds=0.02)
    reference = EarTrajectoryLowPass(0.04, max_step_seconds=0.02)

    for trajectory_filter in (stalled, reference):
        trajectory_filter.update(zero, zero, zero, 10.0)
        trajectory_filter.update(target, velocity, acceleration, 10.01)

    stalled_output = stalled.update(
        target, velocity, acceleration, 10.36
    )
    reference_output = reference.update(
        target, velocity, acceleration, 10.03
    )

    # A 350 ms scheduling delay advances exactly one capped 20 ms state step,
    # rather than compressing the missing animation time into one command.
    for stalled_values, reference_values in zip(stalled_output, reference_output):
        for axis in axes:
            assert math.isclose(
                stalled_values[axis], reference_values[axis], abs_tol=1e-12
            )


def _final_ear_guard() -> EarFinalContinuityGuard:
    return EarFinalContinuityGuard(
        0.10, 5.0, 150.0, 6000.0,
    )


def test_final_ear_continuity_guard_leaves_valid_stream_unchanged():
    axes = ("left_roll", "left_pitch", "right_roll", "right_pitch")
    guard = _final_ear_guard()
    position = {axis: 0.0 for axis in axes}
    velocity = {axis: 10.0 for axis in axes}
    acceleration = {axis: 0.0 for axis in axes}
    guard.update(position, velocity, acceleration, 10.0)
    for step in range(1, 11):
        incoming_position = {axis: 0.2 * step for axis in axes}
        output = guard.update(
            incoming_position, velocity, acceleration, 10.0 + 0.02 * step
        )
        assert output == (incoming_position, velocity, acceleration)
    diagnostics = guard.diagnostics()
    assert diagnostics["repair_count"] == 0
    assert diagnostics["repaired_samples"] == 0


def test_final_ear_continuity_guard_locally_rebuilds_large_reversal_as_one_qva_state():
    axes = ("left_roll", "left_pitch", "right_roll", "right_pitch")
    guard = _final_ear_guard()
    initial_q = {axis: 0.0 for axis in axes}
    initial_v = {axis: 100.0 for axis in axes}
    initial_a = {axis: 0.0 for axis in axes}
    guard.update(initial_q, initial_v, initial_a, 10.0)

    reversed_q = {axis: -10.0 for axis in axes}
    reversed_v = {axis: -100.0 for axis in axes}
    reversed_a = {axis: 0.0 for axis in axes}
    position, velocity, acceleration = guard.update(
        reversed_q, reversed_v, reversed_a, 10.02
    )

    assert position != reversed_q
    assert velocity != reversed_v
    for axis in axes:
        segment = guard._segments[axis]
        coefficients = tuple(segment[f"c{index}"] for index in range(6))
        boundary = guard._quintic_sample(coefficients, 0.0)
        published = guard._quintic_sample(coefficients, 0.02)
        assert boundary[:3] == (
            initial_q[axis], initial_v[axis], initial_a[axis]
        )
        assert math.isclose(position[axis], published[0], abs_tol=1e-10)
        assert math.isclose(velocity[axis], published[1], abs_tol=1e-10)
        assert math.isclose(acceleration[axis], published[2], abs_tol=1e-10)
    diagnostics = guard.diagnostics()
    assert diagnostics["repair_active"] is True
    assert diagnostics["repair_count"] == 1
    assert diagnostics["repaired_samples"] == 1
    assert diagnostics["last_trigger_axes"] == list(axes)
    assert max(abs(value) for value in acceleration.values()) <= 6000.0
    assert all(
        max(
            abs(guard._quintic_sample(
                tuple(guard._segments[axis][f"c{index}"] for index in range(6)),
                guard._segments[axis]["duration"] * sample / 100.0,
            )[3])
            for sample in range(101)
        ) <= 150000.0 * 1.001
        for axis in axes
    )


def test_final_ear_continuity_guard_safety_bypass_is_immediate_and_resets_repair():
    axes = ("left_roll", "left_pitch", "right_roll", "right_pitch")
    guard = _final_ear_guard()
    zero = {axis: 0.0 for axis in axes}
    fast = {axis: 180.0 for axis in axes}
    guard.update(zero, fast, zero, 10.0)
    guard.update({axis: -20.0 for axis in axes}, {axis: -180.0 for axis in axes}, zero, 10.02)
    safe = {axis: 1.0 for axis in axes}
    assert guard.update(safe, zero, zero, 10.04, bypass=True) == (safe, zero, zero)
    diagnostics = guard.diagnostics()
    assert diagnostics["repair_active"] is False
    assert diagnostics["bypass_count"] == 1


def test_final_ear_continuity_guard_repairs_only_the_violating_axis():
    axes = ("left_roll", "left_pitch", "right_roll", "right_pitch")
    guard = _final_ear_guard()
    zero = {axis: 0.0 for axis in axes}
    guard.update(zero, zero, zero, 10.0)
    positions = dict(zero)
    velocities = dict(zero)
    positions["left_pitch"] = -20.0
    velocities["left_pitch"] = -180.0

    output = guard.update(positions, velocities, zero, 10.02)

    assert output[0]["left_pitch"] != positions["left_pitch"]
    assert output[1]["left_pitch"] != velocities["left_pitch"]
    for axis in ("left_roll", "right_roll", "right_pitch"):
        assert output[0][axis] == positions[axis]
        assert output[1][axis] == velocities[axis]
        assert output[2][axis] == zero[axis]
    assert guard.diagnostics()["active_axes"] == ["left_pitch"]


def test_final_ear_reconstruction_does_not_amplify_reversal_velocity():
    axes = ("left_roll", "left_pitch", "right_roll", "right_pitch")
    guard = _final_ear_guard()
    zero = {axis: 0.0 for axis in axes}
    forward = {axis: 180.0 for axis in axes}
    reverse = {axis: -180.0 for axis in axes}
    guard.update(zero, forward, zero, 10.0)
    peak_velocity = 0.0
    for step in range(1, 21):
        _, velocity, _ = guard.update(
            {axis: -10.0 for axis in axes},
            reverse,
            zero,
            10.0 + 0.02 * step,
        )
        peak_velocity = max(
            peak_velocity, *(abs(value) for value in velocity.values())
        )
    assert peak_velocity <= 200.0 + 1e-6


def test_final_ear_guard_caps_each_large_command_step_without_changing_rate():
    axes = ("left_roll", "left_pitch", "right_roll", "right_pitch")
    guard = _final_ear_guard()
    zero = {axis: 0.0 for axis in axes}
    positive = {axis: 30.0 for axis in axes}
    negative = {axis: -30.0 for axis in axes}
    forward = {axis: 250.0 for axis in axes}
    reverse = {axis: -250.0 for axis in axes}
    previous_position, _, _ = guard.update(zero, forward, zero, 10.0)

    for step in range(1, 31):
        target = positive if step % 2 else negative
        target_velocity = forward if step % 2 else reverse
        position, velocity, _ = guard.update(
            target, target_velocity, zero, 10.0 + step * 0.02
        )
        for axis in axes:
            assert abs(position[axis] - previous_position[axis]) <= 6.0 * 1.001
            assert abs(velocity[axis]) <= 260.0
        previous_position = position

    diagnostics = guard.diagnostics()
    assert diagnostics["repair_count"] >= 1
    assert set(diagnostics["maximum_output_step_deg"]) == set(axes)
    assert max(diagnostics["maximum_output_step_deg"].values()) <= 6.0 * 1.001


def test_final_ear_guard_does_not_catch_up_after_publisher_stall():
    axes = ("left_roll", "left_pitch", "right_roll", "right_pitch")
    guard = _final_ear_guard()
    zero = {axis: 0.0 for axis in axes}
    positive = {axis: 30.0 for axis in axes}
    negative = {axis: -30.0 for axis in axes}
    forward = {axis: 180.0 for axis in axes}
    reverse = {axis: -180.0 for axis in axes}

    guard.update(zero, zero, zero, 10.0)
    previous_position, _, _ = guard.update(
        positive, forward, zero, 10.02
    )
    position, velocity, acceleration = guard.update(
        negative, reverse, zero, 10.37
    )

    for axis in axes:
        assert abs(position[axis] - previous_position[axis]) <= 6.0 * 1.001
        assert abs(velocity[axis]) <= 200.0 * 1.001
        assert abs(acceleration[axis]) <= 6000.0 * 1.001
    assert guard.diagnostics()["time_step_clamp_count"] == 1


def test_ear_stream_is_owned_by_a_separate_supervised_process():
    import bangboo_agent.output_service as output_service
    import bangboo_agent.supervisor as supervisor

    main_source = inspect.getsource(output_service.output_worker)
    ear_source = inspect.getsource(output_service.ear_output_worker)
    supervisor_source = inspect.getsource(supervisor.Supervisor.__init__)
    assert "put_latest(ear_target_queue" in main_source
    assert 'publisher.send("ears"' not in main_source
    assert "EarSendIntervalMonitor(period)" in ear_source
    assert 'ear_output_snapshot.json' in ear_source
    assert 'ProcessSpec("ear-output", ear_output_worker' in supervisor_source
    assert 'apply_current_thread_schedule(\n            "ear-output"' in ear_source
    assert 'policy=str(realtime["ear_output_policy"])' in ear_source
    assert 'priority=int(realtime["ear_output_priority"])' in ear_source


def test_physical_output_defers_rr_until_action_preheat_completes():
    import bangboo_agent.output_service as output_service

    source = inspect.getsource(output_service.output_worker)
    assert 'policy="other"' in source
    assert 'preheater.snapshot()["status"] == "complete"' in source
    assert 'policy=str(realtime["physical_output_policy"])' in source
    assert '"realtime_deferred_until_preheat_complete"' in source


def test_ear_target_log_is_throttled_and_visual_load_is_reduced():
    config = load_config(CONFIG)
    camera = config["camera"]
    assert camera["yolo_inference_imgsz"] == 320
    assert camera["preview_fps"] == 10.0
    assert camera["yolo_fps"] == 3.0
    assert camera["emotion_fps"] == 1.0
    assert camera["yolo_threads"] == 1

    project_root = CONFIG.parents[2]
    source = (project_root / "ROS/src/bangboo_body/src/ear_servo_control_node.cpp").read_text()
    servo_config = (project_root / "ROS/src/bangboo_body/config/ear_servo_control.yaml").read_text()
    assert "RCLCPP_INFO_THROTTLE(" in source
    assert "target_log_period_ms_" in source
    assert "target_log_period_ms: 2000" in servo_config
    assert "print_positions: false" in servo_config


def test_safety_is_immediate_and_m2_requires_hold():
    config = load_config(CONFIG)["decision"]
    engine = RuleEngine(config)
    audio = {"state": {"speech_detected": True, "semantic_intent": "none"}, "event_counters": {}}
    vision = {
        "person_present": True,
        "primary_user_detected": True,
        "eye_contact": True,
        "gesture": "none",
        "hand_gesture": "none",
        "hand_gesture_score": 0.0,
        "distance_trend": "stable",
        "distance_level": "near",
        "identity": {"status": "disabled", "stale": False},
    }
    first = engine.update(_snapshot(vision=vision, audio=audio), 1.0)
    assert not first["action_code"].startswith("M2")
    later = engine.update(_snapshot(vision=vision, audio=audio), 1.6)
    assert later["action_code"].startswith("M2")
    safety = {"safety_state": {"is_triggered": True},
              "physical_state": {"fall_detected": False}, "touch_state": {}}
    urgent = engine.update(_snapshot(physical=safety), 1.61)
    assert urgent["action_code"] == "SAFETY_OVERRIDE"


def test_simulated_touch_reaches_m3_and_latches_selected_side_until_action_changes():
    engine = RuleEngine(load_config(CONFIG)["decision"])
    front_touch = {
        "touch_state": {"touch_detected": True, "touch_type": "stroke",
                        "touch_area": "head_top", "duration_ms": 100, "force": 0.0},
        "physical_state": {"physical_state": "neutral"},
        "safety_state": {"is_triggered": False},
    }
    front = engine.update(_snapshot(physical=front_touch), 10.0)
    assert front["action_code"] == "M3U0I0E0"
    assert front["touch_area"] == "head_top" and front["motion_variant"] == "front"

    back_touch = {**front_touch, "touch_state": {**front_touch["touch_state"],
                                                   "touch_area": "head_back_left"}}
    back = engine.update(_snapshot(physical=back_touch), 10.1)
    assert back["touch_area"] == "head_back_left" and back["touch_force"] == 0.0
    assert back["motion_variant"] == "back"
    released = engine.update(_snapshot(), 10.2)
    assert released["touch_area"] == "none"
    assert released["action_code"] == "M3U0I0E0" and released["motion_variant"] == "back"


def test_simulation_physical_packet_is_static_and_runtime_override_is_non_mutating():
    packet = {"schema_version": 1, "sequence": 7,
              "touch": {"detected": True, "type": "stroke", "area": "belly",
                        "duration_ms": 250, "force": 0.4}, "imu": [0, 0, 0, 0, 0, 0]}
    state = simulation_payload_to_state(packet, captured_at=1.0, monotonic_at=2.0)
    assert state["touch_state"]["touch_area"] == "belly"
    assert state["touch_state"]["force"] == 0.4
    assert state["physical_state"]["physical_state"] == "neutral"
    assert state["physical_state"]["imu_six_axis"] == [0.0] * 6
    bad = {**packet, "imu": [0, 0, 0, 0, 0, 0.1]}
    with np.testing.assert_raises(ValueError):
        simulation_payload_to_state(bad)
    unsupported_force = {**packet, "touch": {**packet["touch"],
                                               "area": "hand_left", "force": 0.4}}
    with np.testing.assert_raises(ValueError):
        simulation_payload_to_state(unsupported_force)

    original = load_config(CONFIG)
    simulated = with_runtime_overrides(original, physical_simulation=True)
    assert original["physical_input"]["backend"] == "disabled"
    assert simulated["physical_input"]["backend"] == "ros2_simulation"
    assert simulated["physical_input"]["publish_fps"] == 20.0
    gpio = with_runtime_overrides(original, physical_gpio=True)
    assert gpio["physical_input"]["backend"] == "raspberry_pi_gpio"
    assert gpio["physical_input"]["publish_fps"] == 50.0
    assert gpio["physical_input"]["gpio_areas"]["6"] == "cheek_left"
    assert gpio["physical_input"]["gpio_areas"]["27"] == "cheek_right"
    combined = with_runtime_overrides(
        original, physical_simulation=True, physical_gpio=True
    )
    assert combined["physical_input"]["backend"] == (
        "raspberry_pi_gpio_and_ros2_simulation"
    )
    assert combined["physical_input"]["publish_fps"] == 50.0


def test_eui_pursuit_is_stable_across_update_rates():
    config = load_config(CONFIG)["decision"]
    state = _snapshot(vision={"person_present": True, "primary_user_detected": True,
                              "eye_contact": True, "gesture": "none",
                              "hand_gesture": "none", "hand_gesture_score": 0.0,
                              "distance_trend": "stable", "distance_level": "near"})
    results = []
    for step in (0.1, 0.05):
        engine = RuleEngine(config)
        result = None
        for index in range(round(2.0 / step) + 1):
            result = engine.update(state, 1.0 + index * step)
        assert result is not None
        results.append(result)
    assert results[0]["E"] == results[1]["E"] == 36.0
    assert results[0]["U"] == results[1]["U"] == 15.0
    assert results[0]["I"] == results[1]["I"] == 45.8


def test_m4_sleep_is_suppressed_during_initial_idle_window():
    engine = RuleEngine(load_config(CONFIG)["decision"])
    state = _snapshot()
    result = None
    for index in range(40):
        result = engine.update(state, 1.0 + index * 0.1)
    assert result["action_code"] != "M4U0I0E0"


def test_coordinator_has_no_decision_dependency_or_decision_file_writer():
    import bangboo_agent.coordinator as coordinator

    source = inspect.getsource(coordinator)
    assert "decision_snapshot.json" not in source
    assert "RuleEngine" not in source


def test_read_only_state_api(tmp_path):
    snapshot = {"monotonic_at": time.monotonic(), "hardware_enabled": False}
    (tmp_path / "output_snapshot.json").write_text(json.dumps(snapshot), encoding="utf-8")
    ear_snapshot = {"timing": {"p99_interval_ms": 51.2, "missed_deadlines": 0}}
    (tmp_path / "ear_output_snapshot.json").write_text(
        json.dumps(ear_snapshot), encoding="utf-8"
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), StateApiHandler)
    server.runtime = tmp_path
    server.asset_summary = {"M4U0I0E0": {"playable": True}}
    server.video_lock = threading.Lock()
    server.video_frame = b"\xff\xd8test\xff\xd9"
    server.video_captured_at = time.time()
    server.video_sequence = 42
    server.video_received_monotonic = time.monotonic()
    server.video_stale_seconds = 2.0
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/healthz", timeout=2) as response:
            assert json.load(response)["ok"] is True
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/v1/actions", timeout=2) as response:
            assert json.load(response)["actions"]["M4U0I0E0"]["playable"] is True
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/v1/ear-output", timeout=2) as response:
            assert json.load(response) == ear_snapshot
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/v1/vision-frame", timeout=2) as response:
            assert response.headers.get_content_type() == "image/jpeg"
            assert response.headers["X-Bangboo-Frame-Stale"] == "false"
            assert response.headers["X-Bangboo-Frame-Sequence"] == "42"
            assert float(response.headers["X-Bangboo-Frame-Age"]) < 1.0
            assert response.read().startswith(b"\xff\xd8")
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=2)


def test_clipped_microphone_is_degraded_and_cannot_emit_events():
    features = AdaptiveAudioFeatures(16000, chunk_ms=20, calibration_seconds=0.02,
                                     clipping_ratio_limit=0.05)
    clipped = np.full(320, 32767, dtype="<i2").tobytes()
    state = features.update(clipped)
    assert state["meta"]["status"] == "degraded"
    assert state["state"]["speech_detected"] is False
    assert state["state"]["beat_detected"] is False
    assert all(value == 0 for value in state["event_counters"].values())


def test_local_asr_model_is_independent_and_complete():
    config = load_config(CONFIG)
    model = Path(config["audio_input"]["asr_model"])
    assert model.parent.parent.name == "Agent"
    assert model.name == "SenseVoiceSmall"
    assert (model / "model.pt").stat().st_size > 900_000_000
    assert not model.is_symlink()
    assert not (model / "model.pt").is_symlink()


def test_updated_visual_models_are_local_real_files_and_pose_is_removed():
    config = load_config(CONFIG)
    paths = [
        Path(config["camera"]["yolo_model"]),
        Path(config["camera"]["face_landmarker_model"]),
        Path(config["camera"]["gesture_recognizer_model"]),
        Path(config["camera"]["hsemotion_model"]),
        Path(config["agent_root"])
        / "models/deepface/.deepface/weights/face_recognition_sface_2021dec.onnx",
        Path(config["agent_root"])
        / "models/deepface/.deepface/weights/centerface.onnx",
    ]
    assert all(path.is_file() and not path.is_symlink() for path in paths)
    assert all(Path(config["agent_root"]) in path.parents for path in paths)
    assert "pose_landmarker_model" not in config["camera"]
    assert config["camera"]["yolo_inference_imgsz"] == 320
    minimum_sizes = (
        6_000_000,
        3_000_000,
        8_000_000,
        30_000_000,
        38_000_000,
        7_000_000,
    )
    assert all(path.stat().st_size > minimum for path, minimum in zip(paths, minimum_sizes))


def test_camera_uses_bombu_async_visual_order_and_horizontal_mirror():
    import bangboo_agent.adapters.camera as camera

    config = load_config(CONFIG)["camera"]
    read_source = inspect.getsource(camera.OpenCVCameraAdapter.read)
    worker_source = inspect.getsource(camera.YoloInferenceWorker)
    assert config["rotation_degrees"] == 0
    assert config["mirror_horizontal"] is True
    assert "flip(oriented, 1)" in inspect.getsource(camera.OpenCVCameraAdapter._orient)
    adapter = object.__new__(camera.OpenCVCameraAdapter)
    adapter.config = config
    adapter.cv2 = __import__("cv2")
    pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    assert np.array_equal(adapter._orient(pixels), pixels[:, ::-1])
    assert "Queue(maxsize=1)" in worker_source
    assert read_source.index("self.yolo_worker.submit(frame)") < read_source.index(
        "self.yolo_worker.latest_persons()"
    )
    assert read_source.index("detect_candidate_face_bbox") < read_source.index(
        "self.tracker.update(persons, legacy.FACE_AREA_THRESHOLD, now)"
    )
    assert read_source.index("cropped_display = cropped_bgr.copy()") < read_source.index(
        "draw_face_landmarks_manual"
    )
    assert "face_only_crop = cropped_bgr[y1:y2, x1:x2]" in read_source
    assert "self.hand_gesture.update(\n                    cropped_bgr" in read_source
    assert "detect_pose_landmarks" not in read_source
    assert "pose_landmarker" not in inspect.getsource(camera.OpenCVCameraAdapter)
    assert "str(inference_imgsz)" in worker_source


def test_runtime_source_has_no_old_project_reference():
    root = Path(load_config(CONFIG)["agent_root"])
    forbidden = ("test_workspacce/Bangboo_Rule_Based_Agent-Head_with_sim",
                 "ts_sp/Bangboo_Rule_Based_Agent-Head_with_sim")
    for path in (root / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not any(value in text for value in forbidden)


def test_asr_metadata_and_utterance_segmentation():
    raw = "<|zh|><|HAPPY|><|Speech|><|woitn|>你好邦布"
    assert extract_emotion(raw) == "happy"
    assert detect_keyword("你好，邦布") == "bangboo"
    assert classify_intent("请停止", "stop") == ("none", 0.0)

    segmenter = UtteranceSegmenter(16000, 20, 40, 0.04, 1.0)
    silence = np.zeros(320, dtype="<i2").tobytes()
    speech = np.full(320, 2000, dtype="<i2").tobytes()
    assert segmenter.update(silence, False) is None
    assert segmenter.update(speech, True) is None
    result = segmenter.update(silence, False)
    assert result is not None
    assert result.dtype == np.float32
    assert len(result) == 960
