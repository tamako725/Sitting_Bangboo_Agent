from __future__ import annotations

import inspect
import math
from pathlib import Path
from http.server import ThreadingHTTPServer
import json
import threading
import time
from urllib.request import urlopen

import numpy as np

from bangboo_agent.config import load_config, with_runtime_overrides
from bangboo_agent.adapters.physical import simulation_payload_to_state
from bangboo_agent.api import StateApiHandler
from bangboo_agent.adapters.audio import AdaptiveAudioFeatures
from bangboo_agent.asr import (UtteranceSegmenter, classify_intent, detect_keyword,
                               extract_emotion)
from bangboo_agent.decision import RuleEngine
from bangboo_agent.legacy_decision import action_code_to_audio_id
from bangboo_agent.motion import (ActionLibrary, JOINT_LIMITS, MotionPlayer,
                                  expression_frame, load_bvh, validate_expression_mapping)
from bangboo_agent.output_service import physical_targets


CONFIG = Path(__file__).parents[1] / "config" / "agent.toml"


def _snapshot(*, vision=None, audio=None, physical=None, sequence=1):
    def line(data):
        return {"available": True, "stale": False, "age_seconds": 0.0, "data": data or {}}
    return {"sequence": sequence, "lines": {
        "B": line(vision), "C": line(audio), "D": line(physical),
    }}


def test_paths_resolve_outside_agent_but_action_library_is_not_copied():
    config = load_config(CONFIG)
    assert Path(config["paths"]["action_library"]).name == "动作集"
    assert Path(config["paths"]["runtime"]).parent.name == "Agent"
    assert not any(Path(config["agent_root"]).rglob("*.bvh"))


def test_all_bvh_and_expression_assets_are_valid():
    config = load_config(CONFIG)
    library = ActionLibrary(config["paths"]["action_library"])
    assert len(library.actions) == 32
    assert sum(len(item.motions) for item in library.actions.values()) == 51
    for assets in library.actions.values():
        for path in assets.motions:
            motion = library.motion(path)
            assert motion["targets"].shape[1] == 7
            assert np.isfinite(motion["targets"]).all()
            assert np.all(motion["targets"] >= JOINT_LIMITS[:, 0])
            assert np.all(motion["targets"] <= JOINT_LIMITS[:, 1])
        if assets.emote_mapping:
            assert validate_expression_mapping(assets, library.mapping(assets.emote_mapping)) == []


def test_decision_audio_ids_match_action_music_assets():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    for code, assets in library.actions.items():
        expected = int(assets.music[0].stem) if assets.music else None
        assert action_code_to_audio_id(code) == expected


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
    frame = expression_frame(library, sample)
    assert frame is not None and frame.is_file()
    assert "M4U0I0E0/EMOTE" in frame.as_posix()


def test_m3_front_and_back_touch_select_mutually_exclusive_clips():
    library = ActionLibrary(load_config(CONFIG)["paths"]["action_library"])
    player = MotionPlayer(library, blend_seconds=0.0)
    player.request("M3U0I0E0", 10.0, "front")
    front = player.sample(10.2)
    assert front["phase"] == "front" and "正面" in front["motion_path"]
    assert expression_frame(library, front).is_file()

    player.request("M3U0I0E0", 10.3, "back")
    back = player.sample(10.5)
    assert back["phase"] == "back" and "背面" in back["motion_path"]
    assert expression_frame(library, back).is_file()


def test_ros2_output_leaves_signals_to_supervisor():
    import bangboo_agent.output_service as output_service

    source = inspect.getsource(output_service.Ros2Publisher)
    assert "signal_handler_options=SignalHandlerOptions.NO" in source
    assert "rclpy.ok(context=self.node.context)" in source


def test_physical_output_order_signs_units_and_limits():
    joints = np.array([0.2, -0.3, 0.4, 0.1, -0.2, 0.3, -0.2])
    result = physical_targets(joints, 0.08)
    assert result["body_payload"] == "-0.400000 0.300000 -0.200000"
    assert math.isclose(result["ears"]["left_pitch"], -math.degrees(0.1))
    assert math.isclose(result["ears"]["left_roll"], -math.degrees(0.2))
    assert math.isclose(result["ears"]["right_pitch"], math.degrees(0.3))
    assert math.isclose(result["ears"]["right_roll"], -math.degrees(0.2))
    assert result["ear_payload"].endswith(" 0.08")
    limited = physical_targets(np.array([0, 0, 0, 0, 0, 0, 1.0]), 0.08)
    assert math.isclose(limited["ears"]["right_roll"], 19.775391)


def test_safety_is_immediate_and_m2_requires_hold():
    config = load_config(CONFIG)["decision"]
    engine = RuleEngine(config)
    audio = {"state": {"speech_detected": True, "semantic_intent": "none"}, "event_counters": {}}
    vision = {"person_present": True, "primary_user_detected": True, "eye_contact": True,
              "gesture": "none", "distance_trend": "stable", "distance_level": "near"}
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
                        "touch_area": "head_front", "duration_ms": 100, "force": 0.0},
        "physical_state": {"physical_state": "neutral"},
        "safety_state": {"is_triggered": False},
    }
    front = engine.update(_snapshot(physical=front_touch), 10.0)
    assert front["action_code"] == "M3U0I0E0"
    assert front["touch_area"] == "head_front" and front["motion_variant"] == "front"

    back_touch = {**front_touch, "touch_state": {**front_touch["touch_state"],
                                                   "touch_area": "head_back", "force": 0.65}}
    back = engine.update(_snapshot(physical=back_touch), 10.1)
    assert back["touch_area"] == "head_back" and back["touch_force"] == 0.65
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


def test_eui_uses_original_per_update_pursuit_at_configured_10hz():
    config = load_config(CONFIG)["decision"]
    state = _snapshot(vision={"person_present": True, "primary_user_detected": True,
                              "eye_contact": True, "gesture": "none",
                              "distance_trend": "stable", "distance_level": "near"})
    engine = RuleEngine(config)
    result = None
    for index in range(21):
        result = engine.update(state, 1.0 + index * 0.1)
    assert result is not None
    assert result["E"] == 36.0 and result["U"] == 15.0
    assert result["I"] == 45.1


def test_sleep_bridge_finishes_instead_of_reinserting_forever():
    engine = RuleEngine(load_config(CONFIG)["decision"])
    state = _snapshot()
    result = None
    for index in range(40):
        result = engine.update(state, 1.0 + index * 0.1)
    assert result["action_code"] == "M4U0I0E0"


def test_coordinator_has_no_decision_dependency_or_decision_file_writer():
    import bangboo_agent.coordinator as coordinator

    source = inspect.getsource(coordinator)
    assert "decision_snapshot.json" not in source
    assert "RuleEngine" not in source


def test_read_only_state_api(tmp_path):
    snapshot = {"monotonic_at": time.monotonic(), "hardware_enabled": False}
    (tmp_path / "output_snapshot.json").write_text(json.dumps(snapshot), encoding="utf-8")
    server = ThreadingHTTPServer(("127.0.0.1", 0), StateApiHandler)
    server.runtime = tmp_path
    server.asset_summary = {"M4U0I0E0": {"playable": True}}
    server.video_lock = threading.Lock()
    server.video_frame = b"\xff\xd8test\xff\xd9"
    server.video_captured_at = time.time()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/healthz", timeout=2) as response:
            assert json.load(response)["ok"] is True
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/v1/actions", timeout=2) as response:
            assert json.load(response)["actions"]["M4U0I0E0"]["playable"] is True
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/v1/vision-frame", timeout=2) as response:
            assert response.headers.get_content_type() == "image/jpeg"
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


def test_all_legacy_recognition_models_are_local_and_independent():
    config = load_config(CONFIG)
    paths = [
        Path(config["camera"]["yolo_model"]),
        Path(config["camera"]["face_landmarker_model"]),
        Path(config["camera"]["pose_landmarker_model"]),
        Path(config["audio_input"]["intent_model"]) / "model.safetensors",
        Path(config["audio_input"]["asr_model"]) / "model.pt",
        Path(config["agent_root"]) / "models/deepface/.deepface/weights/facial_expression_model_weights.h5",
    ]
    assert all(path.is_file() and not path.is_symlink() for path in paths)
    assert all(Path(config["agent_root"]) in path.parents for path in paths)
    assert paths[0].stat().st_size > 6_000_000
    assert paths[3].stat().st_size > 90_000_000
    assert paths[4].stat().st_size > 900_000_000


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
    assert read_source.index("draw_face_landmarks_manual") < read_source.index(
        "self.emotion.maybe_update"
    )
    assert read_source.index("self.emotion.maybe_update") < read_source.index(
        "detect_pose_landmarks"
    )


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
    assert classify_intent("请停止", "stop") == ("command_stop", 0.99)

    segmenter = UtteranceSegmenter(16000, 20, 40, 0.04, 1.0)
    silence = np.zeros(320, dtype="<i2").tobytes()
    speech = np.full(320, 2000, dtype="<i2").tobytes()
    assert segmenter.update(silence, False) is None
    assert segmenter.update(speech, True) is None
    result = segmenter.update(silence, False)
    assert result is not None
    assert result.dtype == np.float32
    assert len(result) == 960
