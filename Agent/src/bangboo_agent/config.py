from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tomllib


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "agent.toml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    root = config_path.parent.parent
    for name in ("action_library", "runtime", "user_library"):
        value = Path(config["paths"][name]).expanduser()
        config["paths"][name] = str((root / value).resolve() if not value.is_absolute() else value.resolve())
    model_fields = {
        "camera": (
            "yolo_model",
            "face_detector_model",
            "face_landmarker_engine",
            "face_landmarker_model",
            "gesture_recognizer_model",
            "hand_detector_engine",
            "hand_landmarker_engine",
            "gesture_embedder_engine",
            "gesture_classifier_engine",
            "hsemotion_model",
        ),
        "audio_input": (
            "asr_model",
            "asr_online_model",
            "asr_hotword_model",
            "asr_tensorrt_engine",
            "intent_model",
        ),
        "user_library": ("arcface_model_dir",),
    }
    for section, names in model_fields.items():
        for name in names:
            if not config.get(section, {}).get(name):
                continue
            model = Path(config[section][name]).expanduser()
            config[section][name] = str(
                (root / model).resolve() if not model.is_absolute() else model.resolve()
            )
    remote_vision = config.get("remote_vision_output", {})
    if remote_vision.get("snapshot"):
        snapshot = Path(remote_vision["snapshot"]).expanduser()
        remote_vision["snapshot"] = str(
            (root / snapshot).resolve() if not snapshot.is_absolute() else snapshot.resolve()
        )
    remote_audio_input = config.get("remote_audio_input", {})
    if remote_audio_input.get("snapshot"):
        snapshot = Path(remote_audio_input["snapshot"]).expanduser()
        remote_audio_input["snapshot"] = str(
            (root / snapshot).resolve() if not snapshot.is_absolute() else snapshot.resolve()
        )
    config["config_path"] = str(config_path)
    config["agent_root"] = str(root)
    return config


def with_runtime_overrides(config: dict, *, enable_hardware: bool = False,
                           no_camera: bool = False, no_audio: bool = False,
                           no_api: bool = False, physical_simulation: bool = False,
                           audio_only: bool = False) -> dict:
    result = deepcopy(config)
    if enable_hardware:
        result["output"]["enabled"] = True
    if no_camera:
        result["camera"]["enabled"] = False
    if no_audio:
        result["audio_input"]["enabled"] = False
    if no_api:
        result["api"]["enabled"] = False
    if physical_simulation:
        result["physical_input"].update({
            "enabled": True,
            "backend": "ros2_simulation",
            "publish_fps": 20.0,
        })
    if audio_only:
        result["_audio_only"] = True
    return result
