from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tomllib

from .character import load_character_profile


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
            "face_landmarker_model",
            "gesture_recognizer_model",
            "hsemotion_model",
        ),
        "audio_input": (
            "asr_online_model",
            "asr_hotword_model",
            "intent_model",
        ),
        "user_library": ("arcface_model_dir",),
    }
    for section, names in model_fields.items():
        for name in names:
            model = Path(config[section][name]).expanduser()
            config[section][name] = str(
                (root / model).resolve() if not model.is_absolute() else model.resolve()
            )
    character = config.get("character")
    if not isinstance(character, dict):
        raise ValueError("[character] configuration is required")
    character_root = Path(character.get("root", "characters")).expanduser()
    character_root = (
        root / character_root if not character_root.is_absolute() else character_root
    ).resolve()
    character_id = str(character.get("id", "eous"))
    character["root"] = str(character_root)
    character["profile"] = load_character_profile(character_root, character_id)
    config["config_path"] = str(config_path)
    config["agent_root"] = str(root)
    return config


def with_runtime_overrides(config: dict, *, enable_hardware: bool = False,
                           no_camera: bool = False, no_audio: bool = False,
                           no_api: bool = False, physical_simulation: bool = False,
                           physical_gpio: bool = False,
                           character_id: str | None = None) -> dict:
    result = deepcopy(config)
    if character_id is not None:
        result["character"]["id"] = character_id
        result["character"]["profile"] = load_character_profile(
            result["character"]["root"], character_id
        )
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
    if physical_gpio:
        result["physical_input"].update({
            "enabled": True,
            "backend": "raspberry_pi_gpio",
            "publish_fps": 50.0,
        })
    return result
