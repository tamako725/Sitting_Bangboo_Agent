from __future__ import annotations

from copy import deepcopy
import ipaddress
import math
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
    remote = config.get("remote_vision_input")
    if remote is not None:
        snapshot = Path(remote["snapshot"]).expanduser()
        remote["snapshot"] = str(
            (root / snapshot).resolve() if not snapshot.is_absolute() else snapshot.resolve()
        )
    remote_audio = config.get("remote_audio_input")
    if remote_audio is not None:
        snapshot = Path(remote_audio["snapshot"]).expanduser()
        remote_audio["snapshot"] = str(
            (root / snapshot).resolve() if not snapshot.is_absolute() else snapshot.resolve()
        )
    model_fields = {
        "camera": (
            "yolo_model",
            "face_landmarker_model",
            "gesture_recognizer_model",
            "hsemotion_model",
        ),
        "audio_input": ("asr_model", "intent_model"),
    }
    for section, names in model_fields.items():
        for name in names:
            model = Path(config[section][name]).expanduser()
            config[section][name] = str(
                (root / model).resolve() if not model.is_absolute() else model.resolve()
            )
    config["config_path"] = str(config_path)
    config["agent_root"] = str(root)
    return config


def validate_runtime_config(config: dict) -> None:
    remote = config.get("remote_vision_input", {})
    remote_enabled = bool(remote.get("enabled", False))
    if remote_enabled and bool(config["camera"].get("enabled", False)):
        raise ValueError(
            "remote_vision_input and camera cannot both be enabled as B-line authorities"
        )
    if remote_enabled and not bool(config["api"].get("enabled", False)):
        raise ValueError("remote_vision_input requires the Agent API to be enabled")
    if remote_enabled:
        ttl = float(remote.get("vision_ttl_seconds", 0.5))
        maximum = int(remote.get("max_body_bytes", 262144))
        retired = int(remote.get("retired_session_cache", 8))
        if not math.isfinite(ttl) or ttl <= 0.0:
            raise ValueError("remote_vision_input.vision_ttl_seconds must be positive")
        if maximum < 1 or maximum > 16 * 1024 * 1024:
            raise ValueError(
                "remote_vision_input.max_body_bytes must be between 1 and 16777216"
            )
        if retired < 1 or retired > 1024:
            raise ValueError(
                "remote_vision_input.retired_session_cache must be between 1 and 1024"
            )
    remote_audio = config.get("remote_audio_input", {})
    remote_audio_enabled = bool(remote_audio.get("enabled", False))
    if remote_audio_enabled and bool(config["audio_input"].get("enabled", False)):
        raise ValueError(
            "remote_audio_input and audio_input cannot both be enabled as C-line authorities"
        )
    if remote_audio_enabled:
        host = str(remote_audio.get("host", ""))
        try:
            address = ipaddress.ip_address(host)
        except ValueError as error:
            raise ValueError("remote_audio_input.host must be a literal IP address") from error
        if address.is_unspecified:
            raise ValueError("remote_audio_input.host must not be a wildcard address")
        if int(remote_audio.get("port", 0)) != 8879:
            raise ValueError("remote_audio_input.port must be 8879")
        maximum = int(remote_audio.get("max_body_bytes", 65536))
        retired = int(remote_audio.get("retired_session_cache", 8))
        if maximum < 1024 or maximum > 16 * 1024 * 1024:
            raise ValueError(
                "remote_audio_input.max_body_bytes must be between 1024 and 16777216"
            )
        if retired < 1 or retired > 1024:
            raise ValueError(
                "remote_audio_input.retired_session_cache must be between 1 and 1024"
            )


def with_runtime_overrides(config: dict, *, enable_hardware: bool = False,
                           no_camera: bool = False, no_audio: bool = False,
                           no_api: bool = False, physical_simulation: bool = False,
                           physical_gpio: bool = False) -> dict:
    result = deepcopy(config)
    if enable_hardware:
        result["output"]["enabled"] = True
    if no_camera:
        result["camera"]["enabled"] = False
    if no_audio:
        result["audio_input"]["enabled"] = False
        if "remote_audio_input" in result:
            result["remote_audio_input"]["enabled"] = False
    if no_api:
        result["api"]["enabled"] = False
    if physical_simulation and physical_gpio:
        result["physical_input"].update({
            "enabled": True,
            "backend": "raspberry_pi_gpio_and_ros2_simulation",
            "publish_fps": 50.0,
        })
    elif physical_simulation:
        result["physical_input"].update({
            "enabled": True,
            "backend": "ros2_simulation",
            "publish_fps": 20.0,
        })
    elif physical_gpio:
        result["physical_input"].update({
            "enabled": True,
            "backend": "raspberry_pi_gpio",
            "publish_fps": 50.0,
        })
    validate_runtime_config(result)
    return result
