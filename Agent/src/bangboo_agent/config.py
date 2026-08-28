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
        for field in ("frame_clock_socket", "frame_clock_snapshot"):
            clock_value = remote.get(field)
            if clock_value:
                clock_path = Path(clock_value).expanduser()
                remote[field] = str(
                    (root / clock_path).resolve()
                    if not clock_path.is_absolute()
                    else clock_path.resolve()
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
    realtime = config.get("realtime", {})
    if bool(realtime.get("enabled", False)):
        for name in ("ear_output", "physical_output"):
            cpu = int(realtime.get(f"{name}_cpu", -1))
            policy = str(realtime.get(f"{name}_policy", "")).lower()
            priority = int(realtime.get(f"{name}_priority", 0))
            if cpu < 0:
                raise ValueError(f"realtime.{name}_cpu must be non-negative")
            if policy != "rr":
                raise ValueError(f"realtime.{name}_policy must be rr")
            if priority < 1 or priority > 80:
                raise ValueError(
                    f"realtime.{name}_priority must be between 1 and 80"
                )
        preheat_cpu = int(realtime.get("preheat_cpu", -1))
        preheat_nice = int(realtime.get("preheat_nice", 10))
        if preheat_cpu < 0:
            raise ValueError("realtime.preheat_cpu must be non-negative")
        if preheat_nice < 0 or preheat_nice > 19:
            raise ValueError("realtime.preheat_nice must be between 0 and 19")
        if int(realtime["ear_output_priority"]) <= int(
            realtime["physical_output_priority"]
        ):
            raise ValueError(
                "realtime.ear_output_priority must exceed physical_output_priority"
            )
    neck_tracking = config.get("physical_input", {}).get(
        "neck_tracking_error", {}
    )
    if bool(neck_tracking.get("enabled", False)):
        enter_degrees = float(neck_tracking.get("enter_degrees", 4.0))
        exit_degrees = float(neck_tracking.get("exit_degrees", 3.0))
        window_seconds = float(neck_tracking.get("window_seconds", 1.0))
        activation_seconds = float(
            neck_tracking.get("activation_seconds", 0.4)
        )
        minimum_direction_reversals = int(
            neck_tracking.get("minimum_direction_reversals", 2)
        )
        reversal_excursion_degrees = float(
            neck_tracking.get("reversal_excursion_degrees", 1.0)
        )
        feedback_ttl = float(
            neck_tracking.get("feedback_ttl_seconds", 0.2)
        )
        publish_fps = float(neck_tracking.get("publish_fps", 20.0))
        if not math.isfinite(enter_degrees) or enter_degrees <= 0.0:
            raise ValueError(
                "physical_input.neck_tracking_error.enter_degrees must be positive"
            )
        if (
            not math.isfinite(exit_degrees)
            or exit_degrees < 0.0
            or exit_degrees >= enter_degrees
        ):
            raise ValueError(
                "physical_input.neck_tracking_error.exit_degrees must be "
                "non-negative and below enter_degrees"
            )
        if not math.isfinite(feedback_ttl) or feedback_ttl <= 0.0:
            raise ValueError(
                "physical_input.neck_tracking_error.feedback_ttl_seconds must be positive"
            )
        if not math.isfinite(activation_seconds) or activation_seconds <= 0.0:
            raise ValueError(
                "physical_input.neck_tracking_error.activation_seconds must be positive"
            )
        if not math.isfinite(window_seconds) or window_seconds <= 0.0:
            raise ValueError(
                "physical_input.neck_tracking_error.window_seconds must be positive"
            )
        if minimum_direction_reversals < 1:
            raise ValueError(
                "physical_input.neck_tracking_error.minimum_direction_reversals "
                "must be positive"
            )
        if (
            not math.isfinite(reversal_excursion_degrees)
            or reversal_excursion_degrees <= 0.0
        ):
            raise ValueError(
                "physical_input.neck_tracking_error.reversal_excursion_degrees "
                "must be positive"
            )
        if not math.isfinite(publish_fps) or publish_fps <= 0.0:
            raise ValueError(
                "physical_input.neck_tracking_error.publish_fps must be positive"
            )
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
        frame_age = float(remote.get("frame_timestamp_max_age_seconds", 0.75))
        future_tolerance = float(
            remote.get("frame_timestamp_future_tolerance_seconds", 0.05)
        )
        clock_history = float(remote.get("frame_clock_history_seconds", 8.0))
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
        if not math.isfinite(frame_age) or frame_age <= 0.0:
            raise ValueError(
                "remote_vision_input.frame_timestamp_max_age_seconds must be positive"
            )
        if not math.isfinite(future_tolerance) or future_tolerance < 0.0:
            raise ValueError(
                "remote_vision_input.frame_timestamp_future_tolerance_seconds must be non-negative"
            )
        if not math.isfinite(clock_history) or clock_history <= 0.0:
            raise ValueError(
                "remote_vision_input.frame_clock_history_seconds must be positive"
            )
        if bool(remote.get("require_frame_timestamp", False)) and not (
            remote.get("frame_clock_socket") or remote.get("frame_clock_snapshot")
        ):
            raise ValueError(
                "remote_vision_input requires frame_clock_socket when frame timestamps are required"
            )
    face_tracking = config.get("face_tracking", {})
    if bool(face_tracking.get("actual_pose_feedback_enabled", False)):
        history_seconds = float(
            face_tracking.get("actual_pose_history_seconds", 5.0)
        )
        interpolation_gap = float(
            face_tracking.get("actual_pose_max_interpolation_gap_seconds", 0.05)
        )
        clock_tolerance = float(
            face_tracking.get("actual_pose_clock_tolerance_seconds", 1.0)
        )
        topic = str(face_tracking.get("actual_pose_topic", ""))
        if not topic.startswith("/"):
            raise ValueError("face_tracking.actual_pose_topic must be absolute")
        if not math.isfinite(history_seconds) or history_seconds <= 0.0:
            raise ValueError(
                "face_tracking.actual_pose_history_seconds must be positive"
            )
        if not math.isfinite(interpolation_gap) or interpolation_gap <= 0.0:
            raise ValueError(
                "face_tracking.actual_pose_max_interpolation_gap_seconds must be positive"
            )
        if not math.isfinite(clock_tolerance) or clock_tolerance <= 0.0:
            raise ValueError(
                "face_tracking.actual_pose_clock_tolerance_seconds must be positive"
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
        if "realtime" in result:
            result["realtime"]["enabled"] = True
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
