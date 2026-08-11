from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np

from .face_attention import EyeGazeController, FaceAttentionController
from .motion import (
    ACTION_PATTERN,
    RANGE_PATTERN,
    ActionLibrary,
    HeadAngularVelocityLimiter,
    JOINT_NAMES,
    MotionPlayer,
    authored_head_angular_speed_statistics,
    display_frame,
)
from .state_io import ChangeAwareWriter, read_json
from .touch_interaction import TouchInteractionController


BODY_LIMITS = {"yaw": (-0.70, 0.70), "roll": (-0.54, 0.54), "pitch": (-0.40, 0.50)}
EAR_NEUTRALS = {
    "left_roll": 0.09, "left_pitch": -3.31,
    "right_roll": 4.74, "right_pitch": -5.80,
}
EAR_LIMITS = {
    "left_roll": (-13.23, 25.09), "left_pitch": (-45.00, 29.02),
    "right_roll": (-20.26, 11.22), "right_pitch": (-44.91, 29.22),
}
AUDIO_TIMING_RELATIVE_PATH = Path("网页仿真") / "audio-timing.json"
AUDIO_RETRIGGER_COOLDOWN_SECONDS = 5.0


def load_audio_timing(action_root: str | Path) -> dict[str, dict]:
    """Load and validate the action-frame audio rules shared with the web reviewer."""
    path = Path(action_root).resolve() / AUDIO_TIMING_RELATIVE_PATH
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    rules = value.get("rules") if isinstance(value, dict) else None
    if not isinstance(rules, dict):
        raise ValueError(f"{path}: rules must be an object")
    normalized = {}
    for code, rule in rules.items():
        if not isinstance(code, str) or not ACTION_PATTERN.fullmatch(code):
            raise ValueError(f"{path}: invalid action code {code!r}")
        if not isinstance(rule, dict):
            raise ValueError(f"{path}: {code} rule must be an object")
        enabled = rule.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"{path}: {code}.enabled must be boolean")
        timing_specified = "start_frame" in rule
        start_frame = rule.get("start_frame", 0)
        if type(start_frame) is not int or start_frame < 0:
            raise ValueError(f"{path}: {code}.start_frame must be a non-negative integer")
        if not enabled and timing_specified:
            raise ValueError(f"{path}: {code} cannot disable audio and define start_frame")
        trigger_action = rule.get("trigger_action")
        if trigger_action is not None:
            if not isinstance(trigger_action, str) or not ACTION_PATTERN.fullmatch(trigger_action):
                raise ValueError(f"{path}: {code}.trigger_action must be an action code")
            if not timing_specified:
                raise ValueError(
                    f"{path}: {code}.trigger_action requires start_frame")
        normalized_rule = {
            "enabled": enabled,
            "start_frame": start_frame,
            "timing_specified": timing_specified,
        }
        if trigger_action is not None:
            normalized_rule["trigger_action"] = trigger_action
        normalized[code] = normalized_rule
    return normalized


def action_frame(sample: dict) -> int:
    """Convert a MotionPlayer clip-local frame into the document's action frame."""
    local_frame = max(0, int(sample.get("frame", 0) or 0))
    motion_path = sample.get("motion_path")
    if not motion_path:
        return local_frame
    match = RANGE_PATTERN.search(Path(str(motion_path)).stem)
    return (int(match.group(1)) if match else 0) + local_frame


class ActionAudioTrigger:
    """Issue speaker commands while preventing rapid replays of the same audio."""

    def __init__(
        self,
        rules: dict[str, dict],
        retrigger_cooldown_seconds: float = AUDIO_RETRIGGER_COOLDOWN_SECONDS,
    ):
        self.rules = rules
        self.retrigger_cooldown_seconds = max(0.0, float(retrigger_cooldown_seconds))
        self._initialized = False
        self._action_key = None
        self._handled = False
        self._triggered = False
        self._suppressed = False
        self._last_triggered_by_audio: dict[str, float] = {}

    def update(
        self,
        sample: dict,
        audio: Path | None,
        *,
        now: float | None = None,
    ) -> tuple[str | None, dict]:
        now = time.monotonic() if now is None else float(now)
        code = sample.get("code")
        audio_code = sample.get("audio_code") or code
        action_key = (code, sample.get("variant"), audio_code)
        changed = not self._initialized or action_key != self._action_key
        if changed:
            self._initialized = True
            self._action_key = action_key
            self._handled = False
            self._triggered = False
            self._suppressed = False

        rule = self.rules.get(audio_code, {})
        trigger_action = rule.get("trigger_action", audio_code)
        document_enabled = bool(rule.get("enabled", True))
        trigger_action_active = code == trigger_action
        start_frame = int(rule.get("start_frame", 0))
        current_frame = action_frame(sample)
        command = None
        if (audio is not None and document_enabled and trigger_action_active
                and not self._handled and current_frame >= start_frame):
            self._handled = True
            audio_key = str(audio.resolve())
            last_triggered_at = self._last_triggered_by_audio.get(audio_key)
            if (last_triggered_at is None
                    or now - last_triggered_at >= self.retrigger_cooldown_seconds):
                command = f"play {audio}"
                self._triggered = True
                self._last_triggered_by_audio[audio_key] = now
            else:
                self._suppressed = True
        elif changed:
            command = "stop"

        if audio is None or not document_enabled:
            status = "silent"
        elif self._triggered:
            status = "triggered"
        elif self._suppressed:
            status = "cooldown"
        else:
            status = "waiting"
        return command, {
            "status": status,
            "action_frame": current_frame,
            "start_frame": start_frame,
            "timing_specified": bool(rule.get("timing_specified", False)),
            "document_enabled": document_enabled,
            "triggered": self._triggered,
        }


def _clamp(value: float, limits: tuple[float, float]) -> float:
    return min(max(float(value), limits[0]), limits[1])


def physical_targets(joints: np.ndarray, ear_transition_seconds: float) -> dict:
    raw = dict(zip(JOINT_NAMES, map(float, joints)))
    body = {
        "yaw": _clamp(-raw["yaw_link"], BODY_LIMITS["yaw"]),
        "roll": _clamp(-raw["roll_link"], BODY_LIMITS["roll"]),
        "pitch": _clamp(-raw["pitch_link"], BODY_LIMITS["pitch"]),
    }
    ear_offsets = {
        "left_roll": math.degrees(raw["leftear_roll_link"]),
        "left_pitch": -math.degrees(raw["leftear_pitch_link"]),
        "right_roll": math.degrees(raw["rightear_roll_link"]),
        "right_pitch": math.degrees(raw["rightear_pitch_link"]),
    }
    ears = {
        name: _clamp(EAR_NEUTRALS[name] + ear_offsets[name], EAR_LIMITS[name])
        for name in ("left_roll", "left_pitch", "right_roll", "right_pitch")
    }
    body_payload = f"{body['yaw']:.6f} {body['roll']:.6f} {body['pitch']:.6f}"
    ear_payload = " ".join(f"{ears[name]:.3f}" for name in
                           ("left_roll", "left_pitch", "right_roll", "right_pitch"))
    ear_payload += f" {ear_transition_seconds:.2f}"
    return {"raw_joints_rad": raw, "body": body, "ear_offsets": ear_offsets, "ears": ears,
            "body_payload": body_payload, "ear_payload": ear_payload}


def display_command(display: dict | None) -> str | None:
    if not display:
        return None
    if display.get("type") == "image":
        return f"image {display['path']}"
    if display.get("type") == "lottie":
        return f"lottie {display['path']} {int(display['frame'])}"
    raise ValueError(f"unsupported display type: {display.get('type')!r}")


def display_snapshot(display: dict | None) -> dict | None:
    if not display:
        return None
    value = dict(display)
    value["path"] = str(value["path"])
    return value


def gaze_command(gaze: dict | None) -> str:
    """Encode independent per-eye offsets as face-canvas pixel coordinates."""
    gaze = gaze or {}

    def fixed(name: str) -> str:
        value = float(gaze.get(name, 0.0))
        if not math.isfinite(value):
            value = 0.0
        if abs(value) < 0.0005:
            value = 0.0
        return f"{value:.3f}"

    return "gaze " + " ".join(
        fixed(name) for name in ("left_x", "left_y", "right_x", "right_y")
    )


class Ros2Publisher:
    def __init__(self, config: dict):
        import rclpy
        from rclpy.node import Node
        from rclpy.signals import SignalHandlerOptions
        from std_msgs.msg import String

        self.rclpy, self.String = rclpy, String
        # The supervisor owns SIGINT/SIGTERM.  If rclpy installs handlers in
        # this child, Ctrl+C invalidates the context before the shared stop
        # event reaches the publishing loop.
        rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        self.node = Node("bangboo_agent_physical_output")
        self.publishers = {
            "body": self.node.create_publisher(String, config["body_topic"], 10),
            "body_control": self.node.create_publisher(
                String, config.get("body_control_topic", "/body_control/test_command"), 10),
            "ears": self.node.create_publisher(String, config["ear_topic"], 10),
            "display": self.node.create_publisher(String, config["display_topic"], 2),
            "gaze": self.node.create_publisher(String, config["gaze_topic"], 2),
            "speaker": self.node.create_publisher(String, config["speaker_topic"], 2),
        }

    def send(self, channel: str, value: str) -> bool:
        if not self.rclpy.ok(context=self.node.context):
            return False
        message = self.String(); message.data = value
        self.publishers[channel].publish(message)
        return True

    def spin(self) -> None:
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def close(self) -> None:
        self.node.destroy_node()
        if self.rclpy.ok(context=self.node.context):
            self.rclpy.shutdown(context=self.node.context)


def output_worker(config: dict, stop_event) -> None:
    output_config = config["output"]
    face_tracking_config = config.get("face_tracking", {})
    touch_interaction_config = config.get("touch_interaction", {})
    library = ActionLibrary(config["paths"]["action_library"])
    audio_trigger = ActionAudioTrigger(load_audio_timing(library.root))
    # Pay parsing cost once before the real-time loop; action switches then only
    # change array indices and cannot stall a 100 Hz motor stream.
    for source_id in library.catalog_source_ids():
        library.catalog_source(source_id)
    for assets in library.actions.values():
        for path in assets.motions:
            library.motion(path)
        if assets.emote_mapping and not assets.emote_catalog:
            library.mapping(assets.emote_mapping)
        if assets.emote_lottie:
            library.lottie(assets.emote_lottie)
    player = MotionPlayer(
        library, float(output_config["motion_blend_seconds"]),
        idle_overlay_enabled=bool(output_config.get("idle_overlay_enabled", False)),
        idle_mix_ratio=float(output_config.get("idle_overlay_mix_ratio", 0.5)),
        stationary_speed_threshold_degrees=float(
            output_config.get("stationary_speed_threshold_degrees", 5.0)),
        stationary_exit_speed_threshold_degrees=float(
            output_config.get("stationary_exit_speed_threshold_degrees", 8.0)),
        stationary_min_seconds=float(output_config.get("stationary_min_seconds", 0.5)),
        stationary_blend_seconds=float(output_config.get("stationary_blend_seconds", 0.2)),
        idle_loop_seam_seconds=float(output_config.get("idle_loop_seam_seconds", 0.2)),
        environment_motion_variation_enabled=bool(
            output_config.get("environment_motion_variation_enabled", False)
        ),
        environment_yaw_scale_min=float(
            output_config.get("environment_yaw_scale_min", 0.85)
        ),
        environment_yaw_scale_max=float(
            output_config.get("environment_yaw_scale_max", 1.15)
        ),
        environment_yaw_limit_degrees=float(
            output_config.get("environment_yaw_limit_degrees", 30.0)
        ),
    )
    update_fps = float(output_config["update_fps"])
    period = 1.0 / update_fps
    head_velocity_limiter = HeadAngularVelocityLimiter(
        max_speed_degrees_per_second=float(
            output_config["head_max_angular_speed_degrees_per_second"]
        ),
        nominal_step_seconds=period,
        max_step_seconds=float(
            output_config["head_velocity_limit_max_step_seconds"]
        ),
        authored_statistics=authored_head_angular_speed_statistics(library),
    )
    face_attention = FaceAttentionController(face_tracking_config)
    eye_gaze = EyeGazeController(face_tracking_config)
    touch_interaction = TouchInteractionController(touch_interaction_config)
    publisher = Ros2Publisher(output_config) if output_config["enabled"] else None
    runtime = Path(config["paths"]["runtime"])
    decision_path = runtime / "decision_snapshot.json"
    perception_path = runtime / "perception_snapshot.json"
    writer = ChangeAwareWriter(runtime / "output_snapshot.json", 0.5)
    ear_period = 1.0 / float(output_config["ear_publish_fps"])
    display_period = 1.0 / float(output_config["display_publish_fps"])
    gaze_period = 1.0 / float(output_config.get("gaze_publish_fps", 30.0))
    next_ear = next_display = next_gaze = 0.0
    filtered_ears = None
    filtered_at = time.monotonic()
    last_action = last_display = None
    next_body_arm_retry = 0.0
    decision = {}
    perception = {}
    next_decision_read = 0.0
    next_perception_read = 0.0
    next_snapshot = 0.0
    try:
        while not stop_event.is_set():
            started = time.monotonic()
            if started >= next_decision_read:
                decision = read_json(decision_path, {}) or {}
                next_decision_read = started + 0.05
            if started >= next_perception_read:
                perception = read_json(perception_path, {}) or {}
                face_attention.update_from_perception(perception, started)
                next_perception_read = started + float(
                    face_tracking_config.get("perception_poll_seconds", 0.05)
                )
            decision_age = started - float(decision.get("monotonic_at", started))
            requested = decision.get("action_code", "M4U0I0E1")
            requested_variant = decision.get("motion_variant")
            if decision_age > float(output_config["stale_decision_seconds"]):
                requested = "COMMAND_STOP"
                requested_variant = None
            player.request(requested, started, requested_variant)
            sample = player.sample(started)
            attended_joints, face_tracking_state = face_attention.apply(
                sample["joints"],
                sample,
                started,
                touch_area=str(decision.get("touch_area", "none")),
            )
            gaze = eye_gaze.update(face_tracking_state, sample, now=started)
            gaze_payload = gaze_command(gaze)
            interaction_joints, touch_interaction_state = touch_interaction.apply(
                attended_joints,
                sample,
                started,
                touch_area=str(decision.get("touch_area", "none")),
            )
            limited_joints, head_velocity_state = head_velocity_limiter.apply(
                interaction_joints,
                started,
                action_code=sample.get("code"),
            )
            face_attention.commit_output_pose(limited_joints, started)
            player.commit_output_pose(limited_joints)
            targets = physical_targets(
                limited_joints, float(output_config["ear_transition_seconds"])
            )
            dt = max(0.001, min(started - filtered_at, 0.1)); filtered_at = started
            alpha = 1.0 - math.exp(-dt / max(0.001, float(output_config["ear_filter_seconds"])))
            filtered_ears = dict(targets["ears"]) if filtered_ears is None else {
                name: filtered_ears[name] + alpha * (value - filtered_ears[name])
                for name, value in targets["ears"].items()
            }
            targets["ears"] = filtered_ears
            targets["ear_payload"] = " ".join(f"{filtered_ears[name]:.3f}" for name in
                ("left_roll", "left_pitch", "right_roll", "right_pitch")) + \
                f" {float(output_config['ear_transition_seconds']):.2f}"
            display = display_frame(library, sample)
            command = display_command(display)
            audio_code = sample.get("audio_code") or sample.get("code")
            assets = library.actions.get(audio_code)
            audio = assets.music[0] if assets and assets.music else None
            audio_command, audio_timing = audio_trigger.update(sample, audio, now=started)

            if publisher:
                publisher.send("body", targets["body_payload"])
                # Idle output must never arm the motors. A real Agent action
                # retries authorization because volatile ROS messages can be lost.
                if requested not in {
                    "M4U0I0E1", "COMMAND_STOP", "SAFETY_OVERRIDE"
                } and started >= next_body_arm_retry:
                    publisher.send("body_control", "mit_on")
                    next_body_arm_retry = started + float(
                        output_config.get("body_arm_retry_seconds", 0.5)
                    )
                if started >= next_ear:
                    publisher.send("ears", targets["ear_payload"]); next_ear = started + ear_period
                if command and started >= next_display and command != last_display:
                    publisher.send("display", command)
                    last_display = command
                    next_display = started + display_period
                if started >= next_gaze:
                    # The gaze stream intentionally includes repeated zeroes so
                    # a restarted ESP32 cannot retain a stale pupil offset.
                    publisher.send("gaze", gaze_payload)
                    next_gaze = started + gaze_period
                if audio_command:
                    publisher.send("speaker", audio_command)
                if sample.get("code") != last_action:
                    if not display and last_display:
                        publisher.send("display", "clear")
                        last_display = None
                    last_action = sample.get("code")
                publisher.spin()

            display_value = display_snapshot(display)
            legacy_expression = (
                str(display["path"]) if display and display["type"] == "image" else None)
            snapshot = {
                "schema_version": 1,
                "instance_id": config.get("_instance", {}).get("instance_id"),
                "hardware_enabled": bool(publisher),
                "requested_action": requested, "active_action": sample.get("code"),
                "requested_variant": requested_variant, "active_variant": sample.get("variant"),
                "phase": sample["phase"], "frame": sample["frame"], "fps": sample["fps"],
                "motion_path": sample["motion_path"], "expression_path": legacy_expression,
                "display": display_value,
                "audio_path": str(audio) if audio else None,
                "audio_timing": audio_timing,
                "environment_motion": sample["environment_motion"],
                "idle_overlay": {
                    "active": sample["idle_overlay_active"],
                    "mix_weight": round(float(sample["idle_mix_weight"]), 6),
                    "idle_frame": sample["idle_frame"],
                    "source_speed_degrees_per_second": sample[
                        "source_speed_degrees_per_second"],
                    "terminal_hold_active": sample["terminal_hold_active"],
                    "terminal_hold_seconds": round(
                        float(sample["terminal_hold_seconds"]), 3),
                },
                "face_tracking": face_tracking_state,
                "gaze": gaze,
                "touch_interaction": touch_interaction_state,
                "head_velocity_limit": head_velocity_state,
                "topics": {"body": output_config["body_topic"], "ears": output_config["ear_topic"],
                           "display": output_config["display_topic"],
                           "gaze": output_config["gaze_topic"],
                           "speaker": output_config["speaker_topic"]},
                "targets": targets, "decision_age_seconds": round(decision_age, 3),
                "updated_at": time.time(), "monotonic_at": started,
            }
            if started >= next_snapshot:
                writer.write(snapshot, started)
                next_snapshot = started + 0.2
            stop_event.wait(max(0.0, period - (time.monotonic() - started)))
    finally:
        if publisher:
            try:
                publisher.send("speaker", "stop")
                publisher.send("gaze", gaze_command(None))
            finally:
                publisher.close()
