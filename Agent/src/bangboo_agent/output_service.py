from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np

from .motion import ActionLibrary, JOINT_NAMES, MotionPlayer, expression_frame
from .state_io import ChangeAwareWriter, read_json


BODY_LIMITS = {"yaw": (-0.70, 0.70), "roll": (-0.54, 0.54), "pitch": (-0.40, 0.50)}
EAR_LIMITS = {
    "left_roll": (-19.775391, 77.343750), "left_pitch": (-48.779297, 34.101562),
    "right_roll": (-82.441406, 19.775391), "right_pitch": (-49.218750, 34.453125),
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
    ears = {
        "left_roll": _clamp(math.degrees(raw["leftear_roll_link"]), EAR_LIMITS["left_roll"]),
        "left_pitch": _clamp(-math.degrees(raw["leftear_pitch_link"]), EAR_LIMITS["left_pitch"]),
        "right_roll": _clamp(math.degrees(raw["rightear_roll_link"]), EAR_LIMITS["right_roll"]),
        "right_pitch": _clamp(math.degrees(raw["rightear_pitch_link"]), EAR_LIMITS["right_pitch"]),
    }
    body_payload = f"{body['yaw']:.6f} {body['roll']:.6f} {body['pitch']:.6f}"
    ear_payload = " ".join(f"{ears[name]:.3f}" for name in
                           ("left_roll", "left_pitch", "right_roll", "right_pitch"))
    ear_payload += f" {ear_transition_seconds:.2f}"
    return {"raw_joints_rad": raw, "body": body, "ears": ears,
            "body_payload": body_payload, "ear_payload": ear_payload}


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
            "ears": self.node.create_publisher(String, config["ear_topic"], 10),
            "display": self.node.create_publisher(String, config["display_topic"], 2),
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
    library = ActionLibrary(config["paths"]["action_library"])
    # Pay parsing cost once before the real-time loop; action switches then only
    # change array indices and cannot stall a 100 Hz motor stream.
    for assets in library.actions.values():
        for path in assets.motions:
            library.motion(path)
        if assets.emote_mapping:
            library.mapping(assets.emote_mapping)
    player = MotionPlayer(library, float(output_config["motion_blend_seconds"]))
    publisher = Ros2Publisher(output_config) if output_config["enabled"] else None
    runtime = Path(config["paths"]["runtime"])
    decision_path = runtime / "decision_snapshot.json"
    writer = ChangeAwareWriter(runtime / "output_snapshot.json", 0.5)
    period = 1.0 / float(output_config["update_fps"])
    ear_period = 1.0 / float(output_config["ear_publish_fps"])
    display_period = 1.0 / float(output_config["display_publish_fps"])
    next_ear = next_display = 0.0
    filtered_ears = None
    filtered_at = time.monotonic()
    last_action = last_display = None
    decision = {}
    next_decision_read = 0.0
    next_snapshot = 0.0
    try:
        while not stop_event.is_set():
            started = time.monotonic()
            if started >= next_decision_read:
                decision = read_json(decision_path, {}) or {}
                next_decision_read = started + 0.05
            decision_age = started - float(decision.get("monotonic_at", started))
            requested = decision.get("action_code", "M4U0I0E1")
            requested_variant = decision.get("motion_variant")
            if decision_age > float(output_config["stale_decision_seconds"]):
                requested = "COMMAND_STOP"
                requested_variant = None
            player.request(requested, started, requested_variant)
            sample = player.sample(started)
            targets = physical_targets(sample["joints"], float(output_config["ear_transition_seconds"]))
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
            face = expression_frame(library, sample)
            assets = library.actions.get(sample.get("code"))
            audio = assets.music[0] if assets and assets.music else None

            if publisher:
                publisher.send("body", targets["body_payload"])
                if started >= next_ear:
                    publisher.send("ears", targets["ear_payload"]); next_ear = started + ear_period
                if face and started >= next_display and face != last_display:
                    publisher.send("display", f"image {face}"); last_display = face
                    next_display = started + display_period
                if sample.get("code") != last_action:
                    if audio:
                        publisher.send("speaker", f"play {audio}")
                    else:
                        publisher.send("speaker", "stop")
                    if not face and last_display:
                        publisher.send("display", "clear"); last_display = None
                    last_action = sample.get("code")
                publisher.spin()

            snapshot = {
                "schema_version": 1, "hardware_enabled": bool(publisher),
                "requested_action": requested, "active_action": sample.get("code"),
                "requested_variant": requested_variant, "active_variant": sample.get("variant"),
                "phase": sample["phase"], "frame": sample["frame"], "fps": sample["fps"],
                "motion_path": sample["motion_path"], "expression_path": str(face) if face else None,
                "audio_path": str(audio) if audio else None,
                "topics": {"body": output_config["body_topic"], "ears": output_config["ear_topic"],
                           "display": output_config["display_topic"], "speaker": output_config["speaker_topic"]},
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
            finally:
                publisher.close()
