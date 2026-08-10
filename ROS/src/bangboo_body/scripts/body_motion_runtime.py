#!/usr/bin/env python3
"""ROS runtime bridge for the Bangboo simulator motion library.

This node intentionally reuses Bangboo_Rule_Based_Agent-Head_with_sim/sim/
action_motion_library.py so the physical robot follows the same action phase
state machine as the web viewer: entry/loop/exit, single-shot suppression,
auto-idle return, and half-awake transition.
"""

import json
import math
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


DEFAULT_AGENT_ROOT = Path('/home/onana/Desktop/test_workspacce/Bangboo_Rule_Based_Agent-Head_with_sim')


class ExpressionTimeline:
    def __init__(self, agent_root: Path):
        self.agent_root = agent_root
        self.frame_root = agent_root / 'sim' / 'assets' / 'emotion_frames'
        self.archive_root = agent_root / 'sim' / 'assets' / 'emotion'
        self.index = self._load_json(self.archive_root / 'index.json', {})
        display = self.index.get('display') or {}
        self.atomic_fps = float(display.get('atomic_frame_fps') or 2.0)
        self.bvh_expression_fps = float(display.get('bvh_expression_fps') or 2.0)
        self.default_fallback = display.get('fallback_sequence') or 'normal'
        self.sequence_definitions = self.index.get('sequence_definitions') or {}
        self.fallback_sequences = self.index.get('fallback_sequences') or {}
        self.motion_mappings = self.index.get('motion_mappings') or {}
        self.manifests = self._load_manifests()

        # The checked-in index.json on this machine currently has empty motion_mappings,
        # but the viewer tests document these delivered phase-bound expression ranges.
        self.extra_phase_sequences = {
            ('M2U0I1E1', 'loop'): ('happy', 3, 12),
            ('M2U1I0E1', 'loop'): ('excited', 3, 11),
            ('M2U1I1E0', 'loop'): ('serious', 4, 10),
            ('M2U1I1E1', 'single'): ('dizzy', 0, 15),
        }

    @staticmethod
    def _load_json(path: Path, fallback):
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except Exception:
            return fallback

    def _load_manifests(self):
        manifests = {}
        if not self.archive_root.is_dir():
            return manifests
        for path in self.archive_root.glob('*/manifest.json'):
            data = self._load_json(path, None)
            if isinstance(data, dict) and data.get('action_code'):
                manifests[data['action_code']] = data
        return manifests

    def _frame_path(self, category: str, frame: int) -> Path:
        return self.frame_root / category / f'frame_{int(frame):02d}.png'

    def _sequence_frames(self, name: str):
        definition = self.sequence_definitions.get(name)
        if not definition:
            definition = self.sequence_definitions.get(self.default_fallback, {
                'category': 'normal', 'start_frame': 0, 'end_frame': 15,
            })
        category = definition.get('category', 'normal')
        start = int(definition.get('start_frame', 0))
        end = int(definition.get('end_frame', start))
        return [(category, frame) for frame in range(start, end + 1)]

    def _fallback_path(self, action_code: str, now: float) -> Path:
        sequence = self.fallback_sequences.get(action_code, self.default_fallback)
        frames = self._sequence_frames(sequence)
        if not frames:
            frames = [('normal', 0)]
        index = int(max(now, 0.0) * self.atomic_fps) % len(frames)
        return self._frame_path(*frames[index])

    def _manifest_path(self, action_code: str, context: dict, now: float):
        manifest = self.manifests.get(action_code)
        if not manifest:
            return None

        source = manifest.get('source')
        if source and manifest.get('playback') == 'loop':
            frames = list(source.get('frames') or [])
            category = source.get('category', 'normal')
            fps = float(manifest.get('fps') or self.atomic_fps)
            if frames:
                index = int(max(now, 0.0) * fps) % len(frames)
                return self._frame_path(category, int(frames[index]))

        bvh = manifest.get('bvh')
        if bvh and manifest.get('playback') == 'bvh_frame_bound':
            frame = context.get('frame')
            frame_count = int(context.get('frame_count') or 0)
            expected_count = int(bvh.get('frame_count') or 0)
            if frame is None or (expected_count and frame_count != expected_count):
                return None
            source_by_file = {
                item.get('file'): item for item in manifest.get('source_frames', [])
                if isinstance(item, dict)
            }
            bvh_frame = int(math.floor(float(frame)))
            bvh_fps = float(context.get('fps') or manifest.get('fps') or 24.0)
            for segment in bvh.get('timeline') or []:
                start = int(segment.get('start_frame', 0))
                end = int(segment.get('end_frame', start))
                if start <= bvh_frame <= end:
                    faces = list(segment.get('faces') or [])
                    if not faces:
                        return None
                    step = int(math.floor((bvh_frame - start) * self.bvh_expression_fps / max(bvh_fps, 1e-6)))
                    item = source_by_file.get(faces[step % len(faces)])
                    if item:
                        return self._frame_path(item.get('category', 'normal'), int(item.get('frame', 0)))
        return None

    def _extra_phase_path(self, action_code: str, context: dict):
        key = (action_code, context.get('phase'))
        spec = self.extra_phase_sequences.get(key)
        if not spec:
            return None
        frame = context.get('frame')
        if frame is None:
            return None
        category, first, last = spec
        frames = list(range(first, last + 1))
        bvh_fps = float(context.get('fps') or 24.0)
        step = int(math.floor(float(frame) * self.bvh_expression_fps / max(bvh_fps, 1e-6)))
        return self._frame_path(category, frames[step % len(frames)])

    def frame_path(self, action_code: str, context: dict, now: float) -> Path:
        if action_code == 'M4U0I1E0' and context.get('phase') == 'to_half_awake':
            return self._frame_path('normal', 0)
        return (
            self._manifest_path(action_code, context, now)
            or self._extra_phase_path(action_code, context)
            or self._fallback_path(action_code, now)
        )


class BodyMotionRuntime(Node):
    def __init__(self):
        super().__init__('body_motion_node')
        self.agent_root = Path(self.declare_parameter('agent_root', str(DEFAULT_AGENT_ROOT)).value)
        self.command_topic = self.declare_parameter('motion_command_topic', 'body_motion/keyboard').value
        self.body_control_topic = self.declare_parameter('body_control_topic', 'body_control/test_command').value
        self.ear_target_topic = self.declare_parameter('ear_target_topic', 'body_motion/ear_target').value
        self.status_topic = self.declare_parameter('status_topic', 'body_motion/status').value
        self.display_command_topic = self.declare_parameter('display_command_topic', 'esp32/display_command').value
        self.playback_rate_hz = float(self.declare_parameter('playback_rate_hz', 60.0).value)
        self.status_period_s = float(self.declare_parameter('status_period_ms', 100).value) / 1000.0
        self.publish_display = bool(self.declare_parameter('publish_esp32_expression', True).value)
        self.initial_action = self.declare_parameter('initial_action', 'M4U0I0E1').value

        sys.path.insert(0, str(self.agent_root))
        from sim.action_motion_library import ActionMotionLibrary  # pylint: disable=import-outside-toplevel

        self.motion = ActionMotionLibrary()
        self.expression = ExpressionTimeline(self.agent_root)
        self.desired_action = self.initial_action
        self.start_time = time.monotonic()
        self.last_status_time = 0.0
        self.last_display_path = None
        self.last_display_sent = 0.0
        self.enabled_once = False

        self.body_pub = self.create_publisher(String, self.body_control_topic, 10)
        self.ear_pub = self.create_publisher(String, self.ear_target_topic, 10)
        self.status_pub = self.create_publisher(String, self.status_topic, 10)
        self.display_pub = self.create_publisher(String, self.display_command_topic, 10)
        self.command_sub = self.create_subscription(String, self.command_topic, self.handle_command, 10)

        period = 1.0 / max(self.playback_rate_hz, 1.0)
        self.timer = self.create_timer(period, self.tick)
        self.get_logger().info(
            f'body motion runtime ready. agent_root={self.agent_root} command_topic={self.command_topic} '
            f'body_control_topic={self.body_control_topic} rate={self.playback_rate_hz:.1f}Hz')

    def handle_command(self, msg: String):
        text = (msg.data or '').strip()
        if not text:
            return
        if text.startswith('{'):
            try:
                text = json.loads(text).get('action_code', '')
            except Exception:
                text = ''
        lower = text.lower()
        if lower in ('stop', ' ', 'command_stop'):
            self.desired_action = 'COMMAND_STOP'
            return
        if lower in ('reset', 'idle'):
            self.desired_action = 'M4U0I0E1'
            return
        if text in self.motion.known_codes():
            self.desired_action = text
        else:
            self.get_logger().warn(f'unknown body motion action: {text}')

    @staticmethod
    def _msg(data: str) -> String:
        msg = String()
        msg.data = data
        return msg

    def _publish_targets(self, targets):
        # ActionMotionLibrary order: pitch, roll, yaw, left ear pitch, left ear roll,
        # right ear pitch, right ear roll. body_control expects yaw roll pitch and
        # ear target expects degrees in roll/pitch order.
        # Physical pitch direction is opposite to the simulator's pitch_link convention.
        pitch = -float(targets[0])
        roll = float(targets[1])
        yaw = -float(targets[2])
        # Physical ear servo directions differ from the simulator's ear joint conventions.
        left_pitch = math.degrees(float(targets[3]))
        left_roll = -math.degrees(float(targets[4]))
        right_pitch = -math.degrees(float(targets[5]))
        right_roll = -math.degrees(float(targets[6]))

        if not self.enabled_once:
            self.body_pub.publish(self._msg('mit_on'))
            self.enabled_once = True
        self.body_pub.publish(self._msg(f'body_target {yaw:.6f} {roll:.6f} {pitch:.6f}'))
        self.ear_pub.publish(self._msg(
            f'left_roll_deg={left_roll:.3f} left_pitch_deg={left_pitch:.3f} '
            f'right_roll_deg={right_roll:.3f} right_pitch_deg={right_pitch:.3f}'))

    def _publish_display(self, active_code: str, context: dict, now: float):
        if not self.publish_display:
            return
        path = self.expression.frame_path(active_code, context, now)
        if not path or not path.exists():
            return
        # Avoid serial congestion: only send when the selected frame changes, with
        # a small guard interval for repeated fallback loops.
        path_text = str(path)
        if path_text == self.last_display_path and now - self.last_display_sent < 0.2:
            return
        if path_text != self.last_display_path or now - self.last_display_sent >= 0.25:
            self.display_pub.publish(self._msg(f'image {path_text}'))
            self.last_display_path = path_text
            self.last_display_sent = now

    def _publish_status(self, active_code: str, context: dict, now: float):
        if now - self.last_status_time < self.status_period_s:
            return
        self.last_status_time = now
        status = {
            'desired_action': self.desired_action,
            'active_action': active_code,
            'target_action': self.motion.target_code,
            'phase': self.motion.phase,
            'phase_cn': self.motion.phase_cn,
            'frame': context.get('frame'),
            'frame_count': context.get('frame_count'),
        }
        self.status_pub.publish(self._msg(json.dumps(status, ensure_ascii=False)))

    def tick(self):
        now = time.monotonic() - self.start_time
        try:
            targets = self.motion.get_targets(self.desired_action, now)
            context = self.motion.playback_context(now)
            active_code = self.motion.active_code or self.desired_action
            self._publish_targets(targets)
            self._publish_display(active_code, context, now)
            self._publish_status(active_code, context, now)
        except Exception as exc:  # keep robot runtime alive and visible on bad assets
            self.get_logger().error(f'body motion runtime tick failed: {exc}')


def main():
    rclpy.init()
    node = BodyMotionRuntime()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
