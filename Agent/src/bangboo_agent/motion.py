from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import time

import numpy as np


ACTION_PATTERN = re.compile(r"^M[1-4]U[01]I[01]E[01]$")
RANGE_PATTERN = re.compile(r"(\d+)\s*[~～-]\s*(\d+)")
JOINT_NAMES = (
    "pitch_link", "roll_link", "yaw_link", "leftear_pitch_link",
    "leftear_roll_link", "rightear_pitch_link", "rightear_roll_link",
)
JOINT_LIMITS = np.array([
    (-0.5235987756, 0.7853981634), (-0.5235987756, 0.5235987756),
    (-0.7853981634, 0.7853981634), (-0.6108652382, 0.8726646260),
    (-0.3490658504, 1.3089969390), (-0.8726646260, 0.6108652382),
    (-1.3089969390, 0.3490658504),
], dtype=np.float64)


def _range_start(path: Path) -> int:
    match = RANGE_PATTERN.search(path.stem)
    return int(match.group(1)) if match else 0


@dataclass(frozen=True)
class ActionAssets:
    code: str
    directory: Path
    motions: tuple[Path, ...]
    emote_mapping: Path | None
    music: tuple[Path, ...]

    @property
    def phases(self) -> tuple[str, ...]:
        if len(self.motions) == 1:
            return ("once",)
        if len(self.motions) == 2:
            return ("entry", "loop")
        if len(self.motions) >= 3:
            return ("entry",) + ("loop",) * (len(self.motions) - 2) + ("exit",)
        return ()


class ActionLibrary:
    """Read-only view over the separate action library."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"action library not found: {self.root}")
        self.actions = self._scan()
        reference_assets = self.actions.get("M4U0I0E1")
        if not reference_assets or not reference_assets.motions:
            raise RuntimeError("M4U0I0E1 idle entry BVH is required as the global rest reference")
        self.reference_path = reference_assets.motions[0]
        self._reference = None
        self._motion_cache: dict[Path, dict] = {}
        self._mapping_cache: dict[Path, dict] = {}

    def _scan(self) -> dict[str, ActionAssets]:
        result = {}
        for directory in sorted(self.root.iterdir()):
            if not directory.is_dir() or not ACTION_PATTERN.fullmatch(directory.name):
                continue
            motion_dir, emote_dir, music_dir = (directory / name for name in ("MOTION", "EMOTE", "MUSIC"))
            motions = tuple(sorted(motion_dir.glob("*.bvh"), key=lambda path: (_range_start(path), path.name))) \
                if motion_dir.is_dir() else ()
            mapping = emote_dir / "expression_mapping.json"
            music = tuple(sorted(music_dir.glob("*.mp3"))) if music_dir.is_dir() else ()
            result[directory.name] = ActionAssets(directory.name, directory, motions,
                                                  mapping if mapping.is_file() else None, music)
        return result

    def summary(self) -> dict:
        return {
            code: {"motion_count": len(item.motions), "has_emote": item.emote_mapping is not None,
                   "music_count": len(item.music), "playable": bool(item.motions)}
            for code, item in sorted(self.actions.items())
        }

    def motion(self, path: Path) -> dict:
        if path not in self._motion_cache:
            self._reference = self._reference or _load_reference(self.reference_path)
            self._motion_cache[path] = load_bvh(path, self._reference)
        return self._motion_cache[path]

    def mapping(self, path: Path | None) -> dict | None:
        if path is None:
            return None
        if path not in self._mapping_cache:
            self._mapping_cache[path] = json.loads(path.read_text(encoding="utf-8"))
        return self._mapping_cache[path]

    def variant_motion(self, code: str, variant: str | None) -> tuple[Path | None, str | None]:
        """Resolve mutually exclusive clips without treating them as entry/loop phases."""
        if code != "M3U0I0E0":
            return None, None
        assets = self.actions.get(code)
        mapping = self.mapping(assets.emote_mapping) if assets else None
        clip_phases = mapping.get("clip_phases", {}) if mapping else {}
        available = tuple(dict.fromkeys(clip_phases.values()))
        selected = variant if variant in available else (available[0] if available else None)
        if not assets or selected is None:
            return None, None
        path = next((item for item in assets.motions if clip_phases.get(item.name) == selected), None)
        return path, selected


@dataclass
class _Joint:
    name: str
    parent: str | None
    channels: tuple[str, ...] = ()
    offset: int = 0


def _read_bvh(path: Path) -> tuple[dict[str, _Joint], np.ndarray, float, str]:
    tokens = path.read_text(encoding="utf-8", errors="replace").split()
    joints: dict[str, _Joint] = {}
    stack: list[str | None] = []
    channel_total = 0
    frame_count = 0
    root = ""
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in {"ROOT", "JOINT"}:
            name = tokens[index + 1]
            parent = next((value for value in reversed(stack) if value is not None), None)
            joints[name] = _Joint(name, parent)
            if not root:
                root = name
            stack.append(name)
            index += 2
        elif token == "End":
            stack.append(None); index += 2
        elif token == "CHANNELS":
            count = int(tokens[index + 1])
            name = next(value for value in reversed(stack) if value is not None)
            joints[name].channels = tuple(tokens[index + 2:index + 2 + count])
            joints[name].offset = channel_total
            channel_total += count
            index += count + 2
        elif token == "}":
            if stack:
                stack.pop()
            index += 1
        elif token == "Frames:":
            frame_count = int(tokens[index + 1]); index += 2
        elif token == "Frame" and index + 1 < len(tokens) and tokens[index + 1] == "Time:":
            frame_time = float(tokens[index + 2])
            values = np.asarray(tokens[index + 3:], dtype=np.float64)
            if frame_count <= 0 or channel_total <= 0 or values.size != frame_count * channel_total:
                raise ValueError(f"invalid BVH motion matrix: {path}")
            return joints, values.reshape(frame_count, channel_total), frame_time, root
        else:
            index += 1
    raise ValueError(f"BVH MOTION section is missing: {path}")


def _axis_rotation(axis: str, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    if axis == "X":
        return np.array(((1, 0, 0), (0, c, -s), (0, s, c)), dtype=np.float64)
    if axis == "Y":
        return np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)), dtype=np.float64)
    return np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)), dtype=np.float64)


def _local_rotation(joint: _Joint, frame: np.ndarray) -> np.ndarray:
    result = np.eye(3)
    for offset, channel in enumerate(joint.channels):
        if channel.endswith("rotation"):
            result = result @ _axis_rotation(channel[0], math.radians(frame[joint.offset + offset]))
    return result


_COORDINATE = np.array(((0, 1, 0), (-1, 0, 0), (0, 0, 1)), dtype=np.float64)
_Z90 = _axis_rotation("Z", math.pi / 2)


def _rotation_vector(matrix: np.ndarray) -> np.ndarray:
    angle = math.acos(float(np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0)))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array((matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0],
                     matrix[1, 0] - matrix[0, 1]), dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-10:
        diagonal = np.sqrt(np.clip((np.diag(matrix) + 1.0) / 2.0, 0.0, 1.0))
        return diagonal / max(float(np.linalg.norm(diagonal)), 1e-10) * angle
    return axis / norm * angle


def _relative_components(current: np.ndarray, reference: np.ndarray) -> np.ndarray:
    converted = _COORDINATE @ current @ _COORDINATE.T
    reference_converted = _COORDINATE @ reference @ _COORDINATE.T
    relative = converted @ reference_converted.T
    return _rotation_vector(_Z90 @ relative @ _Z90.T)


def _load_reference(path: Path) -> dict[str, np.ndarray | None]:
    joints, frames, _, root = _read_bvh(path)
    return {
        "root": _local_rotation(joints[root], frames[0]),
        "left": _local_rotation(joints["Bone.002"], frames[0]) if "Bone.002" in joints else None,
        "right": _local_rotation(joints["Bone.003"], frames[0]) if "Bone.003" in joints else None,
    }


def load_bvh(path: str | Path, reference: dict | None = None) -> dict:
    path = Path(path)
    joints, frames, frame_time, root_name = _read_bvh(path)
    root = joints[root_name]
    left, right = joints.get("Bone.002"), joints.get("Bone.003")
    reference = reference or {
        "root": _local_rotation(root, frames[0]),
        "left": _local_rotation(left, frames[0]) if left else None,
        "right": _local_rotation(right, frames[0]) if right else None,
    }
    targets = np.zeros((len(frames), 7), dtype=np.float64)
    for index, frame in enumerate(frames):
        roll, pitch, yaw = _relative_components(_local_rotation(root, frame), reference["root"])
        targets[index, :3] = (-pitch, -roll, yaw)
        if left is not None and reference["left"] is not None:
            roll, pitch, _ = _relative_components(_local_rotation(left, frame), reference["left"])
            # The ear mechanism's roll direction opposes the BVH bone's local X axis.
            targets[index, 3:5] = (-pitch, -roll)
        if right is not None and reference["right"] is not None:
            roll, pitch, _ = _relative_components(_local_rotation(right, frame), reference["right"])
            targets[index, 5:7] = (pitch, -roll)
    clipped = np.clip(targets, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
    return {"targets": clipped, "fps": 1.0 / frame_time,
            "duration": len(frames) * frame_time,
            "clipped_frames": int(np.any(clipped != targets, axis=1).sum()), "path": path}


class MotionPlayer:
    def __init__(self, library: ActionLibrary, blend_seconds: float = 0.35):
        self.library = library
        self.blend_seconds = blend_seconds
        self.code: str | None = None
        self.variant: str | None = None
        self.pending: tuple[str, str | None] | None = None
        self.segment_index = 0
        self.started_at = 0.0
        self.last_pose = np.zeros(7)
        self.blend_from = np.zeros(7)
        self.blend_at = 0.0

    def _activate(self, code: str, now: float, variant: str | None = None) -> None:
        self.code = code
        _, self.variant = self.library.variant_motion(code, variant)
        self.pending = None
        self.segment_index = 0
        self.started_at = now
        self.blend_from = self.last_pose.copy()
        self.blend_at = now

    def request(self, code: str, now: float, variant: str | None = None) -> None:
        _, selected_variant = self.library.variant_motion(code, variant)
        if code in {"SAFETY_OVERRIDE", "COMMAND_STOP"}:
            self._activate(code, now)
            return
        request = (code, selected_variant)
        if request == (self.code, self.variant) or request == self.pending:
            return
        if self.code is None or self.code in {"SAFETY_OVERRIDE", "COMMAND_STOP"}:
            self._activate(code, now, selected_variant); return
        current = self.library.actions.get(self.code)
        if current and len(current.motions) >= 3 and self.segment_index < len(current.motions) - 1:
            self.pending = request
            self.segment_index = len(current.motions) - 1
            self.started_at = now
        else:
            self._activate(code, now, selected_variant)

    def sample(self, now: float) -> dict:
        if self.code in {None, "SAFETY_OVERRIDE", "COMMAND_STOP"}:
            pose, phase, frame, fps, path = np.zeros(7), "safe", 0, 100.0, None
        else:
            assets = self.library.actions.get(self.code)
            if assets is None or not assets.motions:
                pose, phase, frame, fps, path = np.zeros(7), "unavailable", 0, 100.0, None
            else:
                variant_path, selected_variant = self.library.variant_motion(self.code, self.variant)
                if variant_path is not None:
                    path = variant_path
                    motion = self.library.motion(path)
                    elapsed = max(0.0, now - self.started_at)
                    frame = min(int(elapsed * motion["fps"]), len(motion["targets"]) - 1)
                    pose = motion["targets"][frame]
                    phase, fps = selected_variant, motion["fps"]
                else:
                    while True:
                        path = assets.motions[self.segment_index]
                        motion = self.library.motion(path)
                        elapsed = max(0.0, now - self.started_at)
                        frame = int(elapsed * motion["fps"])
                        if frame < len(motion["targets"]):
                            break
                        phase_now = assets.phases[self.segment_index]
                        if phase_now == "loop":
                            frame %= len(motion["targets"])
                            self.started_at = now - frame / motion["fps"]
                            break
                        if phase_now == "entry" and self.segment_index + 1 < len(assets.motions):
                            self.segment_index += 1; self.started_at += motion["duration"]; continue
                        if phase_now == "exit" and self.pending:
                            target, target_variant = self.pending
                            self._activate(target, now, target_variant)
                            return self.sample(now)
                        frame = len(motion["targets"]) - 1
                        break
                    pose = motion["targets"][frame]
                    phase, fps = assets.phases[self.segment_index], motion["fps"]
        if now - self.blend_at < self.blend_seconds and self.blend_seconds > 0:
            ratio = np.clip((now - self.blend_at) / self.blend_seconds, 0.0, 1.0)
            smooth = ratio * ratio * (3.0 - 2.0 * ratio)
            pose = self.blend_from + smooth * (pose - self.blend_from)
        self.last_pose = np.asarray(pose, dtype=np.float64)
        return {"code": self.code, "variant": self.variant, "phase": phase,
                "frame": int(frame), "fps": float(fps),
                "motion_path": str(path) if path else None, "joints": self.last_pose.copy()}


def expression_frame(library: ActionLibrary, sample: dict) -> Path | None:
    assets = library.actions.get(sample.get("code"))
    if not assets or not assets.emote_mapping:
        return None
    mapping = library.mapping(assets.emote_mapping)
    phase_rules = mapping.get("phases", {}).get(sample.get("phase"))
    if not phase_rules:
        phase_rules = mapping.get("phases", {}).get("loop") or next(iter(mapping.get("phases", {}).values()), None)
    if not phase_rules:
        return None
    local_frame = int(sample.get("frame", 0))
    rule = next((item for item in phase_rules
                 if local_frame >= int(item.get("local_bvh_frames", [0])[0] or 0)
                 and (len(item.get("local_bvh_frames", [])) < 2
                      or item["local_bvh_frames"][1] is None
                      or local_frame <= int(item["local_bvh_frames"][1]))), phase_rules[0])
    keys = rule.get("source_frames", [])
    if not keys:
        return None
    display = mapping.get("display", {})
    expression_fps = float(display.get("bvh_expression_fps", 2.0))
    rule_start = int(rule.get("local_bvh_frames", [0])[0] or 0)
    frame_index = int((local_frame - rule_start) * expression_fps /
                      max(float(sample.get("fps", 30.0)), 1e-3)) % len(keys)
    key = keys[frame_index]
    item = next((value for value in mapping.get("source_frames", []) if value.get("key") == key), None)
    if not item:
        return None
    path = (assets.emote_mapping.parent / item["file"]).resolve()
    try:
        path.relative_to(assets.emote_mapping.parent.resolve())
    except ValueError:
        return None
    return path if path.is_file() else None


def validate_expression_mapping(assets: ActionAssets, mapping: dict) -> list[str]:
    errors = []
    if mapping.get("action_code") != assets.code:
        errors.append(f"action_code is {mapping.get('action_code')!r}, expected {assets.code}")
    known = {item.get("key"): item for item in mapping.get("source_frames", [])}
    for phase, rules in mapping.get("phases", {}).items():
        for rule in rules:
            for key in rule.get("source_frames", []):
                if key not in known:
                    errors.append(f"phase {phase} references unknown frame {key!r}")
    for key, item in known.items():
        if not key or not item.get("file"):
            errors.append("source frame has an empty key or file")
            continue
        path = (assets.emote_mapping.parent / item["file"]).resolve()
        try:
            path.relative_to(assets.emote_mapping.parent.resolve())
        except ValueError:
            errors.append(f"frame {key!r} escapes EMOTE directory")
            continue
        if not path.is_file():
            errors.append(f"frame {key!r} is missing: {item['file']}")
    return errors
