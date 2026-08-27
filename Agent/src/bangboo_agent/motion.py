from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import threading
import time

import numpy as np


ACTION_PATTERN = re.compile(r"^M[1-4]U[01]I[01]E[01]$")
RANGE_PATTERN = re.compile(r"(\d+)\s*[~～-]\s*(\d+)")
SOURCE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
LOTTIE_CATALOG_NAME = "lottie-expression-mapping.json"
SLEEP_MOTION_CODE = "M4U0I0E0"
HALF_AWAKE_MOTION_CODE = "M4U0I1E0"
IDLE_MOTION_CODE = "M4U0I0E1"
# The inclusive sleep-loop BVH contains action frames 207 and 208, which are
# already the authored eye transition into the exit clip. Keep the expression
# on the final complete sleep-eye frame until the exit phase actually starts.
DIRECT_LOTTIE_PHASE_END_FRAMES = {
    (SLEEP_MOTION_CODE, "loop"): 206,
}
# Full-canvas pixel audits found these authored frames to be pure black (or so
# close to black that they are indistinguishable on the face display). Replace
# each one with the nearest intact expression frame at the shared output layer,
# so catalog expressions and action-local expressions behave identically on the
# simulator and physical display.
LOTTIE_FRAME_REPLACEMENTS = {
    "认真表情过渡动画4秒.json": {24: 23, 66: 65},
    "犯困睡觉.json": {77: 76, 183: 182},
    "开心过渡动画.json": {22: 21, 94: 93, 114: 113},
    "激动过渡动画.json": {22: 21, 93: 92},
    "晕过渡动画.json": {24: 23, 65: 64},
    "M1-U0-I1-E0（温和找人）表情动画.json": {
        4: 3, 6: 5, 41: 40, 43: 42, 76: 75,
        110: 109, 111: 109, 124: 123, 126: 125,
    },
    "M1-U0-I1-E1(主动邀请关注)表情动画.json": {
        11: 10, 13: 12, 49: 48, 51: 50,
        80: 79, 82: 81, 113: 112, 115: 114,
    },
    "M2-U0-I1-E0（温柔回应）.json": {
        39: 38, 41: 40, 64: 63, 146: 145,
    },
    "M2-U1-I1-E0 (戒备偷看) .json": {17: 16, 31: 30, 81: 80},
    "M2-U1-I1-E1（慌张害羞）.json": {
        49: 48, 51: 50, 93: 92, 102: 101, 115: 114,
    },
    "M3-U1-I1-E0 （害羞接受）.json": {17: 16, 38: 37, 87: 86},
    "M3-U1-I1-E1 （慌张被摸）.json": {69: 68, 187: 186, 235: 234},
    "M4-U0-I0-E0（睡觉）.json": {21: 20, 207: 206},
    "M4-U0-I1-E0（半梦半醒）.json": {107: 106, 298: 297},
}
JOINT_NAMES = (
    "pitch_link", "roll_link", "yaw_link", "leftear_pitch_link",
    "leftear_roll_link", "rightear_pitch_link", "rightear_roll_link",
)
HEAD_JOINT_NAMES = ("pitch_link", "roll_link", "yaw_link")
HEAD_JOINT_INDICES = tuple(JOINT_NAMES.index(name) for name in HEAD_JOINT_NAMES)
# Physical direction is expressed in the same sign convention as the degree
# targets published to the ear controller. Left pitch is the only joint whose
# internal BVH sign is opposite to its physical target sign.
EAR_AMPLITUDE_AXES = {
    "left_roll": (JOINT_NAMES.index("leftear_roll_link"), 1.0),
    "left_pitch": (JOINT_NAMES.index("leftear_pitch_link"), -1.0),
    "right_roll": (JOINT_NAMES.index("rightear_roll_link"), 1.0),
    "right_pitch": (JOINT_NAMES.index("rightear_pitch_link"), 1.0),
}
IDLE_DM_AMPLITUDE_AXES = {
    "pitch": JOINT_NAMES.index("pitch_link"),
    "roll": JOINT_NAMES.index("roll_link"),
    "yaw": JOINT_NAMES.index("yaw_link"),
}
JOINT_LIMITS = np.array([
    (-0.5235987756, 0.7853981634), (-0.5235987756, 0.5235987756),
    (-0.7853981634, 0.7853981634), (-0.6108652382, 0.8726646260),
    # Relative roll bounds used while shaping motion. The output layer adds each
    # calibrated neutral and applies its absolute operational limits afterward.
    (-0.2309070600, 0.2900737217), (-0.8726646260, 0.6108652382),
    (-0.1956514091, 0.1958259421),
], dtype=np.float64)
YAW_INDEX = JOINT_NAMES.index("yaw_link")
ENVIRONMENT_YAW_NEUTRAL_RADIANS = math.radians(0.25)
ENVIRONMENT_MOTION_VARIATION_CODES = frozenset(
    {
        "M1U0I0E0",
        "M1U0I0E1",
        "M1U1I0E0",
        "M1U1I0E1",
        "M2U1I0E1",
    }
)


def _safe_lottie_frame(path: str | Path, frame: int) -> int:
    """Return a nearby intact frame for every audited blank Lottie frame."""
    replacements = LOTTIE_FRAME_REPLACEMENTS.get(Path(path).name)
    return replacements.get(frame, frame) if replacements else frame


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
    emote_lottie: Path | None = None
    emote_catalog: bool = False

    @property
    def has_emote(self) -> bool:
        return self.emote_catalog or self.emote_mapping is not None or self.emote_lottie is not None

    @property
    def phases(self) -> tuple[str, ...]:
        if len(self.motions) == 1:
            return ("once",)
        if len(self.motions) == 2:
            return ("entry", "loop")
        if len(self.motions) >= 3:
            return ("entry",) + ("loop",) * (len(self.motions) - 2) + ("exit",)
        return ()


@dataclass(frozen=True)
class EnvironmentMotionVariation:
    active: bool = False
    instance_id: int = 0
    direction_multiplier: int = 1
    yaw_scale: float = 1.0
    yaw_limit_degrees: float = 30.0

    def as_dict(self) -> dict:
        return {
            "active": self.active,
            "instance_id": self.instance_id,
            "direction_multiplier": self.direction_multiplier,
            "mirrored": self.active and self.direction_multiplier < 0,
            "yaw_scale": round(self.yaw_scale, 6),
            "yaw_limit_degrees": round(self.yaw_limit_degrees, 6),
        }


class ActionLibrary:
    """Read-only view over the separate action library."""

    def __init__(
        self,
        root: str | Path,
        motion_shaping: dict | None = None,
        *,
        validate_catalog: bool = True,
    ):
        self.root = Path(root).resolve()
        self.motion_shaping = dict(motion_shaping or {})
        if not self.root.is_dir():
            raise FileNotFoundError(f"action library not found: {self.root}")
        self.catalog_path = self.root / LOTTIE_CATALOG_NAME
        self._catalog = (
            json.loads(self.catalog_path.read_text(encoding="utf-8"))
            if self.catalog_path.is_file() else None
        )
        self._catalog_source_root = self._resolve_catalog_source_root()
        self.actions = self._scan()
        reference_assets = self.actions.get("M4U0I0E1")
        if not reference_assets or not reference_assets.motions:
            raise RuntimeError("M4U0I0E1 idle entry BVH is required as the global rest reference")
        self.reference_path = reference_assets.motions[0]
        self._reference = None
        self._raw_motion_cache: dict[Path, dict] = {}
        self._motion_cache: dict[Path, dict] = {}
        self._action_scale_cache: dict[str, np.ndarray] = {}
        self._mapping_cache: dict[Path, dict] = {}
        self._lottie_cache: dict[Path, dict] = {}
        self.catalog_errors = validate_lottie_catalog(self) if validate_catalog else []
        if self.catalog_errors:
            raise ValueError(
                f"{LOTTIE_CATALOG_NAME}: " + "; ".join(self.catalog_errors)
            )

    def _resolve_catalog_source_root(self) -> Path | None:
        if self._catalog is None:
            return None
        raw = self._catalog.get("source_root") if isinstance(self._catalog, dict) else None
        if not isinstance(raw, str) or not raw.strip():
            return None
        relative = Path(raw)
        if relative.is_absolute():
            return None
        return (self.root / relative).resolve()

    def _scan(self) -> dict[str, ActionAssets]:
        result = {}
        for directory in sorted(self.root.iterdir()):
            if not directory.is_dir() or not ACTION_PATTERN.fullmatch(directory.name):
                continue
            motion_dir, emote_dir, music_dir = (directory / name for name in ("MOTION", "EMOTE", "MUSIC"))
            motions = tuple(sorted(motion_dir.glob("*.bvh"), key=lambda path: (_range_start(path), path.name))) \
                if motion_dir.is_dir() else ()
            mapping = emote_dir / "expression_mapping.json"
            lottie_candidates = tuple(sorted(
                path for path in emote_dir.glob("*.json")
                if path.name != "expression_mapping.json"
            )) if emote_dir.is_dir() else ()
            if len(lottie_candidates) > 1:
                names = ", ".join(path.name for path in lottie_candidates)
                raise ValueError(f"{directory.name}/EMOTE has multiple Lottie candidates: {names}")
            if mapping.is_file() and lottie_candidates:
                raise ValueError(
                    f"{directory.name}/EMOTE cannot contain both expression_mapping.json "
                    "and a Lottie animation")
            music = tuple(sorted(music_dir.glob("*.mp3"))) if music_dir.is_dir() else ()
            catalog_actions = (
                self._catalog.get("actions", {})
                if isinstance(self._catalog, dict) else {}
            )
            result[directory.name] = ActionAssets(directory.name, directory, motions,
                                                  mapping if mapping.is_file() else None, music,
                                                  lottie_candidates[0] if lottie_candidates else None,
                                                  directory.name in catalog_actions)
        return result

    def summary(self) -> dict:
        return {
            code: {"motion_count": len(item.motions), "has_emote": item.has_emote,
                   "emote_type": ("lottie_catalog" if item.emote_catalog else
                                  "lottie" if item.emote_lottie else
                                  "png_sequence" if item.emote_mapping else None),
                   "music_count": len(item.music), "playable": bool(item.motions)}
            for code, item in sorted(self.actions.items())
        }

    def motion(self, path: Path) -> dict:
        if path not in self._motion_cache:
            self._reference = self._reference or _load_reference(self.reference_path)
            if path not in self._raw_motion_cache:
                self._raw_motion_cache[path] = load_bvh(path, self._reference)
            motion = self._raw_motion_cache[path]
            code = path.parent.parent.name
            assets = self.actions.get(code)
            phase = "once"
            if assets is not None and path in assets.motions:
                phase = assets.phases[assets.motions.index(path)]
            uniform_scales = None
            if bool(self.motion_shaping.get("ear_trajectory_enabled", False)) and assets:
                if code not in self._action_scale_cache:
                    raw_clips = []
                    for candidate in assets.motions:
                        if candidate not in self._raw_motion_cache:
                            self._raw_motion_cache[candidate] = load_bvh(
                                candidate, self._reference
                            )
                        raw_clips.append(np.asarray(
                            self._raw_motion_cache[candidate].get(
                                "raw_targets", self._raw_motion_cache[candidate]["targets"]
                            )
                        ))
                    self._action_scale_cache[code] = _configured_uniform_scales(
                        np.concatenate(raw_clips), code, self.motion_shaping
                    )
                uniform_scales = self._action_scale_cache[code]
            self._motion_cache[path] = _shape_motion(
                motion, code, phase, self.motion_shaping, uniform_scales
            )
        return self._motion_cache[path]

    def mapping(self, path: Path | None) -> dict | None:
        if path is None:
            return None
        if path not in self._mapping_cache:
            self._mapping_cache[path] = json.loads(path.read_text(encoding="utf-8"))
        return self._mapping_cache[path]

    def lottie(self, path: Path | None) -> dict | None:
        if path is None:
            return None
        if path not in self._lottie_cache:
            value = json.loads(path.read_text(encoding="utf-8"))
            errors = validate_lottie_animation(value)
            if errors:
                raise ValueError("; ".join(errors))
            self._lottie_cache[path] = {
                "path": path,
                "source_fps": float(value["fr"]),
                "in_frame": int(value["ip"]),
                "out_frame": int(value["op"]),
                "frame_count": int(value["op"]) - int(value["ip"]),
                "width": int(value["w"]),
                "height": int(value["h"]),
                "name": str(value.get("nm") or path.stem),
            }
        return self._lottie_cache[path]

    def catalog_action(self, code: str | None) -> dict | None:
        if not isinstance(self._catalog, dict):
            return None
        action = self._catalog.get("actions", {}).get(code)
        return action if isinstance(action, dict) else None

    def catalog_source(self, source_id: str) -> dict:
        if not isinstance(self._catalog, dict) or self._catalog_source_root is None:
            raise KeyError(source_id)
        source = self._catalog.get("sources", {}).get(source_id)
        if not isinstance(source, dict):
            raise KeyError(source_id)
        path = (self._catalog_source_root / str(source["file"])).resolve()
        animation = self.lottie(path)
        if animation is None:
            raise ValueError(f"catalog source {source_id!r} has no Lottie animation")
        return {**source, **animation, "source": source_id}

    def catalog_source_ids(self, code: str | None = None) -> tuple[str, ...]:
        action = self.catalog_action(code) if code is not None else None
        if action is not None:
            return tuple(sorted({
                str(rule["source"])
                for rules in action.get("phases", {}).values()
                for rule in rules
            }))
        if code is not None or not isinstance(self._catalog, dict):
            return ()
        return tuple(sorted(self._catalog.get("sources", {})))

    def variant_motion(self, code: str, variant: str | None) -> tuple[Path | None, str | None]:
        """Resolve mutually exclusive clips without treating them as entry/loop phases."""
        if code != "M3U0I0E0":
            return None, None
        assets = self.actions.get(code)
        catalog_action = self.catalog_action(code)
        mapping = (
            self.mapping(assets.emote_mapping)
            if catalog_action is None and assets and assets.emote_mapping else None
        )
        clip_phases = (
            catalog_action.get("clip_phases", {})
            if catalog_action else mapping.get("clip_phases", {}) if mapping else {}
        )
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
    return {"targets": clipped, "raw_targets": targets, "fps": 1.0 / frame_time,
            "duration": len(frames) * frame_time,
            "clipped_frames": int(np.any(clipped != targets, axis=1).sum()), "path": path}


def _limited_tangents(values: np.ndarray, cyclic: bool) -> np.ndarray:
    """Return component-wise PCHIP tangents in units per source frame.

    The harmonic-mean limiter zeros a tangent at a sign change and bounds it
    beside flat intervals, so cubic sampling cannot overshoot a local BVH
    extremum.  Cyclic clips use the same neighbour pair on both sides of the
    seam.
    """
    points = np.asarray(values, dtype=np.float64)
    count = len(points)
    tangents = np.zeros_like(points)
    if count < 2:
        return tangents
    deltas = np.diff(points, axis=0)
    if count == 2:
        tangents[:] = deltas[0]
        return tangents

    def limited_mean(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        same_direction = left * right > 0.0
        denominator = left + right
        result = np.zeros_like(left)
        valid = same_direction & (np.abs(denominator) > 1e-12)
        result[valid] = 2.0 * left[valid] * right[valid] / denominator[valid]
        return result

    tangents[1:-1] = np.asarray([
        limited_mean(deltas[index - 1], deltas[index])
        for index in range(1, count - 1)
    ])
    if cyclic:
        seam_delta = points[0] - points[-1]
        tangents[0] = limited_mean(seam_delta, deltas[0])
        tangents[-1] = limited_mean(deltas[-1], seam_delta)
    else:
        first = (3.0 * deltas[0] - deltas[1]) * 0.5
        last = (3.0 * deltas[-1] - deltas[-2]) * 0.5
        for endpoint, adjacent, target in (
            (first, deltas[0], 0), (last, deltas[-1], -1)
        ):
            endpoint = np.where(endpoint * adjacent <= 0.0, 0.0, endpoint)
            endpoint = np.where(
                np.abs(endpoint) > 3.0 * np.abs(adjacent), 3.0 * adjacent, endpoint
            )
            tangents[target] = endpoint
    return tangents


def _hermite_state(
    values: np.ndarray,
    tangents: np.ndarray,
    position: float,
    cyclic: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample position and first three derivatives per source-frame unit."""
    points = np.asarray(values, dtype=np.float64)
    if len(points) == 0:
        raise ValueError("cannot interpolate an empty sequence")
    if len(points) == 1:
        zero = np.zeros_like(points[0])
        return points[0].copy(), zero, zero, zero
    if cyclic:
        position = position % len(points)
        lower = int(math.floor(position))
        upper = (lower + 1) % len(points)
        fraction = position - lower
    else:
        position = float(np.clip(position, 0.0, len(points) - 1))
        if position >= len(points) - 1:
            lower, upper, fraction = len(points) - 2, len(points) - 1, 1.0
        else:
            lower = int(math.floor(position))
            upper = lower + 1
            fraction = position - lower
    q0, q1 = points[lower], points[upper]
    m0, m1 = tangents[lower], tangents[upper]
    u, u2, u3 = fraction, fraction * fraction, fraction * fraction * fraction
    position_value = (
        (2.0 * u3 - 3.0 * u2 + 1.0) * q0
        + (u3 - 2.0 * u2 + u) * m0
        + (-2.0 * u3 + 3.0 * u2) * q1
        + (u3 - u2) * m1
    )
    velocity = (
        (6.0 * u2 - 6.0 * u) * q0
        + (3.0 * u2 - 4.0 * u + 1.0) * m0
        + (-6.0 * u2 + 6.0 * u) * q1
        + (3.0 * u2 - 2.0 * u) * m1
    )
    acceleration = (
        (12.0 * u - 6.0) * q0
        + (6.0 * u - 4.0) * m0
        + (-12.0 * u + 6.0) * q1
        + (6.0 * u - 2.0) * m1
    )
    jerk = 12.0 * q0 + 6.0 * m0 - 12.0 * q1 + 6.0 * m1
    return position_value, velocity, acceleration, jerk


def _close_sleep_loop_seam(
    targets: np.ndarray, fps: float, seam_seconds: float
) -> np.ndarray:
    """Distribute a loop position mismatch over both sides with quintic weights."""
    result = np.asarray(targets, dtype=np.float64).copy()
    if len(result) < 4:
        return result
    count = min(len(result) // 2, max(2, int(math.ceil(seam_seconds * fps))))
    # Keep immutable boundary snapshots while editing the leading and trailing
    # windows.  Reading result[0] after the first iteration would read the
    # already-replaced seam pose and leave frames 1..N untouched, creating a
    # new one-frame jump at the beginning of every non-closed loop.
    first = result[0].copy()
    last = result[-1].copy()
    seam = 0.5 * (first + last)
    axes = np.asarray(tuple(index for index, _ in EAR_AMPLITUDE_AXES.values()), dtype=int)
    for offset in range(count):
        u = offset / max(1, count - 1)
        smooth = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
        first_weight = 1.0 - smooth
        last_weight = smooth
        result[offset, axes] += (
            seam[axes] - first[axes]
        ) * first_weight
        last_index = len(result) - count + offset
        result[last_index, axes] += (
            seam[axes] - last[axes]
        ) * last_weight
    result[0, axes] = seam[axes]
    result[-1, axes] = seam[axes]
    return result


def _smooth_noncyclic_ear_endpoints(
    targets: np.ndarray, fps: float, smoothing_seconds: float
) -> np.ndarray:
    """Ease authored ear positions into and out of a non-repeating clip."""
    source = np.asarray(targets, dtype=np.float64)
    result = source.copy()
    if len(result) < 3 or fps <= 0.0 or smoothing_seconds <= 0.0:
        return result
    count = min(
        len(result), max(3, int(math.ceil(float(smoothing_seconds) * fps)) + 1)
    )
    axes = np.asarray(tuple(index for index, _ in EAR_AMPLITUDE_AXES.values()), dtype=int)
    first = source[0, axes].copy()
    last = source[-1, axes].copy()
    tail_start = len(result) - count
    for frame in range(len(result)):
        start_weight = 0.0
        end_weight = 0.0
        if frame < count:
            u = frame / max(1, count - 1)
            smooth = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
            start_weight = 1.0 - smooth
        if frame >= tail_start:
            u = (frame - tail_start) / max(1, count - 1)
            end_weight = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
        total = start_weight + end_weight
        if total > 1.0:
            start_weight /= total
            end_weight /= total
            source_weight = 0.0
        else:
            source_weight = 1.0 - total
        result[frame, axes] = (
            source_weight * source[frame, axes]
            + start_weight * first
            + end_weight * last
        )
    result[0, axes] = first
    result[-1, axes] = last
    return result


def _expanded_peak_runs(
    flagged_segments: np.ndarray, padding_frames: int, cyclic: bool
) -> list[tuple[int, int]]:
    """Return inclusive, possibly unwrapped segment runs around peak segments."""
    flagged = np.asarray(flagged_segments, dtype=bool)
    if not len(flagged) or not np.any(flagged):
        return []
    expanded = flagged.copy()
    padding = max(0, int(padding_frames))
    for distance in range(1, padding + 1):
        if cyclic:
            expanded |= np.roll(flagged, distance) | np.roll(flagged, -distance)
        else:
            expanded[distance:] |= flagged[:-distance]
            expanded[:-distance] |= flagged[distance:]
    if cyclic:
        if np.all(expanded):
            return []
        pivot = int(np.flatnonzero(~expanded)[0])
        order = np.concatenate((
            np.arange(pivot + 1, len(expanded)),
            np.arange(0, pivot + 1),
        ))
        linear = expanded[order]
        result: list[tuple[int, int]] = []
        start = None
        for offset, active in enumerate(linear):
            if active and start is None:
                start = offset
            if start is not None and (not active or offset == len(linear) - 1):
                stop = offset if active and offset == len(linear) - 1 else offset - 1
                unwrapped_start = int(order[start])
                result.append((unwrapped_start, unwrapped_start + stop - start))
                start = None
        return result
    result = []
    start = None
    for index, active in enumerate(expanded):
        if active and start is None:
            start = index
        if start is not None and (not active or index == len(expanded) - 1):
            stop = index if active and index == len(expanded) - 1 else index - 1
            result.append((start, stop))
            start = None
    return result


def _minimum_jerk_regularizer(values: np.ndarray, periodic: bool):
    """Factor one discrete minimum-jerk fit for fast strength searches."""
    source = np.asarray(values, dtype=np.float64)
    vector_input = source.ndim == 1
    source_matrix = source[:, None] if vector_input else source
    count = len(source)
    if count < 5:
        return lambda _smoothing: source.copy()
    row_count = count if periodic else count - 3
    third_difference = np.zeros((row_count, count), dtype=np.float64)
    stencil = (-1.0, 3.0, -3.0, 1.0)
    for row in range(row_count):
        for offset, coefficient in enumerate(stencil):
            column = (row + offset) % count if periodic else row + offset
            third_difference[row, column] += coefficient
    penalty = third_difference.T @ third_difference
    if periodic:
        eigenvalues, eigenvectors = np.linalg.eigh(penalty)
        eigenvalues = np.maximum(eigenvalues, 0.0)
        projected = eigenvectors.T @ source_matrix

        def solve_periodic(smoothing: float) -> np.ndarray:
            if smoothing <= 0.0:
                return source.copy()
            result = eigenvectors @ (
                projected / (1.0 + smoothing * eigenvalues)[:, None]
            )
            return result[:, 0] if vector_input else result

        return solve_periodic
    # Two unchanged samples at each side preserve boundary position and the
    # one-frame boundary velocity while the interior is free to minimize jerk.
    fixed = np.asarray((0, 1, count - 2, count - 1), dtype=int)
    fixed_set = set(map(int, fixed))
    unknown = np.asarray(
        tuple(index for index in range(count) if index not in fixed_set), dtype=int
    )
    if not len(unknown):
        return lambda _smoothing: source.copy()
    unknown_penalty = penalty[np.ix_(unknown, unknown)]
    boundary_penalty = penalty[np.ix_(unknown, fixed)] @ source_matrix[fixed]
    eigenvalues, eigenvectors = np.linalg.eigh(unknown_penalty)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    projected_source = eigenvectors.T @ source_matrix[unknown]
    projected_boundary = eigenvectors.T @ boundary_penalty

    def solve_bounded(smoothing: float) -> np.ndarray:
        if smoothing <= 0.0:
            return source.copy()
        result = source_matrix.copy()
        result[unknown] = eigenvectors @ (
            (projected_source - smoothing * projected_boundary)
            / (1.0 + smoothing * eigenvalues)[:, None]
        )
        return result[:, 0] if vector_input else result

    return solve_bounded


def _minimum_jerk_regularized_values(
    values: np.ndarray, smoothing: float, periodic: bool
) -> np.ndarray:
    """Solve a discrete minimum-jerk fit while retaining local keyframe fidelity."""
    return _minimum_jerk_regularizer(values, periodic)(smoothing)


def _pitch_dynamic_ratio(
    targets: np.ndarray,
    fps: float,
    cyclic: bool,
    pitch_axes: np.ndarray,
    limits: np.ndarray,
) -> float:
    tangents = _limited_tangents(targets, cyclic)
    velocity, acceleration, jerk = _curve_peak_dynamics(
        targets, tangents, fps, cyclic
    )
    return max(
        float(np.max(velocity[pitch_axes]) / limits[0]),
        float(np.max(acceleration[pitch_axes]) / limits[1]),
        float(np.max(jerk[pitch_axes]) / limits[2]),
    )


def _smooth_pitch_dynamic_peaks(
    targets: np.ndarray,
    fps: float,
    cyclic: bool,
    *,
    velocity_limit_deg_s: float,
    acceleration_limit_deg_s2: float,
    jerk_limit_deg_s3: float,
    window_seconds: float,
) -> tuple[np.ndarray, dict]:
    """Locally replace only excessive pitch windows with fixed-time quintics."""
    source = np.asarray(targets, dtype=np.float64)
    result = source.copy()
    pitch_axes = np.asarray((
        EAR_AMPLITUDE_AXES["left_pitch"][0],
        EAR_AMPLITUDE_AXES["right_pitch"][0],
    ), dtype=int)
    empty = {
        "windows": (),
        "smoothed_frames": 0,
        "maximum_adjustment_degrees": 0.0,
    }
    if len(source) < 3 or fps <= 0.0:
        return result, empty
    limits = np.radians(np.asarray((
        velocity_limit_deg_s,
        acceleration_limit_deg_s2,
        jerk_limit_deg_s3,
    ), dtype=np.float64))
    if np.any(~np.isfinite(limits)) or np.any(limits <= 0.0):
        return result, empty
    # Leave a small numerical margin for the final global PCHIP tangent pass,
    # especially where a local window wraps across a duplicated loop seam.
    smoothing_limits = limits * 0.90

    tangents = _limited_tangents(source, cyclic)
    segment_count = len(source) if cyclic else len(source) - 1
    flagged = np.zeros(segment_count, dtype=bool)
    for segment in range(segment_count):
        peak_velocity = peak_acceleration = peak_jerk = 0.0
        for fraction in np.linspace(0.0, 1.0, 17):
            _, velocity, acceleration, jerk = _hermite_state(
                source, tangents, segment + float(fraction), cyclic
            )
            peak_velocity = max(
                peak_velocity,
                float(np.max(np.abs(velocity[pitch_axes]) * fps)),
            )
            peak_acceleration = max(
                peak_acceleration,
                float(np.max(np.abs(acceleration[pitch_axes]) * fps * fps)),
            )
            peak_jerk = max(
                peak_jerk,
                float(np.max(np.abs(jerk[pitch_axes]) * fps * fps * fps)),
            )
        flagged[segment] = (
            peak_velocity > limits[0]
            or peak_acceleration > limits[1]
            or peak_jerk > limits[2]
        )
    padding_frames = max(1, int(math.ceil(max(0.0, window_seconds) * fps)))
    runs = _expanded_peak_runs(flagged, padding_frames, cyclic)
    whole_period = cyclic and np.any(flagged) and not runs
    if not runs and not whole_period:
        return result, empty

    windows = []
    specifications: list[tuple[np.ndarray, str]] = []
    if whole_period:
        specifications.append((np.arange(len(source)), "whole_period"))
    else:
        for first_segment, last_segment in runs:
            if cyclic:
                frames = np.arange(first_segment - 1, last_segment + 3)
            else:
                frames = np.arange(
                    max(0, first_segment - 1),
                    min(len(source) - 1, last_segment + 2) + 1,
                )
            if len(frames) >= 5:
                specifications.append((frames, "local"))

    evaluate_global_cycle = cyclic and len(specifications) == 1
    for frames, mode in specifications:
        destinations = frames % len(source)
        local_source = result[destinations].copy()
        evaluation_is_cyclic = mode == "whole_period"
        initial_evaluation = result if evaluate_global_cycle else local_source
        if _pitch_dynamic_ratio(
            initial_evaluation,
            fps,
            evaluate_global_cycle or evaluation_is_cyclic,
            pitch_axes,
            limits,
        ) <= 1.0:
            continue
        best = local_source.copy()
        lower_power = -8.0
        upper_power = 12.0
        regularize = _minimum_jerk_regularizer(
            local_source[:-1, pitch_axes]
            if mode == "whole_period" else local_source[:, pitch_axes],
            mode == "whole_period",
        )
        for _ in range(16):
            middle_power = 0.5 * (lower_power + upper_power)
            candidate = local_source.copy()
            if mode == "whole_period":
                candidate[:-1, pitch_axes] = regularize(10.0 ** middle_power)
                candidate[-1, pitch_axes] = candidate[0, pitch_axes]
            else:
                candidate[:, pitch_axes] = regularize(10.0 ** middle_power)
                seam_samples = np.flatnonzero(
                    (destinations == 0) | (destinations == len(source) - 1)
                )
                if len(seam_samples) >= 2:
                    seam_value = np.mean(
                        candidate[seam_samples[:, None], pitch_axes], axis=0
                    )
                    candidate[seam_samples[:, None], pitch_axes] = seam_value
            evaluation = candidate
            if evaluate_global_cycle:
                evaluation = result.copy()
                evaluation[destinations[:, None], pitch_axes] = candidate[:, pitch_axes]
                evaluation[-1, pitch_axes] = evaluation[0, pitch_axes]
            if _pitch_dynamic_ratio(
                evaluation,
                fps,
                evaluate_global_cycle or evaluation_is_cyclic,
                pitch_axes,
                limits if evaluate_global_cycle else smoothing_limits,
            ) <= 1.0:
                best = candidate
                upper_power = middle_power
            else:
                lower_power = middle_power
        result[destinations[:, None], pitch_axes] = best[:, pitch_axes]
        windows.append((int(destinations[0]), int(destinations[-1])))
    if cyclic:
        result[-1, pitch_axes] = result[0, pitch_axes]
    changed = np.any(
        np.abs(result[:, pitch_axes] - source[:, pitch_axes]) > 1e-12, axis=1
    )
    adjustment = (
        math.degrees(float(np.max(np.abs(result[:, pitch_axes] - source[:, pitch_axes]))))
        if np.any(changed) else 0.0
    )
    return result, {
        "windows": tuple(windows),
        "smoothed_frames": int(np.count_nonzero(changed)),
        "maximum_adjustment_degrees": adjustment,
    }


def _bounded_uniform_scales(
    targets: np.ndarray, desired: np.ndarray, margin_radians: np.ndarray
) -> np.ndarray:
    scales = np.asarray(desired, dtype=np.float64).copy()
    for axis in range(targets.shape[1]):
        lower = JOINT_LIMITS[axis, 0] + margin_radians[axis]
        upper = JOINT_LIMITS[axis, 1] - margin_radians[axis]
        positive_peak = max(0.0, float(np.max(targets[:, axis])))
        negative_peak = min(0.0, float(np.min(targets[:, axis])))
        if positive_peak > 1e-12:
            scales[axis] = min(scales[axis], max(0.0, upper) / positive_peak)
        if negative_peak < -1e-12:
            scales[axis] = min(scales[axis], abs(min(0.0, lower)) / abs(negative_peak))
    return np.maximum(scales, 0.0)


def _curve_peak_dynamics(
    targets: np.ndarray, tangents: np.ndarray, fps: float, cyclic: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    velocity = np.zeros(targets.shape[1], dtype=np.float64)
    acceleration = np.zeros_like(velocity)
    jerk = np.zeros_like(velocity)
    segment_count = len(targets) if cyclic else max(0, len(targets) - 1)
    for segment in range(segment_count):
        for fraction in np.linspace(0.0, 1.0, 9):
            _, v, a, j = _hermite_state(
                targets, tangents, segment + float(fraction), cyclic
            )
            velocity = np.maximum(velocity, np.abs(v) * fps)
            acceleration = np.maximum(acceleration, np.abs(a) * fps * fps)
            jerk = np.maximum(jerk, np.abs(j) * fps * fps * fps)
    return velocity, acceleration, jerk


def _configured_uniform_scales(
    source: np.ndarray, code: str, config: dict
) -> np.ndarray:
    base_scale = max(0.0, float(config.get("motion_amplitude_scale", 1.0)))
    desired = np.full(source.shape[1], base_scale, dtype=np.float64)
    if code == IDLE_MOTION_CODE:
        for axis, index in IDLE_DM_AMPLITUDE_AXES.items():
            desired[index] = max(0.0, float(
                config.get("idle_dm_motion_amplitude_scale", {}).get(axis, base_scale)
            ))
    configured_ears = config.get("ear_motion_amplitude_scale", {})
    for axis, (index, _) in EAR_AMPLITUDE_AXES.items():
        negative = float(configured_ears.get(f"{axis}_negative", base_scale))
        positive = float(configured_ears.get(f"{axis}_positive", base_scale))
        desired[index] = max(0.0, min(negative, positive))
    margin = np.zeros(source.shape[1], dtype=np.float64)
    ear_margin = math.radians(max(
        0.0, float(config.get("ear_trajectory_safety_margin_degrees", 2.0))
    ))
    for index, _ in EAR_AMPLITUDE_AXES.values():
        margin[index] = ear_margin
    return _bounded_uniform_scales(source, desired, margin)


def _shape_motion(
    motion: dict, code: str, phase: str, config: dict,
    uniform_scales: np.ndarray | None = None,
) -> dict:
    """Prepare one immutable BVH clip for continuous, limit-safe sampling."""
    result = dict(motion)
    enabled = bool(config.get("ear_trajectory_enabled", False))
    source = np.asarray(
        motion.get("raw_targets", motion["targets"]), dtype=np.float64
    )
    if not enabled:
        targets = np.asarray(motion["targets"], dtype=np.float64)
        result.update({
            "targets": targets,
            "tangents": _limited_tangents(targets, phase == "loop"),
            "interpolation": "linear",
            "uniform_scales": np.ones(targets.shape[1]),
            "source_fps": float(motion["fps"]),
        })
        return result

    margin = np.zeros(source.shape[1], dtype=np.float64)
    ear_margin = math.radians(max(
        0.0, float(config.get("ear_trajectory_safety_margin_degrees", 2.0))
    ))
    for index, _ in EAR_AMPLITUDE_AXES.values():
        margin[index] = ear_margin
    scales = (
        _configured_uniform_scales(source, code, config)
        if uniform_scales is None else np.asarray(uniform_scales, dtype=np.float64)
    )
    targets = source * scales[None, :]
    cyclic = phase == "loop" and code != "M3U0I0E0"
    ear_indices = np.asarray(
        tuple(index for index, _ in EAR_AMPLITUDE_AXES.values()), dtype=int
    )
    seam_mismatch = (
        float(np.max(np.abs(targets[-1, ear_indices] - targets[0, ear_indices])))
        if cyclic and len(targets) > 1 else 0.0
    )
    if cyclic and seam_mismatch > 1e-10:
        targets = _close_sleep_loop_seam(
            targets,
            float(motion["fps"]),
            float(config.get(
                "sleep_loop_seam_seconds" if code == SLEEP_MOTION_CODE
                else "loop_position_seam_seconds",
                0.4,
            )),
        )
    if not cyclic:
        targets = _smooth_noncyclic_ear_endpoints(
            targets,
            float(motion["fps"]),
            float(config.get("ear_endpoint_smoothing_seconds", 0.0)),
        )
    pitch_peak_smoothing = {
        "windows": (),
        "smoothed_frames": 0,
        "maximum_adjustment_degrees": 0.0,
    }
    if bool(config.get("ear_pitch_peak_smoothing_enabled", False)):
        targets, pitch_peak_smoothing = _smooth_pitch_dynamic_peaks(
            targets,
            float(motion["fps"]),
            cyclic,
            velocity_limit_deg_s=float(
                config.get("ear_pitch_peak_velocity_deg_s", 200.0)
            ),
            acceleration_limit_deg_s2=float(
                config.get("ear_pitch_peak_acceleration_deg_s2", 6000.0)
            ),
            jerk_limit_deg_s3=float(
                config.get("ear_pitch_peak_jerk_deg_s3", 150000.0)
            ),
            window_seconds=float(
                config.get("ear_pitch_peak_window_seconds", 0.2)
            ),
        )
    unclipped_targets = targets.copy()
    targets = np.clip(targets, JOINT_LIMITS[:, 0] + margin, JOINT_LIMITS[:, 1] - margin)
    tangents = _limited_tangents(targets, cyclic)
    if not cyclic and len(tangents):
        # A clip boundary is a planned rest state. Runtime quintic bridges then
        # connect the previous/next state without feeding a non-zero boundary
        # speed into the ear controller while the endpoint pose is held.
        tangents[0, ear_indices] = 0.0
        tangents[-1, ear_indices] = 0.0

    source_fps = float(motion["fps"])
    velocity, acceleration, jerk = _curve_peak_dynamics(
        targets, tangents, source_fps, cyclic
    )
    velocity_limit_enabled = bool(config.get("ear_velocity_limit_enabled", False))
    acceleration_limit_enabled = bool(
        config.get("ear_acceleration_limit_enabled", False)
    )
    jerk_limit_enabled = bool(config.get("ear_jerk_limit_enabled", False))
    velocity_limit = math.radians(max(
        1.0, float(config.get("ear_max_velocity_deg_s", 90.0))
    ))
    acceleration_limit = math.radians(max(
        1.0, float(config.get("ear_max_acceleration_deg_s2", 500.0))
    ))
    jerk_limit = math.radians(max(
        1.0, float(config.get("ear_max_jerk_deg_s3", 4000.0))
    ))
    time_scale = max(
        1.0,
        (float(np.max(velocity[ear_indices]) / velocity_limit)
         if velocity_limit_enabled else 1.0),
        (math.sqrt(float(np.max(acceleration[ear_indices]) / acceleration_limit))
         if acceleration_limit_enabled else 1.0),
        (float(np.max(jerk[ear_indices]) / jerk_limit) ** (1.0 / 3.0)
         if jerk_limit_enabled else 1.0),
    )
    fps = source_fps / time_scale
    clipped_frames = int(np.any(np.abs(targets - unclipped_targets) > 1e-8, axis=1).sum())
    result.update({
        "targets": targets,
        "tangents": tangents,
        "interpolation": "pchip_hermite",
        "uniform_scales": scales,
        "source_fps": source_fps,
        "fps": fps,
        "duration": len(targets) / fps,
        "time_scale": time_scale,
        "peak_velocity_rad_s": velocity / time_scale,
        "peak_acceleration_rad_s2": acceleration / (time_scale * time_scale),
        "peak_jerk_rad_s3": jerk / (time_scale * time_scale * time_scale),
        "clipped_frames": clipped_frames,
        "pitch_peak_smoothing": pitch_peak_smoothing,
    })
    return result


def audit_ear_trajectories(library: ActionLibrary) -> dict:
    """Scan every prepared clip and every loop-to-exit bridge before arming."""
    config = library.motion_shaping
    ear_indices = np.asarray(
        tuple(index for index, _ in EAR_AMPLITUDE_AXES.values()), dtype=int
    )
    pitch_indices = np.asarray((
        EAR_AMPLITUDE_AXES["left_pitch"][0],
        EAR_AMPLITUDE_AXES["right_pitch"][0],
    ), dtype=int)
    pitch_peak_smoothing_enabled = bool(
        config.get("ear_pitch_peak_smoothing_enabled", False)
    )
    pitch_peak_limits = np.radians(np.asarray((
        float(config.get("ear_pitch_peak_velocity_deg_s", 200.0)),
        float(config.get("ear_pitch_peak_acceleration_deg_s2", 6000.0)),
        float(config.get("ear_pitch_peak_jerk_deg_s3", 150000.0)),
    )))
    velocity_limit_enabled = bool(config.get("ear_velocity_limit_enabled", False))
    acceleration_limit_enabled = bool(
        config.get("ear_acceleration_limit_enabled", False)
    )
    jerk_limit_enabled = bool(config.get("ear_jerk_limit_enabled", False))
    configured_velocity_limit = math.radians(
        float(config.get("ear_max_velocity_deg_s", 90.0))
    )
    configured_acceleration_limit = math.radians(
        float(config.get("ear_max_acceleration_deg_s2", 500.0))
    )
    velocity_limit = configured_velocity_limit if velocity_limit_enabled else math.inf
    acceleration_limit = (
        configured_acceleration_limit if acceleration_limit_enabled else math.inf
    )
    configured_jerk_limit = math.radians(
        float(config.get("ear_max_jerk_deg_s3", 4000.0))
    )
    jerk_limit = configured_jerk_limit if jerk_limit_enabled else math.inf
    # MotionPlayer applies the visual/action blend duration as the minimum for
    # every non-emergency ear bridge. Audit the same runtime trajectory rather
    # than a shorter bridge that is never emitted in production.
    minimum = max(
        float(config.get("ear_bridge_min_seconds", 0.12)),
        float(config.get("motion_blend_seconds", 0.0)),
    )
    maximum = float(config.get("ear_bridge_max_seconds", 0.8))
    errors = []
    clips = {}
    maximum_bridge_step = 0.0
    maximum_direct_exit_jump = 0.0
    pitch_smoothed_clips = 0
    pitch_smoothed_frames = 0
    pitch_smoothing_windows = 0
    maximum_pitch_adjustment = 0.0
    for code, assets in library.actions.items():
        for index, path in enumerate(assets.motions):
            phase = assets.phases[index]
            motion = library.motion(path)
            targets = np.asarray(motion["targets"])
            tangents = np.asarray(motion.get("tangents", np.zeros_like(targets)))
            fps = float(motion["fps"])
            cyclic = phase == "loop" and code != "M3U0I0E0"
            velocity, acceleration, jerk = _curve_peak_dynamics(
                targets, tangents, fps, cyclic
            )
            position_seam = velocity_seam = None
            if cyclic:
                position_seam = float(np.max(np.abs(
                    targets[-1, ear_indices] - targets[0, ear_indices]
                )))
                velocity_seam = float(np.max(np.abs(
                    (tangents[-1, ear_indices] - tangents[0, ear_indices]) * fps
                )))
                if position_seam > math.radians(0.05):
                    errors.append(f"{code}/{path.name}: loop position seam")
                if velocity_seam > math.radians(0.5):
                    errors.append(f"{code}/{path.name}: loop velocity seam")
            if motion.get("clipped_frames", 0):
                errors.append(f"{code}/{path.name}: hard-clipped frames")
            if (velocity_limit_enabled and
                    float(np.max(velocity[ear_indices])) > velocity_limit * 1.001):
                errors.append(f"{code}/{path.name}: velocity limit")
            if (acceleration_limit_enabled and
                    float(np.max(acceleration[ear_indices])) > acceleration_limit * 1.001):
                errors.append(f"{code}/{path.name}: acceleration limit")
            if (jerk_limit_enabled and
                    float(np.max(jerk[ear_indices])) > jerk_limit * 1.001):
                errors.append(f"{code}/{path.name}: jerk limit")
            if pitch_peak_smoothing_enabled:
                pitch_peaks = (
                    float(np.max(velocity[pitch_indices])),
                    float(np.max(acceleration[pitch_indices])),
                    float(np.max(jerk[pitch_indices])),
                )
                pitch_labels = ("velocity", "acceleration", "jerk")
                for label, peak, limit in zip(
                    pitch_labels, pitch_peaks, pitch_peak_limits
                ):
                    if peak > limit * 1.001:
                        errors.append(
                            f"{code}/{path.name}: pitch peak {label} limit"
                        )
            pitch_report = motion.get("pitch_peak_smoothing", {
                "windows": (),
                "smoothed_frames": 0,
                "maximum_adjustment_degrees": 0.0,
            })
            if int(pitch_report.get("smoothed_frames", 0)) > 0:
                pitch_smoothed_clips += 1
            pitch_smoothed_frames += int(pitch_report.get("smoothed_frames", 0))
            pitch_smoothing_windows += len(pitch_report.get("windows", ()))
            maximum_pitch_adjustment = max(
                maximum_pitch_adjustment,
                float(pitch_report.get("maximum_adjustment_degrees", 0.0)),
            )
            clips[str(path)] = {
                "code": code,
                "phase": phase,
                "frames": len(targets),
                "fps": fps,
                "source_fps": float(motion.get("source_fps", fps)),
                "time_scale": float(motion.get("time_scale", 1.0)),
                "hard_clipped_frames": int(motion.get("clipped_frames", 0)),
                "loop_position_seam_degrees": (
                    math.degrees(position_seam) if position_seam is not None else None
                ),
                "loop_velocity_seam_deg_s": (
                    math.degrees(velocity_seam) if velocity_seam is not None else None
                ),
                "peak_velocity_deg_s": math.degrees(float(np.max(velocity[ear_indices]))),
                "peak_acceleration_deg_s2": math.degrees(
                    float(np.max(acceleration[ear_indices]))
                ),
                "peak_jerk_deg_s3": math.degrees(float(np.max(jerk[ear_indices]))),
                "uniform_ear_scales": {
                    axis: float(motion.get("uniform_scales", np.ones(7))[axis_index])
                    for axis, (axis_index, _) in EAR_AMPLITUDE_AXES.items()
                },
                "pitch_peak_smoothing": pitch_report,
            }

        loop_index = next(
            (index for index, phase in enumerate(assets.phases) if phase == "loop"), None
        )
        exit_index = next(
            (index for index, phase in enumerate(assets.phases) if phase == "exit"), None
        )
        if loop_index is None or exit_index is None:
            continue
        loop_motion = library.motion(assets.motions[loop_index])
        exit_motion = library.motion(assets.motions[exit_index])
        q1, v1, a1, _ = _sample_motion_curve(exit_motion, 0.0, False)
        loop_count = len(loop_motion["targets"])
        stride = max(1, loop_count // 64)
        for frame in range(0, loop_count, stride):
            q0, v0, a0, _ = _sample_motion_curve(loop_motion, float(frame), True)
            maximum_direct_exit_jump = max(
                maximum_direct_exit_jump,
                math.degrees(float(np.max(np.abs(q1[ear_indices] - q0[ear_indices])))),
            )
            bridge = _adaptive_quintic_bridge(
                q0, v0, a0, q1, v1, a1,
                started_at=0.0,
                minimum_seconds=minimum,
                maximum_seconds=maximum,
                velocity_limit=velocity_limit,
                acceleration_limit=acceleration_limit,
                jerk_limit=jerk_limit,
                target_path=assets.motions[exit_index],
                target_phase="exit",
            )
            previous = bridge.sample(0.0)[0]
            for sample_time in np.arange(0.02, bridge.duration + 0.019, 0.02):
                current = bridge.sample(min(sample_time, bridge.duration))[0]
                maximum_bridge_step = max(
                    maximum_bridge_step,
                    math.degrees(float(np.max(np.abs(
                        current[ear_indices] - previous[ear_indices]
                    )))),
                )
                previous = current
    return {
        "ok": not errors,
        "errors": errors,
        "clip_count": len(clips),
        "clips": clips,
        "maximum_direct_loop_exit_jump_degrees": maximum_direct_exit_jump,
        "maximum_bridged_20ms_step_degrees": maximum_bridge_step,
        "pitch_peak_smoothing": {
            "enabled": pitch_peak_smoothing_enabled,
            "velocity_limit_deg_s": math.degrees(pitch_peak_limits[0]),
            "acceleration_limit_deg_s2": math.degrees(pitch_peak_limits[1]),
            "jerk_limit_deg_s3": math.degrees(pitch_peak_limits[2]),
            "smoothed_clips": pitch_smoothed_clips,
            "smoothed_frames": pitch_smoothed_frames,
            "windows": pitch_smoothing_windows,
            "maximum_adjustment_degrees": maximum_pitch_adjustment,
        },
        "limits": {
            "velocity_enabled": velocity_limit_enabled,
            "velocity_deg_s": math.degrees(configured_velocity_limit),
            "acceleration_enabled": acceleration_limit_enabled,
            "acceleration_deg_s2": math.degrees(configured_acceleration_limit),
            "jerk_enabled": jerk_limit_enabled,
            "jerk_deg_s3": math.degrees(configured_jerk_limit),
        },
    }


def authored_head_angular_speed_statistics(library: ActionLibrary) -> dict:
    """Measure composite head speed on authored, clip-internal BVH edges."""
    speeds: list[np.ndarray] = []
    peak_speed = -1.0
    peak = None
    head_indices = np.asarray(HEAD_JOINT_INDICES)
    for code, assets in sorted(library.actions.items()):
        for motion_index, path in enumerate(assets.motions):
            motion = library.motion(path)
            targets = np.asarray(motion["targets"], dtype=np.float64)
            if len(targets) < 2:
                continue
            deltas = np.diff(targets[:, head_indices], axis=0)
            edge_speeds = np.rad2deg(np.linalg.norm(deltas, axis=1)) * float(
                motion["fps"]
            )
            speeds.append(edge_speeds)
            local_peak_index = int(np.argmax(edge_speeds))
            local_peak = float(edge_speeds[local_peak_index])
            if local_peak > peak_speed:
                peak_speed = local_peak
                peak = {
                    "peak_action_code": code,
                    "peak_phase": assets.phases[motion_index],
                    "peak_motion_path": str(path),
                    "peak_from_frame": local_peak_index,
                    "peak_to_frame": local_peak_index + 1,
                }
    if not speeds or peak is None:
        raise ValueError("action library contains no adjacent BVH head frames")
    all_speeds = np.concatenate(speeds)
    return {
        "edge_count": int(all_speeds.size),
        "peak_degrees_per_second": peak_speed,
        "percentile_99_9_degrees_per_second": float(
            np.percentile(all_speeds, 99.9)
        ),
        **peak,
    }


class HeadAngularVelocityLimiter:
    """Hard-limit the final pitch/roll/yaw joint-space velocity vector."""

    SAFETY_BYPASS_CODES = frozenset({"COMMAND_STOP", "SAFETY_OVERRIDE"})

    def __init__(
        self,
        *,
        max_speed_degrees_per_second: float,
        nominal_step_seconds: float,
        max_step_seconds: float,
        authored_statistics: dict | None = None,
    ):
        max_speed = float(max_speed_degrees_per_second)
        nominal_step = float(nominal_step_seconds)
        max_step = float(max_step_seconds)
        if not math.isfinite(max_speed) or max_speed <= 0.0:
            raise ValueError("head maximum angular speed must be finite and positive")
        if not math.isfinite(nominal_step) or nominal_step <= 0.0:
            raise ValueError("head limiter nominal step must be finite and positive")
        if not math.isfinite(max_step) or max_step <= 0.0:
            raise ValueError("head limiter maximum step must be finite and positive")
        self.max_speed_degrees_per_second = max_speed
        self.max_speed_radians_per_second = math.radians(max_speed)
        self.nominal_step_seconds = nominal_step
        self.max_step_seconds = max_step
        self.authored_statistics = dict(authored_statistics or {})
        self._last_pose = np.zeros(len(JOINT_NAMES), dtype=np.float64)
        self._last_at: float | None = None

    @staticmethod
    def _speed(delta_norm: float, seconds: float) -> float | None:
        if delta_norm <= 1e-15:
            return 0.0
        if seconds <= 0.0:
            return None
        return math.degrees(delta_norm) / seconds

    def apply(
        self,
        requested: np.ndarray,
        now: float,
        *,
        action_code: str | None,
    ) -> tuple[np.ndarray, dict]:
        target = np.asarray(requested, dtype=np.float64)
        timestamp = float(now)
        if target.shape != (len(JOINT_NAMES),) or not np.isfinite(target).all():
            raise ValueError("head limiter expects one finite seven-joint pose")
        if not math.isfinite(timestamp):
            raise ValueError("head limiter expects a finite timestamp")
        target = target.copy()
        head_indices = np.asarray(HEAD_JOINT_INDICES)
        target[head_indices] = np.clip(
            target[head_indices],
            JOINT_LIMITS[head_indices, 0],
            JOINT_LIMITS[head_indices, 1],
        )

        elapsed = (
            self.nominal_step_seconds
            if self._last_at is None
            else max(timestamp - self._last_at, 0.0)
        )
        effective_step = min(elapsed, self.max_step_seconds)
        previous = self._last_pose
        requested_delta = target[head_indices] - previous[head_indices]
        requested_delta_norm = float(np.linalg.norm(requested_delta))
        bypassed = str(action_code or "") in self.SAFETY_BYPASS_CODES

        output = target.copy()
        limited = False
        reason = "safety_bypass" if bypassed else "within_limit"
        if not bypassed:
            maximum_delta = self.max_speed_radians_per_second * effective_step
            if requested_delta_norm > maximum_delta + 1e-15:
                limited = True
                reason = "angular_speed"
                scale = maximum_delta / requested_delta_norm
                output[head_indices] = previous[head_indices] + requested_delta * scale

        output_delta_norm = float(
            np.linalg.norm(output[head_indices] - previous[head_indices])
        )
        requested_speed = self._speed(requested_delta_norm, effective_step)
        output_speed = self._speed(output_delta_norm, effective_step)
        self._last_pose = output.copy()
        if self._last_at is None or timestamp >= self._last_at:
            self._last_at = timestamp

        state = {
            "enabled": True,
            "action_code": str(action_code) if action_code is not None else None,
            "limited": limited,
            "bypassed": bypassed,
            "reason": reason,
            "coordinate_system": "pitch_roll_yaw_joint_velocity_vector",
            "max_angular_speed_degrees_per_second": (
                self.max_speed_degrees_per_second
            ),
            "elapsed_seconds": round(elapsed, 6),
            "effective_step_seconds": round(effective_step, 6),
            "requested_angular_speed_degrees_per_second": (
                round(requested_speed, 4) if requested_speed is not None else None
            ),
            "output_angular_speed_degrees_per_second": (
                round(output_speed, 4) if output_speed is not None else None
            ),
            "requested_head_degrees": [
                round(math.degrees(float(value)), 4)
                for value in target[head_indices]
            ],
            "output_head_degrees": [
                round(math.degrees(float(value)), 4)
                for value in output[head_indices]
            ],
            "authored_reference": self.authored_statistics,
        }
        return output, state


def _frame_speed_degrees(targets: np.ndarray, fps: float, cyclic: bool) -> np.ndarray:
    """Return the maximum seven-joint angular speed associated with each BVH frame."""
    frame_count = len(targets)
    if frame_count < 2:
        return np.zeros(frame_count, dtype=np.float64)
    edge_speed = np.rad2deg(np.max(np.abs(np.diff(targets, axis=0)), axis=1) * fps)
    speed = np.empty(frame_count, dtype=np.float64)
    speed[0], speed[-1] = edge_speed[0], edge_speed[-1]
    if frame_count > 2:
        speed[1:-1] = np.maximum(edge_speed[:-1], edge_speed[1:])
    if cyclic:
        seam_speed = math.degrees(float(np.max(np.abs(targets[0] - targets[-1]))) * fps)
        speed[0] = max(speed[0], seam_speed)
        speed[-1] = max(speed[-1], seam_speed)
    return speed


def _ordered_runs(mask: np.ndarray, cyclic: bool) -> list[np.ndarray]:
    """Return true runs, joining the first and last run for a cyclic clip."""
    count = len(mask)
    if count == 0 or not np.any(mask):
        return []
    if np.all(mask):
        return [np.arange(count)]
    starts = np.flatnonzero(mask & ~np.roll(mask, 1))
    if not cyclic and mask[0]:
        starts = np.concatenate((np.array([0]), starts[starts != 0]))
    runs = []
    for start in starts:
        indices = []
        index = int(start)
        while mask[index]:
            indices.append(index)
            index += 1
            if index == count:
                if cyclic:
                    index = 0
                else:
                    break
            if index == start:
                break
        runs.append(np.asarray(indices, dtype=np.int64))
    return runs


def _stationary_profile(
    targets: np.ndarray,
    fps: float,
    cyclic: bool,
    enter_threshold_degrees: float,
    exit_threshold_degrees: float,
    minimum_seconds: float,
    blend_seconds: float,
    mix_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute hysteretic stationary weights and source speeds at BVH frame rate."""
    speeds = _frame_speed_degrees(targets, fps, cyclic)
    seed = speeds <= enter_threshold_degrees
    minimum_frames = max(2, int(math.ceil(minimum_seconds * fps)) + 1)
    qualified_seed = np.zeros(len(targets), dtype=bool)
    for run in _ordered_runs(seed, cyclic):
        if len(run) >= minimum_frames:
            qualified_seed[run] = True

    active = np.zeros(len(targets), dtype=bool)
    exit_mask = speeds <= exit_threshold_degrees
    for run in _ordered_runs(exit_mask, cyclic):
        if np.any(qualified_seed[run]):
            active[run] = True

    weights = np.zeros(len(targets), dtype=np.float64)
    fade_frames = max(blend_seconds * fps, 1.0)
    for run in _ordered_runs(active, cyclic):
        if cyclic and len(run) == len(targets):
            weights[run] = mix_ratio
            continue
        last = len(run) - 1
        for offset, frame in enumerate(run):
            edge_ratio = min(offset / fade_frames, (last - offset) / fade_frames, 1.0)
            smooth = edge_ratio * edge_ratio * (3.0 - 2.0 * edge_ratio)
            weights[frame] = mix_ratio * smooth
    return weights, speeds


def _seamless_loop_targets(targets: np.ndarray, fps: float, seam_seconds: float) -> np.ndarray:
    """Crossfade the tail of an idle loop so its last and first samples match."""
    result = np.asarray(targets, dtype=np.float64).copy()
    if len(result) < 2:
        return result
    count = min(len(result), max(2, int(math.ceil(seam_seconds * fps)) + 1))
    first = result[0].copy()
    for offset, frame in enumerate(range(len(result) - count, len(result))):
        ratio = (offset + 1) / count
        smooth = ratio * ratio * (3.0 - 2.0 * ratio)
        result[frame] = result[frame] * (1.0 - smooth) + first * smooth
    result[-1] = first
    return result


def _interpolate(values: np.ndarray, position: float, cyclic: bool) -> np.ndarray | float:
    if len(values) == 0:
        raise ValueError("cannot interpolate an empty sequence")
    position = position % len(values) if cyclic else float(np.clip(position, 0.0, len(values) - 1))
    lower = int(math.floor(position))
    upper = (lower + 1) % len(values) if cyclic else min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] * (1.0 - fraction) + values[upper] * fraction


def _sample_motion_curve(
    motion: dict, position: float, cyclic: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    targets = np.asarray(motion["targets"], dtype=np.float64)
    fps = float(motion["fps"])
    if motion.get("interpolation") == "pchip_hermite":
        pose, velocity, acceleration, jerk = _hermite_state(
            targets, np.asarray(motion["tangents"]), position, cyclic
        )
        return (
            pose,
            velocity * fps,
            acceleration * fps * fps,
            jerk * fps * fps * fps,
        )
    pose = np.asarray(_interpolate(targets, position, cyclic), dtype=np.float64)
    if len(targets) < 2:
        zero = np.zeros_like(pose)
        return pose, zero, zero, zero
    normalized = position % len(targets) if cyclic else float(
        np.clip(position, 0.0, len(targets) - 1)
    )
    lower = int(math.floor(normalized))
    upper = (lower + 1) % len(targets) if cyclic else min(lower + 1, len(targets) - 1)
    velocity = (targets[upper] - targets[lower]) * fps
    zero = np.zeros_like(pose)
    return pose, velocity, zero, zero


@dataclass(frozen=True)
class _QuinticBridge:
    started_at: float
    duration: float
    coefficients: np.ndarray
    target_path: Path | None
    target_phase: str
    emergency: bool = False

    def sample(self, now: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        elapsed = float(np.clip(now - self.started_at, 0.0, self.duration))
        powers = np.asarray([elapsed ** index for index in range(6)])
        pose = powers @ self.coefficients
        velocity = np.asarray([
            0.0, 1.0, 2.0 * elapsed, 3.0 * elapsed ** 2,
            4.0 * elapsed ** 3, 5.0 * elapsed ** 4,
        ]) @ self.coefficients
        acceleration = np.asarray([
            0.0, 0.0, 2.0, 6.0 * elapsed,
            12.0 * elapsed ** 2, 20.0 * elapsed ** 3,
        ]) @ self.coefficients
        jerk = np.asarray([
            0.0, 0.0, 0.0, 6.0,
            24.0 * elapsed, 60.0 * elapsed ** 2,
        ]) @ self.coefficients
        return pose, velocity, acceleration, jerk, elapsed / self.duration


def _quintic_coefficients(
    q0: np.ndarray, v0: np.ndarray, a0: np.ndarray,
    q1: np.ndarray, v1: np.ndarray, a1: np.ndarray,
    duration: float,
) -> np.ndarray:
    duration = max(1e-6, float(duration))
    delta = q1 - q0
    t2, t3 = duration * duration, duration ** 3
    t4, t5 = duration ** 4, duration ** 5
    coefficients = np.zeros((6, len(q0)), dtype=np.float64)
    coefficients[0] = q0
    coefficients[1] = v0
    coefficients[2] = 0.5 * a0
    coefficients[3] = (
        20.0 * delta - (8.0 * v1 + 12.0 * v0) * duration
        - (3.0 * a0 - a1) * t2
    ) / (2.0 * t3)
    coefficients[4] = (
        -30.0 * delta + (14.0 * v1 + 16.0 * v0) * duration
        + (3.0 * a0 - 2.0 * a1) * t2
    ) / (2.0 * t4)
    coefficients[5] = (
        12.0 * delta - (6.0 * v1 + 6.0 * v0) * duration
        - (a0 - a1) * t2
    ) / (2.0 * t5)
    return coefficients


def _adaptive_quintic_bridge(
    q0: np.ndarray, v0: np.ndarray, a0: np.ndarray,
    q1: np.ndarray, v1: np.ndarray, a1: np.ndarray,
    *, started_at: float, minimum_seconds: float, maximum_seconds: float,
    velocity_limit: float, acceleration_limit: float, jerk_limit: float,
    target_path: Path | None, target_phase: str, emergency: bool = False,
) -> _QuinticBridge:
    duration = max(0.02, float(minimum_seconds))
    maximum = max(duration, float(maximum_seconds))
    ear_indices = np.asarray(
        tuple(index for index, _ in EAR_AMPLITUDE_AXES.values()), dtype=int
    )
    while True:
        coefficients = _quintic_coefficients(q0, v0, a0, q1, v1, a1, duration)
        peak_v = peak_a = peak_j = 0.0
        for elapsed in np.linspace(0.0, duration, 101):
            velocity = np.asarray([
                0.0, 1.0, 2.0 * elapsed, 3.0 * elapsed ** 2,
                4.0 * elapsed ** 3, 5.0 * elapsed ** 4,
            ]) @ coefficients
            acceleration = np.asarray([
                0.0, 0.0, 2.0, 6.0 * elapsed,
                12.0 * elapsed ** 2, 20.0 * elapsed ** 3,
            ]) @ coefficients
            jerk = np.asarray([
                0.0, 0.0, 0.0, 6.0,
                24.0 * elapsed, 60.0 * elapsed ** 2,
            ]) @ coefficients
            peak_v = max(peak_v, float(np.max(np.abs(velocity[ear_indices]))))
            peak_a = max(peak_a, float(np.max(np.abs(acceleration[ear_indices]))))
            peak_j = max(peak_j, float(np.max(np.abs(jerk[ear_indices]))))
        if (
            peak_v <= velocity_limit * (1.0 + 1e-6)
            and peak_a <= acceleration_limit * (1.0 + 1e-6)
            and peak_j <= jerk_limit * (1.0 + 1e-6)
        ) or duration >= maximum - 1e-9:
            return _QuinticBridge(
                float(started_at), duration, coefficients, target_path,
                target_phase, emergency,
            )
        duration = min(maximum, duration * 1.15)


def _snap_frame_position(position: float) -> float:
    """Remove floating-point fuzz when a timestamp lands on an exact BVH frame."""
    nearest = round(position)
    return float(nearest) if abs(position - nearest) <= 1e-9 else position


class StationaryIdleOverlay:
    """Runtime-only idle mixing for sustained low-speed sections of action BVHs."""

    BYPASS_CODES = {None, "M4U0I0E1", "SAFETY_OVERRIDE", "COMMAND_STOP"}

    def __init__(
        self,
        library: ActionLibrary,
        enabled: bool,
        mix_ratio: float,
        enter_threshold_degrees: float,
        exit_threshold_degrees: float,
        minimum_seconds: float,
        blend_seconds: float,
        idle_loop_seam_seconds: float,
    ):
        self.enabled = bool(enabled)
        self.mix_ratio = float(np.clip(mix_ratio, 0.0, 1.0))
        self.library = library
        self.enter_threshold_degrees = float(enter_threshold_degrees)
        self.exit_threshold_degrees = float(exit_threshold_degrees)
        self.minimum_seconds = max(0.0, float(minimum_seconds))
        self.blend_seconds = max(0.0, float(blend_seconds))
        self.profiles: dict[Path, tuple[np.ndarray, np.ndarray, bool]] = {}
        self._profile_lock = threading.Lock()
        self.idle_targets = np.zeros((1, 7), dtype=np.float64)
        self.idle_fps = 1.0
        if not self.enabled:
            return

        idle_assets = library.actions.get("M4U0I0E1")
        if not idle_assets or not idle_assets.motions:
            self.enabled = False
            return
        idle_index = next((index for index, phase in enumerate(idle_assets.phases)
                           if phase == "loop"), len(idle_assets.motions) - 1)
        idle_motion = library.motion(idle_assets.motions[idle_index])
        self.idle_targets = (
            np.asarray(idle_motion["targets"], dtype=np.float64).copy()
            if idle_motion.get("interpolation") == "pchip_hermite"
            else _seamless_loop_targets(
                idle_motion["targets"], idle_motion["fps"], idle_loop_seam_seconds
            )
        )
        self.idle_fps = float(idle_motion["fps"])

    def preload_action(self, code: str | None) -> None:
        """Build one action's overlay profiles without scanning the whole library."""
        if not self.enabled or code in self.BYPASS_CODES:
            return
        assets = self.library.actions.get(code)
        if not assets:
            return
        pending = []
        with self._profile_lock:
            known_paths = set(self.profiles)
        for index, path in enumerate(assets.motions):
            if path in known_paths:
                continue
            motion = self.library.motion(path)
            cyclic = code != "M3U0I0E0" and assets.phases[index] == "loop"
            weights, speeds = _stationary_profile(
                motion["targets"], float(motion["fps"]), cyclic,
                self.enter_threshold_degrees, self.exit_threshold_degrees,
                self.minimum_seconds, self.blend_seconds, self.mix_ratio)
            pending.append((path, (weights, speeds, cyclic)))
        if pending:
            with self._profile_lock:
                self.profiles.update(pending)

    def apply(self, code: str | None, path: Path | None, frame_position: float,
              pose: np.ndarray, now: float,
              terminal_hold_seconds: float = 0.0) -> tuple[np.ndarray, dict]:
        diagnostics = {
            "idle_overlay_active": False,
            "idle_mix_weight": 0.0,
            "idle_frame": None,
            "source_speed_degrees_per_second": None,
            "terminal_hold_active": False,
            "terminal_hold_seconds": max(0.0, float(terminal_hold_seconds)),
        }
        if not self.enabled or code in self.BYPASS_CODES or path is None:
            return pose, diagnostics
        with self._profile_lock:
            profile = self.profiles.get(path)
        if profile is None:
            # Direct MotionPlayer users retain lazy first-use behavior. The
            # physical output worker preloads this profile before declaring an
            # action ready, so its real-time loop never performs this work.
            self.preload_action(code)
            with self._profile_lock:
                profile = self.profiles.get(path)
        if profile is None:
            return pose, diagnostics
        weights, speeds, cyclic = profile
        weight = float(_interpolate(weights, frame_position, cyclic))
        source_speed = float(_interpolate(speeds, frame_position, cyclic))
        if terminal_hold_seconds >= self.minimum_seconds:
            if self.blend_seconds <= 0.0:
                hold_ratio = 1.0
            else:
                hold_ratio = float(np.clip(
                    (terminal_hold_seconds - self.minimum_seconds) / self.blend_seconds,
                    0.0, 1.0))
            smooth = hold_ratio * hold_ratio * (3.0 - 2.0 * hold_ratio)
            terminal_weight = self.mix_ratio * smooth
            if terminal_weight > weight:
                weight = terminal_weight
                source_speed = 0.0
                diagnostics["terminal_hold_active"] = terminal_weight > 0.0
        diagnostics["source_speed_degrees_per_second"] = source_speed
        if weight <= 0.0:
            return pose, diagnostics
        idle_position = (now * self.idle_fps) % len(self.idle_targets)
        idle_pose = np.asarray(_interpolate(self.idle_targets, idle_position, True))
        diagnostics.update({
            "idle_overlay_active": True,
            "idle_mix_weight": weight,
            "idle_frame": idle_position,
        })
        return pose * (1.0 - weight) + idle_pose * weight, diagnostics


class MotionPlayer:
    def __init__(
        self,
        library: ActionLibrary,
        blend_seconds: float = 0.35,
        *,
        idle_overlay_enabled: bool = False,
        idle_mix_ratio: float = 0.5,
        stationary_speed_threshold_degrees: float = 5.0,
        stationary_exit_speed_threshold_degrees: float = 8.0,
        stationary_min_seconds: float = 0.5,
        stationary_blend_seconds: float = 0.2,
        idle_loop_seam_seconds: float = 0.2,
        motion_amplitude_scale: float = 1.0,
        idle_dm_motion_amplitude_scale: dict[str, float] | None = None,
        ear_motion_amplitude_scale: dict[str, float] | None = None,
        environment_motion_variation_enabled: bool = False,
        environment_yaw_scale_min: float = 0.85,
        environment_yaw_scale_max: float = 1.15,
        environment_yaw_limit_degrees: float = 30.0,
        random_seed: int | None = None,
        ear_trajectory_enabled: bool = False,
        ear_bridge_min_seconds: float = 0.12,
        ear_bridge_max_seconds: float = 0.8,
        ear_exit_phase_search_seconds: float = 0.15,
        ear_velocity_limit_enabled: bool = False,
        ear_acceleration_limit_enabled: bool = False,
        ear_jerk_limit_enabled: bool = False,
        ear_max_velocity_deg_s: float = 90.0,
        ear_max_acceleration_deg_s2: float = 500.0,
        ear_max_jerk_deg_s3: float = 4000.0,
    ):
        self.library = library
        self.blend_seconds = blend_seconds
        self.idle_overlay = StationaryIdleOverlay(
            library, idle_overlay_enabled, idle_mix_ratio,
            stationary_speed_threshold_degrees, stationary_exit_speed_threshold_degrees,
            stationary_min_seconds, stationary_blend_seconds, idle_loop_seam_seconds)
        self.motion_amplitude_scale = float(motion_amplitude_scale)
        if not math.isfinite(self.motion_amplitude_scale) or self.motion_amplitude_scale < 0.0:
            raise ValueError("motion amplitude scale must be finite and non-negative")
        self.idle_dm_motion_amplitude_scale = {
            axis: self.motion_amplitude_scale for axis in IDLE_DM_AMPLITUDE_AXES
        }
        if idle_dm_motion_amplitude_scale is not None:
            if not isinstance(idle_dm_motion_amplitude_scale, dict):
                raise ValueError("idle DM motion amplitude scale must be a table")
            unknown = set(idle_dm_motion_amplitude_scale) - set(IDLE_DM_AMPLITUDE_AXES)
            if unknown:
                raise ValueError(
                    "unknown idle DM motion amplitude scale key(s): "
                    + ", ".join(sorted(unknown))
                )
            for axis, raw_scale in idle_dm_motion_amplitude_scale.items():
                scale = float(raw_scale)
                if not math.isfinite(scale) or scale < 0.0:
                    raise ValueError(
                        f"idle DM motion amplitude scale {axis} must be finite and non-negative"
                    )
                self.idle_dm_motion_amplitude_scale[axis] = scale
        scale_keys = {
            f"{axis}_{direction}"
            for axis in EAR_AMPLITUDE_AXES
            for direction in ("negative", "positive")
        }
        self.ear_motion_amplitude_scale = {
            key: self.motion_amplitude_scale for key in scale_keys
        }
        if ear_motion_amplitude_scale is not None:
            if not isinstance(ear_motion_amplitude_scale, dict):
                raise ValueError("ear motion amplitude scale must be a table")
            unknown = set(ear_motion_amplitude_scale) - scale_keys
            if unknown:
                raise ValueError(
                    "unknown ear motion amplitude scale key(s): "
                    + ", ".join(sorted(unknown))
                )
            for key, raw_scale in ear_motion_amplitude_scale.items():
                scale = float(raw_scale)
                if not math.isfinite(scale) or scale < 0.0:
                    raise ValueError(
                        f"ear motion amplitude scale {key} must be finite and non-negative"
                    )
                self.ear_motion_amplitude_scale[key] = scale
        self.environment_motion_variation_enabled = bool(
            environment_motion_variation_enabled
        )
        scale_min = float(environment_yaw_scale_min)
        scale_max = float(environment_yaw_scale_max)
        if not math.isfinite(scale_min) or not math.isfinite(scale_max):
            raise ValueError("environment yaw scale bounds must be finite")
        self.environment_yaw_scale_min = max(0.0, min(scale_min, scale_max))
        self.environment_yaw_scale_max = max(
            self.environment_yaw_scale_min, max(scale_min, scale_max)
        )
        yaw_limit = abs(float(environment_yaw_limit_degrees))
        if not math.isfinite(yaw_limit):
            raise ValueError("environment yaw limit must be finite")
        joint_yaw_limit = math.degrees(
            min(abs(JOINT_LIMITS[YAW_INDEX, 0]), abs(JOINT_LIMITS[YAW_INDEX, 1]))
        )
        self.environment_yaw_limit_degrees = min(yaw_limit, joint_yaw_limit)
        self.ear_trajectory_enabled = bool(ear_trajectory_enabled)
        self.ear_bridge_min_seconds = max(0.02, float(ear_bridge_min_seconds))
        self.ear_bridge_max_seconds = max(
            self.ear_bridge_min_seconds, float(ear_bridge_max_seconds)
        )
        self.ear_exit_phase_search_seconds = max(
            0.0, min(0.2, float(ear_exit_phase_search_seconds))
        )
        self.ear_velocity_limit = (
            math.radians(max(1.0, float(ear_max_velocity_deg_s)))
            if ear_velocity_limit_enabled else math.inf
        )
        self.ear_acceleration_limit = (
            math.radians(max(1.0, float(ear_max_acceleration_deg_s2)))
            if ear_acceleration_limit_enabled else math.inf
        )
        self.ear_jerk_limit = (
            math.radians(max(1.0, float(ear_max_jerk_deg_s3)))
            if ear_jerk_limit_enabled else math.inf
        )
        self._rng = np.random.default_rng(random_seed)
        self._environment_instance_id = 0
        self._last_environment_direction: dict[str, int] = {}
        self._environment_motion = EnvironmentMotionVariation(
            yaw_limit_degrees=self.environment_yaw_limit_degrees
        )
        self.code: str | None = None
        self.variant: str | None = None
        self.audio_override_code: str | None = None
        self.pending: tuple[str, str | None] | None = None
        self.segment_index = 0
        self.started_at = 0.0
        self.last_pose = np.zeros(7)
        self.last_velocity = np.zeros(7)
        self.last_acceleration = np.zeros(7)
        self.blend_from = np.zeros(7)
        self.blend_at = 0.0
        self.bridge: _QuinticBridge | None = None
        self.exit_bridge_due_at: float | None = None
        self._last_commit_at: float | None = None
        self._last_committed_pose: np.ndarray | None = None
        # Keep the derivative history of the final pose sent to the outputs
        # separate from the analytic BVH state. ``sample()`` refreshes
        # ``last_velocity`` with the current curve velocity before overlays are
        # committed, so it cannot serve as the previous output velocity.
        self._last_committed_velocity: np.ndarray | None = None

    def _begin_motion_instance(self, code: str) -> None:
        self._environment_instance_id += 1
        active = (
            self.environment_motion_variation_enabled
            and code in ENVIRONMENT_MOTION_VARIATION_CODES
        )
        if not active:
            self._environment_motion = EnvironmentMotionVariation(
                instance_id=self._environment_instance_id,
                yaw_limit_degrees=self.environment_yaw_limit_degrees,
            )
            return
        previous = self._last_environment_direction.get(code)
        if previous is None:
            direction = -1 if self._rng.random() < 0.5 else 1
        else:
            direction = -previous
        self._last_environment_direction[code] = direction
        yaw_scale = float(
            self._rng.uniform(
                self.environment_yaw_scale_min,
                self.environment_yaw_scale_max,
            )
        )
        self._environment_motion = EnvironmentMotionVariation(
            active=True,
            instance_id=self._environment_instance_id,
            direction_multiplier=direction,
            yaw_scale=yaw_scale,
            yaw_limit_degrees=self.environment_yaw_limit_degrees,
        )

    def _apply_environment_motion_variation(self, pose: np.ndarray) -> np.ndarray:
        if not self._environment_motion.active:
            return np.asarray(pose, dtype=np.float64)
        result = np.asarray(pose, dtype=np.float64).copy()
        yaw_delta = result[YAW_INDEX] - ENVIRONMENT_YAW_NEUTRAL_RADIANS
        varied_yaw = ENVIRONMENT_YAW_NEUTRAL_RADIANS + (
            self._environment_motion.direction_multiplier
            * self._environment_motion.yaw_scale
            * yaw_delta
        )
        yaw_limit = math.radians(self.environment_yaw_limit_degrees)
        result[YAW_INDEX] = float(np.clip(varied_yaw, -yaw_limit, yaw_limit))
        return result

    def _activate(self, code: str, now: float, variant: str | None = None) -> None:
        self._begin_motion_instance(code)
        self.code = code
        _, self.variant = self.library.variant_motion(code, variant)
        self.audio_override_code = None
        self.pending = None
        self.exit_bridge_due_at = None
        self.segment_index = 0
        self.started_at = now
        self.blend_from = self.last_pose.copy()
        self.blend_at = now
        if self.ear_trajectory_enabled:
            self._start_bridge(now, emergency=code in {"SAFETY_OVERRIDE", "COMMAND_STOP"})

    def _start_bridge(self, now: float, emergency: bool = False) -> None:
        path = None
        phase = "safe" if emergency else "once"
        if emergency or self.code in {None, "SAFETY_OVERRIDE", "COMMAND_STOP"}:
            target_pose = np.zeros(7, dtype=np.float64)
            target_velocity = np.zeros(7, dtype=np.float64)
            target_acceleration = np.zeros(7, dtype=np.float64)
        else:
            assets = self.library.actions.get(self.code)
            if not assets or not assets.motions:
                return
            path = assets.motions[self.segment_index]
            phase = assets.phases[self.segment_index]
            motion = self.library.motion(path)
            target_pose, target_velocity, target_acceleration, _ = _sample_motion_curve(
                motion, 0.0, cyclic=phase == "loop"
            )
            target_pose = self._apply_environment_motion_variation(target_pose)
            if self._environment_motion.active:
                yaw_gain = (
                    self._environment_motion.direction_multiplier
                    * self._environment_motion.yaw_scale
                )
                target_velocity[YAW_INDEX] *= yaw_gain
                target_acceleration[YAW_INDEX] *= yaw_gain
        minimum = max(
            self.ear_bridge_min_seconds,
            0.0 if emergency else float(self.blend_seconds),
        )
        self.bridge = _adaptive_quintic_bridge(
            self.last_pose.copy(), self.last_velocity.copy(), self.last_acceleration.copy(),
            np.asarray(target_pose), np.asarray(target_velocity),
            np.asarray(target_acceleration),
            started_at=now,
            minimum_seconds=minimum,
            maximum_seconds=self.ear_bridge_max_seconds,
            velocity_limit=self.ear_velocity_limit,
            acceleration_limit=self.ear_acceleration_limit,
            jerk_limit=self.ear_jerk_limit,
            target_path=path,
            target_phase=phase,
            emergency=emergency,
        )
        self.started_at = now + self.bridge.duration

    def _activate_sleep_loop_from_current_pose(self, now: float) -> None:
        """Skip both boundary clips and enter the closest sleep-loop pose."""
        assets = self.library.actions.get(SLEEP_MOTION_CODE)
        if not assets or not assets.motions:
            self._activate(SLEEP_MOTION_CODE, now)
            return
        loop_index = next(
            (index for index, phase in enumerate(assets.phases) if phase == "loop"),
            None,
        )
        if loop_index is None:
            self._activate(SLEEP_MOTION_CODE, now)
            return
        motion = self.library.motion(assets.motions[loop_index])
        targets = np.asarray(motion["targets"], dtype=np.float64)
        fps = float(motion["fps"])
        if not len(targets) or fps <= 0.0:
            self._activate(SLEEP_MOTION_CODE, now)
            return
        if self.last_pose.shape == (targets.shape[1],) and np.isfinite(self.last_pose).all():
            distances = np.sum((targets - self.last_pose[None, :]) ** 2, axis=1)
            matched_frame = int(np.argmin(distances))
        else:
            matched_frame = 0

        self._begin_motion_instance(SLEEP_MOTION_CODE)
        self.code = SLEEP_MOTION_CODE
        self.variant = None
        self.audio_override_code = None
        self.pending = None
        self.segment_index = loop_index
        self.started_at = now - (matched_frame + 1e-6) / fps
        self.blend_from = self.last_pose.copy()
        self.blend_at = now
        if self.ear_trajectory_enabled:
            # Preserve the matched phase target, but bridge from the current
            # planned q/v/a before advancing the sleep loop clock.
            self.started_at = now
            self._start_bridge(now)

    def _activate_half_awake_exit(self, now: float) -> None:
        """Wake from sleep by starting directly at the half-awake exit clip."""
        assets = self.library.actions.get(HALF_AWAKE_MOTION_CODE)
        if not assets or not assets.motions:
            self._activate(HALF_AWAKE_MOTION_CODE, now)
            return
        exit_index = next(
            (index for index, phase in enumerate(assets.phases) if phase == "exit"),
            None,
        )
        if exit_index is None:
            self._activate(HALF_AWAKE_MOTION_CODE, now)
            return

        self._begin_motion_instance(HALF_AWAKE_MOTION_CODE)
        self.code = HALF_AWAKE_MOTION_CODE
        self.variant = None
        self.audio_override_code = SLEEP_MOTION_CODE
        self.pending = None
        self.segment_index = exit_index
        self.started_at = now
        self.blend_from = self.last_pose.copy()
        self.blend_at = now
        if self.ear_trajectory_enabled:
            self._start_bridge(now)

    def request(self, code: str, now: float, variant: str | None = None) -> None:
        _, selected_variant = self.library.variant_motion(code, variant)
        request = (code, selected_variant)
        if code in {"SAFETY_OVERRIDE", "COMMAND_STOP"}:
            self._activate(code, now)
            return
        if request == (self.code, self.variant) or request == self.pending:
            return
        if self.code is None or self.code in {"SAFETY_OVERRIDE", "COMMAND_STOP"}:
            self._activate(code, now, selected_variant)
            return
        if self.code == SLEEP_MOTION_CODE and code == HALF_AWAKE_MOTION_CODE:
            self._activate_half_awake_exit(now)
            return
        if self.code == HALF_AWAKE_MOTION_CODE and code == SLEEP_MOTION_CODE:
            self._activate_sleep_loop_from_current_pose(now)
            return
        current = self.library.actions.get(self.code)
        if current and len(current.motions) >= 3 and self.segment_index < len(current.motions) - 1:
            self.pending = request
            delay = 0.0
            if (
                self.ear_trajectory_enabled
                and current.phases[self.segment_index] == "loop"
                and self.ear_exit_phase_search_seconds > 0.0
            ):
                loop_motion = self.library.motion(current.motions[self.segment_index])
                exit_motion = self.library.motion(current.motions[-1])
                position = max(0.0, now - self.started_at) * float(loop_motion["fps"])
                maximum_frames = int(math.ceil(
                    self.ear_exit_phase_search_seconds * float(loop_motion["fps"])
                ))
                exit_pose = np.asarray(exit_motion["targets"][0])
                ear_indices = np.asarray(
                    tuple(index for index, _ in EAR_AMPLITUDE_AXES.values()), dtype=int
                )
                candidates = []
                for offset in range(maximum_frames + 1):
                    loop_pose, _, _, _ = _sample_motion_curve(
                        loop_motion, position + offset, cyclic=True
                    )
                    distance = float(np.sum(
                        (loop_pose[ear_indices] - exit_pose[ear_indices]) ** 2
                    ))
                    candidates.append((distance, offset))
                _, best_offset = min(candidates)
                delay = best_offset / float(loop_motion["fps"])
            if delay > 1e-6:
                self.exit_bridge_due_at = now + delay
            else:
                self.segment_index = len(current.motions) - 1
                self.started_at = now
                if self.ear_trajectory_enabled:
                    self._start_bridge(now)
        else:
            self._activate(code, now, selected_variant)

    def sample(self, now: float) -> dict:
        if self.exit_bridge_due_at is not None and now >= self.exit_bridge_due_at:
            assets = self.library.actions.get(self.code)
            due_at = self.exit_bridge_due_at
            self.exit_bridge_due_at = None
            if assets and len(assets.motions) >= 3:
                self.segment_index = len(assets.motions) - 1
                self.started_at = due_at
                self._start_bridge(due_at)
        terminal_hold_seconds = 0.0
        motion: dict = {}
        frame_count = 0
        motion_blend_weight = 1.0
        bridge_duration = 0.0
        bridge_progress = 1.0
        phase_frame = 0
        phase_elapsed_seconds = 0.0
        velocity = np.zeros(7, dtype=np.float64)
        acceleration = np.zeros(7, dtype=np.float64)
        jerk = np.zeros(7, dtype=np.float64)
        bridge_active = False
        if self.bridge is not None and now < self.bridge.started_at + self.bridge.duration:
            bridge_active = True
            pose, velocity, acceleration, jerk, bridge_ratio = self.bridge.sample(now)
            phase = "safety_deceleration" if self.bridge.emergency else "bridge"
            frame = phase_frame = 0
            fps = 1.0 / max(self.bridge.duration, 1e-6)
            path = self.bridge.target_path
            if path is not None:
                motion = self.library.motion(path)
                frame_count = len(motion["targets"])
            frame_position = 0.0
            motion_blend_weight = float(bridge_ratio)
            bridge_duration = self.bridge.duration
            bridge_progress = float(bridge_ratio)
        else:
            if self.bridge is not None:
                self.started_at = self.bridge.started_at + self.bridge.duration
                self.bridge = None
        if not bridge_active and self.code in {None, "SAFETY_OVERRIDE", "COMMAND_STOP"}:
            pose, phase, frame, fps, path = np.zeros(7), "safe", 0, 100.0, None
            frame_position = 0.0
        elif not bridge_active:
            assets = self.library.actions.get(self.code)
            if assets is None or not assets.motions:
                pose, phase, frame, fps, path = np.zeros(7), "unavailable", 0, 100.0, None
                frame_position = 0.0
            else:
                variant_path, selected_variant = self.library.variant_motion(self.code, self.variant)
                if variant_path is not None:
                    path = variant_path
                    motion = self.library.motion(path)
                    frame_count = len(motion["targets"])
                    elapsed = max(0.0, now - self.started_at)
                    phase_elapsed_seconds = elapsed
                    raw_position = _snap_frame_position(elapsed * motion["fps"])
                    frame_position = min(raw_position, len(motion["targets"]) - 1)
                    terminal_hold_seconds = max(
                        0.0, elapsed - (len(motion["targets"]) - 1) / motion["fps"])
                    frame = int(frame_position)
                    phase_frame = frame
                    pose, velocity, acceleration, jerk = _sample_motion_curve(
                        motion, frame_position, cyclic=False)
                    phase, fps = selected_variant, motion["fps"]
                else:
                    while True:
                        path = assets.motions[self.segment_index]
                        motion = self.library.motion(path)
                        frame_count = len(motion["targets"])
                        elapsed = max(0.0, now - self.started_at)
                        phase_elapsed_seconds = elapsed
                        frame_position = _snap_frame_position(elapsed * motion["fps"])
                        frame = int(frame_position)
                        phase_frame = frame
                        if frame < len(motion["targets"]):
                            break
                        phase_now = assets.phases[self.segment_index]
                        if phase_now == "entry" and self.segment_index + 1 < len(assets.motions):
                            self.segment_index += 1
                            self.started_at += motion["duration"]
                            if self.ear_trajectory_enabled:
                                # Authored clips do not always share the same boundary
                                # q/v/a. Bridge from the last pose actually emitted by
                                # the previous clip to the first state of the next clip
                                # instead of exposing that discontinuity to the servo.
                                self._start_bridge(now)
                                return self.sample(now)
                            continue
                        if phase_now == "loop":
                            phase_frame = frame
                            frame_position %= len(motion["targets"])
                            frame = int(frame_position)
                            break
                        if phase_now == "exit" and self.pending:
                            target, target_variant = self.pending
                            self._activate(target, now, target_variant)
                            return self.sample(now)
                        frame = len(motion["targets"]) - 1
                        frame_position = float(frame)
                        terminal_hold_seconds = max(
                            0.0, elapsed - frame_position / motion["fps"])
                        break
                    phase, fps = assets.phases[self.segment_index], motion["fps"]
                    pose, velocity, acceleration, jerk = _sample_motion_curve(
                        motion, frame_position, cyclic=phase == "loop")
        if bridge_active:
            overlay = {
                "idle_overlay_active": False,
                "idle_mix_weight": 0.0,
                "idle_frame": None,
                "source_speed_degrees_per_second": None,
                "terminal_hold_active": False,
                "terminal_hold_seconds": 0.0,
            }
        else:
            pose = self._apply_environment_motion_variation(pose)
            pose, overlay = self.idle_overlay.apply(
                self.code, path, frame_position, pose, now, terminal_hold_seconds)
        if not bridge_active and motion.get("interpolation") != "pchip_hermite" and (
            self.motion_amplitude_scale != 1.0 or any(
            scale != 1.0 for scale in self.ear_motion_amplitude_scale.values()
        ) or (
            self.code == IDLE_MOTION_CODE and any(
                scale != 1.0
                for scale in self.idle_dm_motion_amplitude_scale.values()
            )
        )):
            pose = self._apply_motion_amplitude_scale(pose)
        if (not self.ear_trajectory_enabled and now - self.blend_at < self.blend_seconds
                and self.blend_seconds > 0):
            ratio = np.clip((now - self.blend_at) / self.blend_seconds, 0.0, 1.0)
            smooth = ratio * ratio * (3.0 - 2.0 * ratio)
            pose = self.blend_from + smooth * (pose - self.blend_from)
            motion_blend_weight = float(smooth)
        self.last_pose = np.asarray(pose, dtype=np.float64)
        self.last_velocity = np.asarray(velocity, dtype=np.float64)
        self.last_acceleration = np.asarray(acceleration, dtype=np.float64)
        return {"code": self.code, "variant": self.variant,
                "audio_code": self.audio_override_code or self.code, "phase": phase,
                "frame": int(frame), "frame_count": int(frame_count), "fps": float(fps),
                "phase_frame": int(phase_frame),
                "phase_elapsed_seconds": float(phase_elapsed_seconds),
                "motion_path": str(path) if path else None, "joints": self.last_pose.copy(),
                "joint_velocity": velocity.copy(),
                "joint_acceleration": acceleration.copy(),
                "joint_jerk": jerk.copy(),
                "motion_blend_weight": motion_blend_weight,
                "bridge_active": bridge_active,
                "bridge_duration_seconds": bridge_duration,
                "bridge_progress": bridge_progress,
                "exit_phase_waiting": self.exit_bridge_due_at is not None,
                "trajectory_interpolation": motion.get("interpolation", "linear"),
                "trajectory_time_scale": float(motion.get("time_scale", 1.0)),
                "environment_motion": self._environment_motion.as_dict(),
                **overlay}

    def _apply_motion_amplitude_scale(self, pose: np.ndarray) -> np.ndarray:
        source = np.asarray(pose, dtype=np.float64)
        scaled = source * self.motion_amplitude_scale
        if self.code == IDLE_MOTION_CODE:
            for axis, index in IDLE_DM_AMPLITUDE_AXES.items():
                scaled[index] = (
                    source[index] * self.idle_dm_motion_amplitude_scale[axis]
                )
        for axis, (index, physical_sign) in EAR_AMPLITUDE_AXES.items():
            physical_offset = source[index] * physical_sign
            direction = "positive" if physical_offset >= 0.0 else "negative"
            scaled[index] = source[index] * self.ear_motion_amplitude_scale[
                f"{axis}_{direction}"
            ]
        # Legacy/unshaped test libraries may intentionally contain values just
        # outside the production limits. Only clip an axis when this method
        # actually scales it; production motions are uniformly bounded during
        # ActionLibrary preparation and always receive the final safety clip.
        changed = np.abs(scaled - source) > 1e-12
        scaled[changed] = np.clip(
            scaled, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]
        )[changed]
        return scaled

    def commit_output_pose(self, pose: np.ndarray, now: float | None = None) -> None:
        """Remember the actual displayed pose after caller-side overlays.

        Action activation uses ``last_pose`` as its blend origin. Committing
        spatial attention here keeps the next action continuous with what the
        robot was physically displaying, rather than with the unmodified BVH.
        """
        value = np.asarray(pose, dtype=np.float64)
        if value.shape != (len(JOINT_NAMES),) or not np.isfinite(value).all():
            raise ValueError("output pose must contain seven finite joint values")
        clipped = np.clip(value, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        if (now is not None and self._last_commit_at is not None
                and self._last_committed_pose is not None):
            dt = float(now) - self._last_commit_at
            if 1e-4 <= dt <= 0.1:
                velocity = (clipped - self._last_committed_pose) / dt
                if self._last_committed_velocity is None:
                    # One position interval establishes the first output
                    # velocity; two are required for an output acceleration.
                    self.last_acceleration = np.zeros_like(velocity)
                else:
                    self.last_acceleration = (
                        velocity - self._last_committed_velocity
                    ) / dt
                self.last_velocity = velocity
                self._last_committed_velocity = velocity.copy()
            else:
                # Do not differentiate across a scheduler pause or stale
                # output interval.
                self._last_committed_velocity = None
        else:
            self._last_committed_velocity = None
        self.last_pose = clipped
        self._last_committed_pose = clipped.copy()
        self._last_commit_at = float(now) if now is not None else self._last_commit_at


def _png_expression_frame(library: ActionLibrary, sample: dict) -> Path | None:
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


def _catalog_phase(action: dict, sample: dict) -> str | None:
    motion_path = sample.get("motion_path")
    if motion_path:
        mapped = action.get("clip_phases", {}).get(Path(str(motion_path)).name)
        if mapped:
            return str(mapped)
    phase = str(sample.get("phase") or "")
    phases = action.get("phases", {})
    if phase in phases:
        return phase
    aliases = {"once": "single", "single": "once"}
    alias = aliases.get(phase)
    return alias if alias in phases else None


def _catalog_rule(action: dict, sample: dict) -> tuple[str, dict] | None:
    phase = _catalog_phase(action, sample)
    if phase is None:
        return None
    frame = max(0, int(sample.get("frame", 0)))
    for rule in action.get("phases", {}).get(phase, ()):
        start, end = rule["local_bvh_frames"]
        if frame >= int(start) and (end is None or frame <= int(end)):
            return phase, rule
    return None


def _sample_frame_count(library: ActionLibrary, assets: ActionAssets, sample: dict) -> int:
    value = sample.get("frame_count")
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    motion_path = sample.get("motion_path")
    if motion_path:
        name = Path(str(motion_path)).name
        known_path = next((path for path in assets.motions if path.name == name), None)
        if known_path is not None:
            return len(library.motion(known_path)["targets"])
    if len(assets.motions) == 1:
        return len(library.motion(assets.motions[0])["targets"])
    return 0


def _catalog_lottie_frame(
    *,
    motion_frame: int,
    motion_frame_count: int,
    motion_fps: float,
    source_fps: float,
    local_range: list,
    source_range: list,
    playback: str,
    source_time_seconds: float | None = None,
) -> int:
    """Map one action phase to a native-rate absolute Lottie frame."""
    local_start, local_end = int(local_range[0]), local_range[1]
    source_start, source_end = map(int, source_range)
    offset = max(0, motion_frame - local_start)
    source_span = source_end - source_start
    source_count = source_span + 1

    if playback == "hold":
        source_offset = 0
    elif playback in {"source_time", "fit"}:
        if source_fps <= 0:
            source_offset = 0
        else:
            if source_time_seconds is None:
                elapsed_seconds = offset / motion_fps if motion_fps > 0 else 0.0
            else:
                elapsed_seconds = max(
                    0.0,
                    float(source_time_seconds)
                    - (local_start / motion_fps if motion_fps > 0 else 0.0),
                )
            native_offset = math.floor(elapsed_seconds * source_fps + 1e-9)
            source_offset = (
                native_offset % source_count
                if playback == "source_time"
                else min(native_offset, source_span)
            )
    else:
        raise ValueError(f"unsupported catalog playback: {playback!r}")
    return source_start + source_offset


def _catalog_display_frame(
    library: ActionLibrary, assets: ActionAssets, sample: dict
) -> dict | None:
    action = library.catalog_action(assets.code)
    if action is None:
        return None
    selected = _catalog_rule(action, sample)
    if selected is None:
        return None
    phase, rule = selected
    source = library.catalog_source(str(rule["source"]))
    clip_name = str(rule["clip"])
    source_range = source["clips"][clip_name]
    motion_frame = max(0, int(sample.get("frame", 0)))
    motion_frame_count = _sample_frame_count(library, assets, sample)
    motion_fps = float(sample.get("fps", 0.0))
    playback = str(rule["playback"])
    phase_frame = max(0, int(sample.get("phase_frame", motion_frame)))
    phase_elapsed_seconds = sample.get("phase_elapsed_seconds")
    if phase_elapsed_seconds is None:
        source_time_frame = (
            phase_frame if str(sample.get("phase") or "") == "loop" else motion_frame
        )
        phase_elapsed_seconds = (
            source_time_frame / motion_fps if motion_fps > 0 else 0.0
        )
    requested_lottie_frame = _catalog_lottie_frame(
        motion_frame=motion_frame,
        motion_frame_count=motion_frame_count,
        motion_fps=motion_fps,
        source_fps=float(source["source_fps"]),
        local_range=rule["local_bvh_frames"],
        source_range=source_range,
        playback=playback,
        source_time_seconds=float(phase_elapsed_seconds),
    )
    lottie_frame = _safe_lottie_frame(source["path"], requested_lottie_frame)
    result = {
        "type": "lottie",
        "path": source["path"],
        "name": source["name"],
        "source": source["source"],
        "clip": clip_name,
        "phase": phase,
        "playback": playback,
        "frame": lottie_frame,
        "local_frame": lottie_frame - source["in_frame"],
        "frame_count": source["frame_count"],
        "in_frame": source["in_frame"],
        "out_frame": source["out_frame"],
        "source_fps": source["source_fps"],
        "effective_fps": source["source_fps"],
        "motion_fps": motion_fps,
        "fps_matched": math.isclose(
            source["source_fps"], motion_fps, rel_tol=0.0, abs_tol=1e-3),
        "sync_mode": "phase_source_time",
        "end_behavior": playback,
        "motion_frame": motion_frame,
        "phase_frame": phase_frame,
        "motion_frame_count": motion_frame_count,
        "width": source["width"],
        "height": source["height"],
    }
    if lottie_frame != requested_lottie_frame:
        result["replaced_blank_frame"] = requested_lottie_frame
    return result


def _direct_lottie_display_frame(
    library: ActionLibrary, assets: ActionAssets, sample: dict
) -> dict | None:
    if not assets.emote_lottie:
        return None
    animation = library.lottie(assets.emote_lottie)
    if animation is None:
        return None
    motion_frame = max(0, int(sample.get("frame", 0)))
    motion_fps = float(sample.get("fps", 0.0))
    source_fps = float(animation["source_fps"])
    motion_start_frame = 0
    motion_index = None
    motion_path = sample.get("motion_path")
    if motion_path:
        motion_name = Path(str(motion_path)).name
        known_path = next(
            (path for path in assets.motions if path.name == motion_name),
            None,
        )
        if known_path is not None:
            motion_start_frame = _range_start(known_path)
            motion_index = assets.motions.index(known_path)
    action_frame = motion_start_frame + motion_frame
    phase = str(sample.get("phase") or (
        assets.phases[motion_index] if motion_index is not None else "once"
    ))
    phase_end_frame = DIRECT_LOTTIE_PHASE_END_FRAMES.get((assets.code, phase))
    if phase_end_frame is None and motion_index is not None \
            and motion_index + 1 < len(assets.motions):
        phase_end_frame = _range_start(assets.motions[motion_index + 1])
    if phase_end_frame is None:
        phase_end_frame = animation["out_frame"] - 1
    phase_end_frame = min(phase_end_frame, animation["out_frame"] - 1)
    elapsed_seconds = sample.get("phase_elapsed_seconds")
    if elapsed_seconds is None:
        elapsed_seconds = motion_frame / motion_fps if motion_fps > 0 else 0.0
    native_offset = math.floor(max(0.0, float(elapsed_seconds)) * source_fps + 1e-9)
    phase_frame_count = max(1, phase_end_frame - motion_start_frame + 1)
    display_action_frame = (
        motion_start_frame + native_offset % phase_frame_count
        if phase == "loop"
        else min(motion_start_frame + native_offset, phase_end_frame)
    )
    local_frame = min(display_action_frame, animation["frame_count"] - 1)
    requested_lottie_frame = animation["in_frame"] + local_frame
    lottie_frame = _safe_lottie_frame(animation["path"], requested_lottie_frame)
    local_frame = lottie_frame - animation["in_frame"]
    result = {
        "type": "lottie",
        "path": animation["path"],
        "name": animation["name"],
        "frame": lottie_frame,
        "local_frame": local_frame,
        "frame_count": animation["frame_count"],
        "in_frame": animation["in_frame"],
        "out_frame": animation["out_frame"],
        "source_fps": animation["source_fps"],
        "effective_fps": source_fps,
        "motion_fps": motion_fps,
        "fps_matched": math.isclose(
            animation["source_fps"], motion_fps, rel_tol=0.0, abs_tol=1e-3),
        "sync_mode": "phase_source_time",
        "end_behavior": "loop" if phase == "loop" else "hold_last",
        "motion_frame": motion_frame,
        "motion_start_frame": motion_start_frame,
        "action_frame": action_frame,
        "loop_boundary_hold": phase == "loop" and display_action_frame == phase_end_frame,
        "width": animation["width"],
        "height": animation["height"],
    }
    if lottie_frame != requested_lottie_frame:
        result["replaced_blank_frame"] = requested_lottie_frame
    return result


def display_frame(library: ActionLibrary, sample: dict) -> dict | None:
    """Resolve the display asset from its native clock inside the active motion phase."""
    assets = library.actions.get(sample.get("code"))
    if not assets:
        return None
    if library.catalog_action(assets.code) is not None:
        return _catalog_display_frame(library, assets, sample)
    if assets.emote_lottie:
        return _direct_lottie_display_frame(library, assets, sample)
    path = _png_expression_frame(library, sample)
    return {"type": "image", "path": path, "name": path.name} if path else None


def expression_frame(library: ActionLibrary, sample: dict) -> Path | None:
    """Backward-compatible PNG resolver for existing integrations and tests."""
    display = display_frame(library, sample)
    return display["path"] if display and display["type"] == "image" else None


def validate_lottie_animation(animation: object) -> list[str]:
    errors = []
    if not isinstance(animation, dict):
        return ["Lottie root must be an object"]
    for key in ("fr", "ip", "op", "w", "h", "layers"):
        if key not in animation:
            errors.append(f"Lottie field {key!r} is missing")
    if errors:
        return errors

    numeric = {}
    for key in ("fr", "ip", "op", "w", "h"):
        value = animation.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)):
            errors.append(f"Lottie field {key!r} must be a finite number")
        else:
            numeric[key] = float(value)
    if errors:
        return errors
    if numeric["fr"] <= 0:
        errors.append("Lottie fr must be positive")
    if not numeric["ip"].is_integer() or not numeric["op"].is_integer():
        errors.append("Lottie ip/op must be integer frames for BVH frame locking")
    if numeric["op"] <= numeric["ip"]:
        errors.append("Lottie op must be greater than ip")
    if not numeric["w"].is_integer() or not numeric["h"].is_integer() \
            or numeric["w"] <= 0 or numeric["h"] <= 0:
        errors.append("Lottie w/h must be positive integers")
    if not isinstance(animation.get("layers"), list) or not animation["layers"]:
        errors.append("Lottie layers must be a non-empty array")
    assets = animation.get("assets", [])
    if not isinstance(assets, list):
        errors.append("Lottie assets must be an array")
    elif any(
        isinstance(asset, dict) and (asset.get("p") or asset.get("u"))
        for asset in assets
    ):
        errors.append("Lottie must be self-contained without external assets")
    return errors


def _phase_motion_paths(
    assets: ActionAssets, action: dict, phase: str
) -> tuple[Path, ...]:
    clip_phases = action.get("clip_phases", {})
    if clip_phases:
        return tuple(path for path in assets.motions if clip_phases.get(path.name) == phase)
    aliases = {"once": "single", "single": "once"}
    return tuple(
        path for path, motion_phase in zip(assets.motions, assets.phases)
        if motion_phase == phase or aliases.get(motion_phase) == phase
    )


def validate_lottie_catalog(library: ActionLibrary) -> list[str]:
    catalog = library._catalog
    if catalog is None:
        return []
    if not isinstance(catalog, dict):
        return ["root must be an object"]
    errors: list[str] = []
    if catalog.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    timing = catalog.get("timing")
    if timing != {
        "authority": "bvh_frame",
        "autoplay": False,
        "frame_ranges": "inclusive",
    }:
        errors.append(
            "timing must declare bvh_frame authority, autoplay=false, "
            "and inclusive frame ranges"
        )

    source_root = library._catalog_source_root
    if source_root is None:
        errors.append("source_root must be a non-empty relative path")
    else:
        expected_source_root = (
            library.root.parent / "邦布面部表情Lottie动画"
        ).resolve()
        if source_root != expected_source_root:
            errors.append(
                "source_root must point to the sibling "
                "邦布面部表情Lottie动画 directory"
            )
        if not source_root.is_dir():
            errors.append(f"source_root is not a directory: {source_root}")

    sources = catalog.get("sources")
    if not isinstance(sources, dict) or not sources:
        errors.append("sources must be a non-empty object")
        sources = {}
    valid_sources: dict[str, dict] = {}
    for source_id, source in sources.items():
        label = f"source {source_id!r}"
        if not isinstance(source_id, str) or not SOURCE_ID_PATTERN.fullmatch(source_id):
            errors.append(f"{label} has an invalid id")
            continue
        if not isinstance(source, dict):
            errors.append(f"{label} must be an object")
            continue
        file_value = source.get("file")
        if not isinstance(file_value, str) or not file_value:
            errors.append(f"{label} file must be a non-empty string")
            continue
        relative = Path(file_value)
        if relative.is_absolute() or source_root is None:
            errors.append(f"{label} file must be relative to source_root")
            continue
        path = (source_root / relative).resolve()
        try:
            path.relative_to(source_root)
        except ValueError:
            errors.append(f"{label} file escapes source_root")
            continue
        if path.suffix.lower() != ".json" or not path.is_file():
            errors.append(f"{label} must reference an existing JSON file")
            continue
        try:
            animation = library.lottie(path)
        except Exception as error:
            errors.append(f"{label}: {type(error).__name__}: {error}")
            continue
        clips = source.get("clips")
        if not isinstance(clips, dict) or not clips:
            errors.append(f"{label} clips must be a non-empty object")
            continue
        valid_clips = {}
        for clip_id, frame_range in clips.items():
            clip_label = f"{label} clip {clip_id!r}"
            if not isinstance(clip_id, str) or not clip_id:
                errors.append(f"{clip_label} has an invalid id")
                continue
            if (
                not isinstance(frame_range, list) or len(frame_range) != 2
                or any(isinstance(value, bool) or not isinstance(value, int)
                       for value in frame_range)
            ):
                errors.append(f"{clip_label} must be [start, end] integer frames")
                continue
            start, end = frame_range
            if start > end:
                errors.append(f"{clip_label} starts after it ends")
                continue
            if start < animation["in_frame"] or end >= animation["out_frame"]:
                errors.append(
                    f"{clip_label} must stay within "
                    f"[{animation['in_frame']}, {animation['out_frame']})"
                )
                continue
            valid_clips[clip_id] = frame_range
        valid_sources[source_id] = {**source, "clips": valid_clips}

    actions = catalog.get("actions")
    if not isinstance(actions, dict):
        errors.append("actions must be an object")
        return errors
    expected_codes = {
        code for code, assets in library.actions.items()
        if assets.motions and assets.emote_lottie is None
    }
    missing_codes = sorted(expected_codes - set(actions))
    if missing_codes:
        errors.append(
            "catalog is missing playable actions: " + ", ".join(missing_codes)
        )
    for code, action in actions.items():
        action_label = f"action {code!r}"
        if not ACTION_PATTERN.fullmatch(str(code)):
            errors.append(f"{action_label} has an invalid action code")
            continue
        assets = library.actions.get(code)
        if assets is None:
            errors.append(f"{action_label} does not exist in the action library")
            continue
        if assets.emote_lottie is not None:
            errors.append(f"{action_label} must not override its direct Lottie mapping")
            continue
        if not isinstance(action, dict):
            errors.append(f"{action_label} must be an object")
            continue
        phases = action.get("phases")
        if not isinstance(phases, dict) or not phases:
            errors.append(f"{action_label} phases must be a non-empty object")
            continue
        clip_phases = action.get("clip_phases", {})
        if not isinstance(clip_phases, dict):
            errors.append(f"{action_label} clip_phases must be an object")
            clip_phases = {}
        known_motion_names = {path.name for path in assets.motions}
        for file_name, phase in clip_phases.items():
            if file_name not in known_motion_names:
                errors.append(f"{action_label} maps unknown BVH {file_name!r}")
            if phase not in phases:
                errors.append(f"{action_label} maps BVH to unknown phase {phase!r}")

        for phase, rules in phases.items():
            phase_label = f"{action_label} phase {phase!r}"
            if not isinstance(rules, list) or not rules:
                errors.append(f"{phase_label} must be a non-empty array")
                continue
            motion_paths = _phase_motion_paths(assets, action, phase)
            if not motion_paths:
                errors.append(f"{phase_label} is not bound to a BVH clip")
            previous_end = -1
            for index, rule in enumerate(rules):
                rule_label = f"{phase_label} rule {index}"
                if not isinstance(rule, dict):
                    errors.append(f"{rule_label} must be an object")
                    continue
                local_range = rule.get("local_bvh_frames")
                valid_range = (
                    isinstance(local_range, list) and len(local_range) == 2
                    and isinstance(local_range[0], int)
                    and not isinstance(local_range[0], bool)
                    and local_range[0] >= 0
                    and (
                        local_range[1] is None
                        or isinstance(local_range[1], int)
                        and not isinstance(local_range[1], bool)
                        and local_range[1] >= local_range[0]
                    )
                )
                if not valid_range:
                    errors.append(
                        f"{rule_label} local_bvh_frames must be [start, end|null]"
                    )
                    continue
                start, end = local_range
                if start != previous_end + 1:
                    errors.append(f"{rule_label} leaves a gap or overlaps the prior rule")
                if end is None and index != len(rules) - 1:
                    errors.append(f"{rule_label} has an open end before the final rule")
                previous_end = end if end is not None else previous_end

                source_id = rule.get("source")
                clip_id = rule.get("clip")
                source = valid_sources.get(source_id)
                if source is None:
                    errors.append(f"{rule_label} references unknown source {source_id!r}")
                elif clip_id not in source["clips"]:
                    errors.append(
                        f"{rule_label} references unknown clip "
                        f"{source_id!r}/{clip_id!r}"
                    )
                playback = rule.get("playback")
                if playback not in {"hold", "source_time", "fit"}:
                    errors.append(f"{rule_label} has invalid playback {playback!r}")
                for motion_path in motion_paths:
                    final_frame = len(library.motion(motion_path)["targets"]) - 1
                    if start > final_frame:
                        errors.append(
                            f"{rule_label} starts after {motion_path.name} ends"
                        )
                    if end is not None and end > final_frame:
                        errors.append(
                            f"{rule_label} ends after {motion_path.name} ends"
                        )
            if rules and rules[-1].get("local_bvh_frames", [None, False])[1] is not None:
                errors.append(f"{phase_label} must end with an open range")
            is_repeating_loop = code != "M3U0I0E0" and any(
                path in motion_paths
                for path, motion_phase in zip(assets.motions, assets.phases)
                if motion_phase == "loop"
            )
            if is_repeating_loop:
                if len(rules) != 1 or not isinstance(rules[0], dict):
                    errors.append(
                        f"{phase_label} must use one stable rule for a repeating loop"
                    )
                else:
                    loop_rule = rules[0]
                    if loop_rule.get("local_bvh_frames") != [0, None]:
                        errors.append(
                            f"{phase_label} repeating loop must cover [0, null]"
                        )
                    if loop_rule.get("playback") != "source_time":
                        errors.append(
                            f"{phase_label} repeating loop must use source_time"
                        )
                    if loop_rule.get("clip") in {"enter", "exit", "end"}:
                        errors.append(
                            f"{phase_label} repeating loop must not play a boundary clip"
                        )
    return errors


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
