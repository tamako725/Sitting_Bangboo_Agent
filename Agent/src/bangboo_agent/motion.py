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
SOURCE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
LOTTIE_CATALOG_NAME = "lottie-expression-mapping.json"
SLEEP_MOTION_CODE = "M4U0I0E0"
HALF_AWAKE_MOTION_CODE = "M4U0I1E0"
# The inclusive sleep-loop BVH contains action frames 207 and 208, which are
# already the authored eye transition into the exit clip. Keep the expression
# on the final complete sleep-eye frame until the exit phase actually starts.
DIRECT_LOTTIE_PHASE_END_FRAMES = {
    (SLEEP_MOTION_CODE, "loop"): 206,
}
JOINT_NAMES = (
    "pitch_link", "roll_link", "yaw_link", "leftear_pitch_link",
    "leftear_roll_link", "rightear_pitch_link", "rightear_roll_link",
)
HEAD_JOINT_NAMES = ("pitch_link", "roll_link", "yaw_link")
HEAD_JOINT_INDICES = tuple(JOINT_NAMES.index(name) for name in HEAD_JOINT_NAMES)
JOINT_LIMITS = np.array([
    (-0.5235987756, 0.7853981634), (-0.5235987756, 0.5235987756),
    (-0.7853981634, 0.7853981634), (-0.6108652382, 0.8726646260),
    (-0.3490658504, 1.3089969390), (-0.8726646260, 0.6108652382),
    (-1.3089969390, 0.3490658504),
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

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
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
        self._motion_cache: dict[Path, dict] = {}
        self._mapping_cache: dict[Path, dict] = {}
        self._lottie_cache: dict[Path, dict] = {}
        self.catalog_errors = validate_lottie_catalog(self)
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
            self._motion_cache[path] = load_bvh(path, self._reference)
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
    return {"targets": clipped, "fps": 1.0 / frame_time,
            "duration": len(frames) * frame_time,
            "clipped_frames": int(np.any(clipped != targets, axis=1).sum()), "path": path}


def authored_head_angular_speed_statistics(library: ActionLibrary) -> dict:
    """Measure composite head speed on authored, clip-internal BVH edges.

    Loop seams and boundaries between clips are deliberately excluded.  They
    are runtime discontinuities that the final limiter must tame, not evidence
    that an animator intended an arbitrarily fast head movement.
    """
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

        if self._last_at is None:
            elapsed = self.nominal_step_seconds
        else:
            elapsed = max(timestamp - self._last_at, 0.0)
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
        self.minimum_seconds = max(0.0, float(minimum_seconds))
        self.blend_seconds = max(0.0, float(blend_seconds))
        self.profiles: dict[Path, tuple[np.ndarray, np.ndarray, bool]] = {}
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
        self.idle_targets = _seamless_loop_targets(
            idle_motion["targets"], idle_motion["fps"], idle_loop_seam_seconds)
        self.idle_fps = float(idle_motion["fps"])

        for code, assets in library.actions.items():
            if code in self.BYPASS_CODES:
                continue
            for index, path in enumerate(assets.motions):
                motion = library.motion(path)
                cyclic = code != "M3U0I0E0" and assets.phases[index] == "loop"
                weights, speeds = _stationary_profile(
                    motion["targets"], float(motion["fps"]), cyclic,
                    enter_threshold_degrees, exit_threshold_degrees,
                    minimum_seconds, blend_seconds, self.mix_ratio)
                self.profiles[path] = (weights, speeds, cyclic)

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
        if not self.enabled or code in self.BYPASS_CODES or path not in self.profiles:
            return pose, diagnostics
        weights, speeds, cyclic = self.profiles[path]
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
        environment_motion_variation_enabled: bool = False,
        environment_yaw_scale_min: float = 0.85,
        environment_yaw_scale_max: float = 1.15,
        environment_yaw_limit_degrees: float = 30.0,
        random_seed: int | None = None,
    ):
        self.library = library
        self.blend_seconds = blend_seconds
        self.idle_overlay = StationaryIdleOverlay(
            library, idle_overlay_enabled, idle_mix_ratio,
            stationary_speed_threshold_degrees, stationary_exit_speed_threshold_degrees,
            stationary_min_seconds, stationary_blend_seconds, idle_loop_seam_seconds)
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
        self.blend_from = np.zeros(7)
        self.blend_at = 0.0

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
        self.segment_index = 0
        self.started_at = now
        self.blend_from = self.last_pose.copy()
        self.blend_at = now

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
            self.segment_index = len(current.motions) - 1
            self.started_at = now
        else:
            self._activate(code, now, selected_variant)

    def sample(self, now: float) -> dict:
        terminal_hold_seconds = 0.0
        frame_count = 0
        motion_blend_weight = 1.0
        phase_frame = 0
        if self.code in {None, "SAFETY_OVERRIDE", "COMMAND_STOP"}:
            pose, phase, frame, fps, path = np.zeros(7), "safe", 0, 100.0, None
            frame_position = 0.0
        else:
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
                    raw_position = elapsed * motion["fps"]
                    frame_position = min(raw_position, len(motion["targets"]) - 1)
                    terminal_hold_seconds = max(
                        0.0, elapsed - (len(motion["targets"]) - 1) / motion["fps"])
                    frame = int(frame_position)
                    phase_frame = frame
                    pose = motion["targets"][frame]
                    phase, fps = selected_variant, motion["fps"]
                else:
                    while True:
                        path = assets.motions[self.segment_index]
                        motion = self.library.motion(path)
                        frame_count = len(motion["targets"])
                        elapsed = max(0.0, now - self.started_at)
                        frame_position = elapsed * motion["fps"]
                        frame = int(frame_position)
                        phase_frame = frame
                        if frame < len(motion["targets"]):
                            break
                        phase_now = assets.phases[self.segment_index]
                        if phase_now == "entry" and self.segment_index + 1 < len(assets.motions):
                            self.segment_index += 1
                            self.started_at += motion["duration"]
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
                    pose = motion["targets"][frame]
                    phase, fps = assets.phases[self.segment_index], motion["fps"]
        pose = self._apply_environment_motion_variation(pose)
        pose, overlay = self.idle_overlay.apply(
            self.code, path, frame_position, pose, now, terminal_hold_seconds)
        if now - self.blend_at < self.blend_seconds and self.blend_seconds > 0:
            ratio = np.clip((now - self.blend_at) / self.blend_seconds, 0.0, 1.0)
            smooth = ratio * ratio * (3.0 - 2.0 * ratio)
            pose = self.blend_from + smooth * (pose - self.blend_from)
            motion_blend_weight = float(smooth)
        self.last_pose = np.asarray(pose, dtype=np.float64)
        return {"code": self.code, "variant": self.variant,
                "audio_code": self.audio_override_code or self.code, "phase": phase,
                "frame": int(frame), "frame_count": int(frame_count), "fps": float(fps),
                "phase_frame": int(phase_frame),
                "motion_path": str(path) if path else None, "joints": self.last_pose.copy(),
                "motion_blend_weight": motion_blend_weight,
                "environment_motion": self._environment_motion.as_dict(),
                **overlay}

    def commit_output_pose(self, pose: np.ndarray) -> None:
        """Remember the actual displayed pose after caller-side overlays.

        Action activation uses ``last_pose`` as its blend origin. Committing
        spatial attention here keeps the next action continuous with what the
        robot was physically displaying, rather than with the unmodified BVH.
        """
        value = np.asarray(pose, dtype=np.float64)
        if value.shape != (len(JOINT_NAMES),) or not np.isfinite(value).all():
            raise ValueError("output pose must contain seven finite joint values")
        self.last_pose = np.clip(value, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])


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
    source_time_frame: int | None = None,
) -> int:
    """Map one local BVH frame to an absolute Lottie frame deterministically."""
    local_start, local_end = int(local_range[0]), local_range[1]
    source_start, source_end = map(int, source_range)
    offset = max(0, motion_frame - local_start)
    source_span = source_end - source_start
    source_count = source_span + 1

    if playback == "hold":
        source_offset = 0
    elif playback == "source_time":
        if motion_fps <= 0 or source_fps <= 0:
            source_offset = 0
        else:
            source_time_offset = max(
                0,
                int(source_time_frame) - local_start
                if source_time_frame is not None else offset,
            )
            source_offset = math.floor(
                source_time_offset * source_fps / motion_fps
            ) % source_count
    elif playback == "fit":
        effective_end = (
            motion_frame_count - 1 if local_end is None else int(local_end)
        )
        local_span = max(0, effective_end - local_start)
        if local_span == 0 or source_span == 0:
            source_offset = 0
        else:
            bounded = min(offset, local_span)
            # Integer half-up rounding gives Python and JavaScript identical
            # endpoint-preserving results without floating-point drift.
            source_offset = (
                bounded * source_span + local_span // 2
            ) // local_span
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
    source_time_frame = (
        phase_frame if str(sample.get("phase") or "") == "loop" else motion_frame
    )
    lottie_frame = _catalog_lottie_frame(
        motion_frame=motion_frame,
        motion_frame_count=motion_frame_count,
        motion_fps=motion_fps,
        source_fps=float(source["source_fps"]),
        local_range=rule["local_bvh_frames"],
        source_range=source_range,
        playback=playback,
        source_time_frame=source_time_frame,
    )
    return {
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
        "effective_fps": motion_fps,
        "fps_matched": math.isclose(
            source["source_fps"], motion_fps, rel_tol=0.0, abs_tol=1e-3),
        "sync_mode": "bvh_frame",
        "end_behavior": playback,
        "motion_frame": motion_frame,
        "phase_frame": phase_frame,
        "motion_frame_count": motion_frame_count,
        "width": source["width"],
        "height": source["height"],
    }


def _direct_lottie_display_frame(
    library: ActionLibrary, assets: ActionAssets, sample: dict
) -> dict | None:
    if not assets.emote_lottie:
        return None
    animation = library.lottie(assets.emote_lottie)
    if animation is None:
        return None
    motion_frame = max(0, int(sample.get("frame", 0)))
    motion_start_frame = 0
    motion_path = sample.get("motion_path")
    if motion_path:
        motion_name = Path(str(motion_path)).name
        known_path = next(
            (path for path in assets.motions if path.name == motion_name),
            None,
        )
        if known_path is not None:
            motion_start_frame = _range_start(known_path)
    action_frame = motion_start_frame + motion_frame
    phase_end_frame = DIRECT_LOTTIE_PHASE_END_FRAMES.get(
        (assets.code, str(sample.get("phase") or ""))
    )
    display_action_frame = (
        min(action_frame, phase_end_frame)
        if phase_end_frame is not None else action_frame
    )
    local_frame = min(display_action_frame, animation["frame_count"] - 1)
    lottie_frame = animation["in_frame"] + local_frame
    motion_fps = float(sample.get("fps", 0.0))
    return {
        "type": "lottie",
        "path": animation["path"],
        "name": animation["name"],
        "frame": lottie_frame,
        "local_frame": local_frame,
        "frame_count": animation["frame_count"],
        "in_frame": animation["in_frame"],
        "out_frame": animation["out_frame"],
        "source_fps": animation["source_fps"],
        "effective_fps": motion_fps,
        "fps_matched": math.isclose(
            animation["source_fps"], motion_fps, rel_tol=0.0, abs_tol=1e-3),
        "sync_mode": "bvh_frame",
        "end_behavior": "hold_last",
        "motion_frame": motion_frame,
        "motion_start_frame": motion_start_frame,
        "action_frame": action_frame,
        "loop_boundary_hold": display_action_frame != action_frame,
        "width": animation["width"],
        "height": animation["height"],
    }


def display_frame(library: ActionLibrary, sample: dict) -> dict | None:
    """Resolve the display asset for one BVH sample without free-running animation time."""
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
