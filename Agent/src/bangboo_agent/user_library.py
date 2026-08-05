from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping
import uuid

from .face_reid import ARCFACE_PIPELINE, SFACE_PIPELINE


FRIENDLINESS_BASELINE = 3.0
FRIENDLINESS_MIN = 1.0
FRIENDLINESS_MAX = 5.0
FRIENDLINESS_STEP_RATIO = 0.35
# 低于中立值时，每个正面事件先消退这部分历史负面贡献，再照常累积自身贡献。
FRIENDLINESS_NEGATIVE_RECOVERY_RATIO = 0.60

FRIENDLINESS_EVENT_CEILINGS = {
    "gesture:thumbs_up": 0.30,
    "gesture:victory": 0.30,
    "gesture:love_you": 0.50,
    "gesture:open_palm": 0.20,
    "intent:greeting": 0.15,
    "intent:praise": 0.50,
    "intent:touch_affection": 0.40,
    "touch": 0.30,
    "physical_edge:being_carried": 0.40,
    "gesture:thumbs_down": -1.00,
    "intent:teasing": -1.50,
    "physical_edge:shaking": -0.15,
    "shaking_intense": -1.50,
    "emotion:face:angry": -0.80,
    "emotion:face:disgust": -0.50,
}

FAMILIARITY_BASE = 1.0
FAMILIARITY_THRESHOLDS = (
    (144 * 3600.0, 1.5),
    (24 * 3600.0, 1.4),
    (60 * 60.0, 1.3),
    (15 * 60.0, 1.2),
    (5 * 60.0, 1.1),
)

FRIENDLINESS_TIER_NAMES = (
    (4.0, "共鸣频道"),
    (3.0, "清晰信号"),
    (2.0, "微弱信号"),
    (1.0, "警戒信号"),
)

FAMILIARITY_TIER_NAMES = {
    1.0: "访客权限",
    1.1: "临时授权",
    1.2: "常驻权限",
    1.3: "信任节点",
    1.4: "核心节点",
    1.5: "最高权限",
}


def _clamp_friendliness(value: float) -> float:
    return max(FRIENDLINESS_MIN, min(FRIENDLINESS_MAX, float(value)))


def _friendliness_score(categories: Mapping[str, Any]) -> float:
    return _clamp_friendliness(
        FRIENDLINESS_BASELINE
        + sum(float(value) for value in categories.values())
    )


def _apply_friendliness_event(
    categories: dict[str, Any],
    event_key: str,
    ceiling: float,
) -> float:
    """Apply one known event and return the recomputed, clamped score.

    Event order is intentionally observable: each positive event checks the score
    produced by all preceding events, including events from the same profile tick.
    """
    if ceiling > 0.0 and _friendliness_score(categories) < FRIENDLINESS_BASELINE:
        retained_ratio = 1.0 - FRIENDLINESS_NEGATIVE_RECOVERY_RATIO
        for category_key, value in categories.items():
            contribution = float(value)
            if contribution < 0.0:
                categories[category_key] = contribution * retained_ratio

    current = float(categories.get(event_key, 0.0))
    categories[event_key] = current + (
        ceiling - current
    ) * FRIENDLINESS_STEP_RATIO
    return _friendliness_score(categories)


def familiarity_coefficient_from_seconds(cumulative_seconds: float) -> float:
    for threshold_seconds, coefficient in FAMILIARITY_THRESHOLDS:
        if cumulative_seconds >= threshold_seconds:
            return coefficient
    return FAMILIARITY_BASE


def friendliness_tier_name(score: float) -> str:
    for lower_bound, name in FRIENDLINESS_TIER_NAMES:
        if score >= lower_bound:
            return name
    return FRIENDLINESS_TIER_NAMES[-1][1]


def familiarity_tier_name(coefficient: float) -> str:
    return FAMILIARITY_TIER_NAMES.get(round(coefficient, 1), "未知")


def _cosine_distance(left: Iterable[float], right: Iterable[float]) -> float:
    a = [float(value) for value in left]
    b = [float(value) for value in right]
    if len(a) != len(b) or not a:
        return 1.0
    norm_a = math.sqrt(sum(value * value for value in a))
    norm_b = math.sqrt(sum(value * value for value in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    similarity = sum(x * y for x, y in zip(a, b)) / (norm_a * norm_b)
    return 1.0 - max(-1.0, min(1.0, similarity))


@dataclass(frozen=True)
class MatchResult:
    """Auditable match decision; embeddings never leave the private worker."""

    pipeline: str
    user_id: str | None
    accepted: bool
    reason: str
    nearest_distance: float | None
    centroid_distance: float | None
    second_nearest_distance: float | None
    margin: float | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _chmod_best_effort(path: Path, mode: int) -> None:
    try:
        path.chmod(mode)
    except OSError:
        pass


def _private_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    _chmod_best_effort(path, 0o700)


def _atomic_write_json(path: Path, value: Any) -> None:
    _private_directory(path.parent)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _chmod_best_effort(path, 0o600)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _atomic_write_bytes(path: Path, value: bytes) -> None:
    _private_directory(path.parent)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _chmod_best_effort(path, 0o600)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


class UserLibrary:
    """Small persistent identity/profile store.

    The owning process injects both the storage path and feature switches.  When
    disabled, construction and every public operation perform no filesystem I/O.
    """

    def __init__(
        self,
        path: str | Path | None,
        *,
        enabled: bool,
        friendliness_enabled: bool = True,
        max_size: int = 20,
        match_threshold: float = 0.593,
        centroid_match_threshold: float | None = None,
        match_margin: float = 0.0,
        arcface_nearest_threshold: float = 0.30,
        arcface_centroid_threshold: float = 0.30,
        arcface_match_margin: float = 0.08,
        embeddings_per_user: int = 5,
        store_photos: bool = False,
        sface_pipeline: str = SFACE_PIPELINE,
        arcface_pipeline: str = ARCFACE_PIPELINE,
    ):
        self.enabled = bool(enabled)
        self.friendliness_enabled = bool(friendliness_enabled)
        self.root = Path(path).expanduser().resolve() if path is not None else None
        self.index_path = self.root / "index.json" if self.root is not None else None
        self.photos_dir = self.root / "photos" if self.root is not None else None
        self.max_size = max(1, int(max_size))
        self.match_threshold = float(match_threshold)
        self.centroid_match_threshold = float(
            match_threshold
            if centroid_match_threshold is None
            else centroid_match_threshold
        )
        self.match_margin = max(0.0, float(match_margin))
        self.arcface_nearest_threshold = float(arcface_nearest_threshold)
        self.arcface_centroid_threshold = float(arcface_centroid_threshold)
        self.arcface_match_margin = max(0.0, float(arcface_match_margin))
        self.embeddings_per_user = max(1, int(embeddings_per_user))
        self.store_photos = bool(store_photos)
        self.sface_pipeline = str(sface_pipeline or SFACE_PIPELINE)
        self.arcface_pipeline = str(arcface_pipeline or ARCFACE_PIPELINE)
        self.users: dict[str, dict[str, Any]] = {}
        self.revision = 0
        self._dirty = False

        if not self.enabled:
            return
        if self.root is None or self.index_path is None or self.photos_dir is None:
            raise ValueError("an enabled user library requires a storage path")
        _private_directory(self.root)
        if self.store_photos:
            _private_directory(self.photos_dir)
        self._load()

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "UserLibrary":
        return cls(
            config.get("path"),
            enabled=bool(config.get("enabled", False)),
            friendliness_enabled=bool(config.get("friendliness_enabled", True)),
            max_size=int(config.get("max_users", 20)),
            match_threshold=float(
                config.get(
                    "nearest_match_threshold",
                    config.get("nearest_threshold", config.get("match_threshold", 0.593)),
                )
            ),
            centroid_match_threshold=float(
                config.get(
                    "centroid_match_threshold",
                    config.get("centroid_threshold", config.get("match_threshold", 0.593)),
                )
            ),
            match_margin=float(
                config.get("match_margin", config.get("minimum_match_margin", 0.0))
            ),
            arcface_nearest_threshold=float(
                config.get("arcface_nearest_threshold", 0.30)
            ),
            arcface_centroid_threshold=float(
                config.get("arcface_centroid_threshold", 0.30)
            ),
            arcface_match_margin=float(config.get("arcface_match_margin", 0.08)),
            embeddings_per_user=int(config.get("embeddings_per_user", 5)),
            store_photos=bool(config.get("store_photos", False)),
            sface_pipeline=str(config.get("sface_pipeline", SFACE_PIPELINE)),
            arcface_pipeline=str(config.get("arcface_pipeline", ARCFACE_PIPELINE)),
        )

    def _load(self) -> None:
        assert self.index_path is not None
        if not self.index_path.exists():
            return
        try:
            with self.index_path.open("r", encoding="utf-8") as stream:
                payload = json.load(stream)
            users = payload.get("users", {})
            self.users = users if isinstance(users, dict) else {}
            self.revision = max(0, int(payload.get("revision", 0)))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            self.users = {}
            self.revision = 0

        changed = self._ensure_slots_assigned()
        changed = self._ensure_embedding_schema() or changed
        changed = self._ensure_profile_fields() or changed
        if changed:
            self._commit()

    def _save(self) -> None:
        if not self.enabled:
            return
        assert self.index_path is not None
        _atomic_write_json(
            self.index_path,
            {"schema_version": 2, "revision": self.revision, "users": self.users},
        )

    def _commit(self) -> None:
        if not self.enabled:
            return
        self.revision += 1
        self._save()
        self._dirty = False

    def flush(self) -> bool:
        """Persist deferred profile updates in one atomic commit."""
        if not self.enabled or not self._dirty:
            return False
        self._commit()
        return True

    def _ensure_slots_assigned(self) -> bool:
        changed = False
        missing = [user_id for user_id, record in self.users.items() if record.get("slot") is None]
        missing.sort(key=lambda user_id: self.users[user_id].get("created_at", 0.0))
        for user_id in missing:
            self.users[user_id]["slot"] = self._allocate_slot()
            changed = True
        return changed

    def _ensure_profile_fields(self) -> bool:
        changed = False
        for record in self.users.values():
            defaults = {
                "friendliness_score": FRIENDLINESS_BASELINE,
                "friendliness_categories": {},
                "cumulative_interaction_seconds": 0.0,
            }
            for key, value in defaults.items():
                if key not in record:
                    record[key] = value
                    changed = True
        return changed

    def _ensure_embedding_schema(self) -> bool:
        """Promote schema-v1 vectors to their real SFace pipeline in place."""
        changed = False
        for record in self.users.values():
            grouped = record.get("embeddings_by_pipeline")
            if not isinstance(grouped, dict):
                grouped = {}
                record["embeddings_by_pipeline"] = grouped
                changed = True

            legacy = record.get("embeddings")
            if isinstance(legacy, list) and legacy:
                samples = grouped.get(self.sface_pipeline)
                if not isinstance(samples, list):
                    samples = []
                    grouped[self.sface_pipeline] = samples
                    changed = True
                for sample in legacy:
                    if isinstance(sample, list) and sample and sample not in samples:
                        samples.append(sample)
                        changed = True
        return changed

    def _allocate_slot(self) -> int:
        used = {record.get("slot") for record in self.users.values()}
        for slot in range(1, self.max_size + 1):
            if slot not in used:
                return slot
        return self.max_size + 1

    @staticmethod
    def _centroid(samples: list[list[float]]) -> list[float] | None:
        if not samples:
            return None
        width = len(samples[0])
        compatible = [sample for sample in samples if len(sample) == width]
        if not compatible or width == 0:
            return None
        return [
            sum(float(sample[index]) for sample in compatible) / len(compatible)
            for index in range(width)
        ]

    def match_structured(
        self,
        embedding: Iterable[float] | None,
        *,
        pipeline: str | None = None,
    ) -> MatchResult:
        pipeline_name = str(pipeline or self.sface_pipeline)
        empty = MatchResult(
            pipeline_name, None, False, "no_candidates", None, None, None, None
        )
        if not self.enabled or not self.users or embedding is None:
            return empty
        query = [float(value) for value in embedding]
        if not query:
            return MatchResult(
                pipeline_name, None, False, "empty_embedding", None, None, None, None
            )

        nearest_threshold, centroid_threshold, required_margin = (
            self.match_parameters(pipeline_name)
        )
        candidates: list[tuple[str, float, float]] = []
        for user_id, record in self.users.items():
            grouped = record.get("embeddings_by_pipeline", {})
            if not isinstance(grouped, dict):
                continue
            raw_samples = grouped.get(pipeline_name, [])
            samples = [
                [float(value) for value in sample]
                for sample in raw_samples
                if isinstance(sample, list) and len(sample) == len(query)
            ]
            centroid = self._centroid(samples)
            if not samples or centroid is None:
                continue
            nearest = min(_cosine_distance(query, sample) for sample in samples)
            centroid_distance = _cosine_distance(query, centroid)
            candidates.append((user_id, nearest, centroid_distance))
        if not candidates:
            return empty

        candidates.sort(key=lambda candidate: (candidate[1], candidate[2], candidate[0]))
        user_id, nearest, centroid_distance = candidates[0]
        second = candidates[1][1] if len(candidates) > 1 else None
        margin = second - nearest if second is not None else None
        if nearest > nearest_threshold:
            accepted, reason = False, "nearest_threshold"
        elif centroid_distance > centroid_threshold:
            accepted, reason = False, "centroid_threshold"
        elif margin is not None and margin < required_margin:
            accepted, reason = False, "ambiguous_margin"
        else:
            accepted, reason = True, "accepted"
        return MatchResult(
            pipeline_name,
            user_id,
            accepted,
            reason,
            nearest,
            centroid_distance,
            second,
            margin,
        )

    def match_parameters(self, pipeline: str) -> tuple[float, float, float]:
        """Return (nearest, centroid, margin) without mixing model spaces."""
        if str(pipeline) == self.arcface_pipeline:
            return (
                self.arcface_nearest_threshold,
                self.arcface_centroid_threshold,
                self.arcface_match_margin,
            )
        return (
            self.match_threshold,
            self.centroid_match_threshold,
            self.match_margin,
        )

    def match(
        self,
        embedding: Iterable[float] | None,
        pipeline: str | None = None,
    ) -> tuple[str | None, float | None]:
        result = self.match_structured(embedding, pipeline=pipeline)
        return (
            result.user_id if result.accepted else None,
            result.nearest_distance,
        )

    def enroll(
        self,
        embedding: Iterable[float] | None,
        face_jpeg: bytes | None,
        now: float,
    ) -> str | None:
        return self.enroll_embeddings(
            {self.sface_pipeline: embedding} if embedding is not None else {},
            face_jpeg,
            now,
        )

    def enroll_embeddings(
        self,
        embeddings: Mapping[str, Iterable[float] | None],
        face_jpeg: bytes | None,
        now: float,
    ) -> str | None:
        normalized = {
            str(pipeline): [float(value) for value in embedding]
            for pipeline, embedding in embeddings.items()
            if pipeline and embedding is not None
        }
        normalized = {
            pipeline: vector for pipeline, vector in normalized.items() if vector
        }
        if not self.enabled or not normalized:
            return None
        if len(self.users) >= self.max_size:
            self._evict_oldest()

        user_id = f"user_{uuid.uuid4().hex[:8]}"
        photo_name = None
        if self.store_photos and face_jpeg:
            assert self.photos_dir is not None
            photo_name = f"{user_id}.jpg"
            _atomic_write_bytes(self.photos_dir / photo_name, bytes(face_jpeg))

        sface_vector = normalized.get(self.sface_pipeline)
        self.users[user_id] = {
            "embeddings_by_pipeline": {
                pipeline: [vector] for pipeline, vector in normalized.items()
            },
            # Keep the schema-v1 field throughout the migration window so the
            # private library remains rollback-readable by the old service.
            "embeddings": [sface_vector] if sface_vector is not None else [],
            "created_at": float(now),
            "last_interaction_at": float(now),
            "photo_name": photo_name,
            "slot": self._allocate_slot(),
            "friendliness_score": FRIENDLINESS_BASELINE,
            "friendliness_categories": {},
            "cumulative_interaction_seconds": 0.0,
        }
        self._commit()
        return user_id

    def _evict_oldest(self) -> None:
        if not self.users:
            return
        user_id = min(
            self.users,
            key=lambda candidate: self.users[candidate].get("last_interaction_at", 0.0),
        )
        self._delete_photo(self.users[user_id])
        del self.users[user_id]

    def _delete_photo(self, record: Mapping[str, Any]) -> None:
        if self.photos_dir is None:
            return
        photo_name = record.get("photo_name")
        if not photo_name:
            return
        try:
            (self.photos_dir / Path(str(photo_name)).name).unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def remove_user(self, user_id: str) -> bool:
        if not self.enabled or user_id not in self.users:
            return False
        self._delete_photo(self.users[user_id])
        del self.users[user_id]
        self._commit()
        return True

    def add_embedding_sample(
        self,
        user_id: str,
        embedding: Iterable[float] | None,
        pipeline: str | None = None,
    ) -> bool:
        if not self.enabled or user_id not in self.users or embedding is None:
            return False
        sample = [float(value) for value in embedding]
        if not sample:
            return False
        pipeline_name = str(pipeline or self.sface_pipeline)
        grouped = self.users[user_id].setdefault("embeddings_by_pipeline", {})
        samples = grouped.setdefault(pipeline_name, [])
        if samples and sample == samples[-1]:
            return False
        samples.append(sample)
        del samples[:-self.embeddings_per_user]
        if pipeline_name == self.sface_pipeline:
            self.users[user_id]["embeddings"] = [
                [float(value) for value in vector] for vector in samples
            ]
        self._commit()
        return True

    def display_label(self, user_id: str | None) -> str | None:
        if not self.enabled or user_id not in self.users:
            return None
        slot = self.users[user_id].get("slot")
        return f"known{int(slot):02d}" if slot is not None else None

    def apply_friendliness_event(self, user_id: str, event_key: str) -> bool:
        if (
            not self.enabled
            or not self.friendliness_enabled
            or user_id not in self.users
        ):
            return False
        ceiling = FRIENDLINESS_EVENT_CEILINGS.get(event_key)
        if ceiling is None:
            return False
        record = self.users[user_id]
        categories = record.setdefault("friendliness_categories", {})
        record["friendliness_score"] = _apply_friendliness_event(
            categories, event_key, ceiling
        )
        self._commit()
        return True

    def apply_relationship(
        self,
        user_id: str,
        *,
        event_keys: Iterable[str],
        interaction_dt: float,
        interacted_at: float,
        persist: bool = True,
    ) -> bool:
        """Apply one profile tick, optionally deferring its atomic commit."""
        if not self.enabled or user_id not in self.users:
            return False
        record = self.users[user_id]
        changed = False

        interacted_at = float(interacted_at)
        if record.get("last_interaction_at") != interacted_at:
            record["last_interaction_at"] = interacted_at
            changed = True

        if self.friendliness_enabled:
            categories = record.setdefault("friendliness_categories", {})
            for event_key in event_keys:
                ceiling = FRIENDLINESS_EVENT_CEILINGS.get(event_key)
                if ceiling is None:
                    continue
                record["friendliness_score"] = _apply_friendliness_event(
                    categories, event_key, ceiling
                )
                changed = True
        if interaction_dt > 0.0:
            record["cumulative_interaction_seconds"] = float(
                record.get("cumulative_interaction_seconds", 0.0)
            ) + float(interaction_dt)
            changed = True

        if changed and persist:
            self._commit()
        elif changed:
            self._dirty = True
        return changed

    def familiarity_coefficient(self, user_id: str | None) -> float:
        if not self.enabled or user_id not in self.users:
            return FAMILIARITY_BASE
        cumulative = float(
            self.users[user_id].get("cumulative_interaction_seconds", 0.0)
        )
        return familiarity_coefficient_from_seconds(cumulative)

    def sanitized_profile(
        self,
        user_id: str | None,
        *,
        status: str,
        enrollment: str,
        session_id: str | None,
    ) -> dict[str, Any]:
        record = self.users.get(user_id, {}) if self.enabled and user_id else {}
        friendliness = float(record.get("friendliness_score", FRIENDLINESS_BASELINE))
        familiarity = self.familiarity_coefficient(user_id)
        return {
            "status": status,
            "display_label": self.display_label(user_id),
            "friendliness": {
                "score": round(friendliness, 4),
                "tier": friendliness_tier_name(friendliness),
            },
            "familiarity": {
                "coefficient": familiarity,
                "tier": familiarity_tier_name(familiarity),
            },
            "enrollment": enrollment,
            "profile_revision": self.revision,
            "session_id": session_id,
        }
