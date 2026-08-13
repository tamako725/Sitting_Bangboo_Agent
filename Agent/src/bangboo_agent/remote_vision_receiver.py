from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import hmac
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

from .state_io import atomic_write_json


_TOP_LEVEL_REQUIRED_FIELDS = {
    "source", "session_id", "sequence", "captured_at", "monotonic_at", "state",
}
_TOP_LEVEL_FIELDS = _TOP_LEVEL_REQUIRED_FIELDS | {"frame_ref"}
_STATE_FIELDS = {
    "person_present",
    "primary_user_detected",
    "primary_user_track_id",
    "face_emotion",
    "eye_contact",
    "gesture",
    "hand_gesture",
    "hand_gesture_score",
    "distance_trend",
    "distance_level",
    "confidence",
    "target_horizontal",
    "face_target_screen",
    "identity",
    "lost_for_seconds",
    "recognizer",
    "meta",
}
_FACE_TARGET_FIELDS = {
    "x_normalized",
    "y_normalized",
    "azimuth_degrees",
    "elevation_degrees",
    "horizontal_fov_degrees",
    "vertical_fov_degrees",
}
_IDENTITY_FIELDS = {
    "status",
    "display_label",
    "friendliness",
    "familiarity",
    "enrollment",
    "profile_revision",
    "session_id",
    "stale",
}
_STATE_META_FIELDS = {"status", "recognizer", "frame_id", "inference_ms"}
_FRAME_REF_FIELDS = {
    "stream_session_id",
    "frame_id",
    "video_pts",
    "video_time_base_num",
    "video_time_base_den",
}


class RemoteVisionError(ValueError):
    def __init__(self, status: int, error: str, **details: Any):
        super().__init__(error)
        self.status = status
        self.error = error
        self.details = details

    def response(self) -> dict:
        return {"error": self.error, **self.details}


def _plain_string(value: Any, name: str, *, minimum: int = 1, maximum: int = 128) -> str:
    if not isinstance(value, str) or not minimum <= len(value) <= maximum:
        raise RemoteVisionError(400, "invalid_field", field=name)
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise RemoteVisionError(400, "invalid_field", field=name)
    return value


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise RemoteVisionError(400, "invalid_field", field=name)
    return value


def _number(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RemoteVisionError(400, "invalid_field", field=name)
    result = float(value)
    if not math.isfinite(result):
        raise RemoteVisionError(400, "invalid_field", field=name)
    if minimum is not None and result < minimum:
        raise RemoteVisionError(400, "invalid_field", field=name)
    if maximum is not None and result > maximum:
        raise RemoteVisionError(400, "invalid_field", field=name)
    return result


def _integer(
    value: Any,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RemoteVisionError(400, "invalid_field", field=name)
    if minimum is not None and value < minimum:
        raise RemoteVisionError(400, "invalid_field", field=name)
    if maximum is not None and value > maximum:
        raise RemoteVisionError(400, "invalid_field", field=name)
    return value


def _enum(value: Any, name: str, allowed: set[str], fallback: str) -> str:
    if not isinstance(value, str):
        raise RemoteVisionError(400, "invalid_field", field=name)
    return value if value in allowed else fallback


def _hand_gesture(value: Any) -> str:
    if not isinstance(value, str):
        raise RemoteVisionError(400, "invalid_field", field="state.hand_gesture")
    normalized = value.strip().replace("-", "_").replace(" ", "_").lower()
    aliases = {
        "closed_fist": "fist",
        "open_palm": "open_palm",
        "pointing_up": "pointing_up",
        "thumb_down": "thumbs_down",
        "thumbs_down": "thumbs_down",
        "thumb_up": "thumbs_up",
        "thumbs_up": "thumbs_up",
        "victory": "victory",
        "iloveyou": "love_you",
        "i_love_you": "love_you",
        "love_you": "love_you",
        "fist": "fist",
        "none": "none",
    }
    return aliases.get(normalized, "none")


def _reject_unknown(value: dict, allowed: set[str], name: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise RemoteVisionError(400, "unknown_field", field=f"{name}.{unknown[0]}")


def _sanitize_frame_ref(value: Any) -> dict | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise RemoteVisionError(400, "invalid_field", field="frame_ref")
    _reject_unknown(value, _FRAME_REF_FIELDS, "frame_ref")
    required = {"stream_session_id", "frame_id", "video_pts"}
    if not required <= value.keys():
        missing = sorted(required - value.keys())[0]
        raise RemoteVisionError(400, "missing_field", field=f"frame_ref.{missing}")
    return {
        "stream_session_id": _plain_string(
            value["stream_session_id"], "frame_ref.stream_session_id", maximum=128
        ),
        "frame_id": _integer(
            value["frame_id"], "frame_ref.frame_id", minimum=0
        ),
        "video_pts": _integer(
            value["video_pts"], "frame_ref.video_pts", minimum=0
        ),
        "video_time_base_num": _integer(
            value.get("video_time_base_num", 1),
            "frame_ref.video_time_base_num",
            minimum=1,
            maximum=1_000_000,
        ),
        "video_time_base_den": _integer(
            value.get("video_time_base_den", 90_000),
            "frame_ref.video_time_base_den",
            minimum=1,
            maximum=1_000_000_000,
        ),
    }


def _optional_text(value: Any, name: str, maximum: int = 128) -> str | None:
    if value is None:
        return None
    return _plain_string(value, name, minimum=1, maximum=maximum)


def _sanitize_face_target(value: Any) -> dict | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise RemoteVisionError(400, "invalid_field", field="state.face_target_screen")
    _reject_unknown(value, _FACE_TARGET_FIELDS, "state.face_target_screen")
    if not value:
        return None
    required = {
        "x_normalized": (-1.0, 1.0),
        "y_normalized": (-1.0, 1.0),
        "azimuth_degrees": (-90.0, 90.0),
        "elevation_degrees": (-90.0, 90.0),
    }
    if not required.keys() <= value.keys():
        missing = sorted(required.keys() - value.keys())[0]
        raise RemoteVisionError(
            400, "missing_field", field=f"state.face_target_screen.{missing}"
        )
    result = {
        name: _number(
            value[name], f"state.face_target_screen.{name}", minimum=bounds[0], maximum=bounds[1]
        )
        for name, bounds in required.items()
    }
    for name in ("horizontal_fov_degrees", "vertical_fov_degrees"):
        if name in value:
            result[name] = _number(
                value[name], f"state.face_target_screen.{name}", minimum=0.001, maximum=179.999
            )
    return result


def _sanitize_identity(value: Any) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise RemoteVisionError(400, "invalid_field", field="state.identity")
    _reject_unknown(value, _IDENTITY_FIELDS, "state.identity")
    result: dict[str, Any] = {}
    if "status" in value:
        result["status"] = _enum(
            value["status"],
            "state.identity.status",
            {"disabled", "unknown", "pending", "recognized"},
            "unknown",
        )
    if "display_label" in value:
        result["display_label"] = _optional_text(
            value["display_label"], "state.identity.display_label", 64
        )
    if "session_id" in value:
        result["session_id"] = _optional_text(
            value["session_id"], "state.identity.session_id", 128
        )
    if "stale" in value:
        result["stale"] = _boolean(value["stale"], "state.identity.stale")
    if "profile_revision" in value:
        revision = value["profile_revision"]
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise RemoteVisionError(400, "invalid_field", field="state.identity.profile_revision")
        result["profile_revision"] = revision
    if "enrollment" in value:
        result["enrollment"] = _enum(
            value["enrollment"],
            "state.identity.enrollment",
            {
                "disabled", "no_primary", "waiting_duration", "waiting_interaction",
                "waiting_quality", "enrolled", "failed", "recognized",
            },
            "no_primary",
        )
    friendliness = value.get("friendliness")
    if friendliness is not None:
        if not isinstance(friendliness, dict) or set(friendliness) - {"score", "tier"}:
            raise RemoteVisionError(400, "invalid_field", field="state.identity.friendliness")
        item: dict[str, Any] = {}
        if "score" in friendliness:
            item["score"] = _number(
                friendliness["score"], "state.identity.friendliness.score", minimum=1.0, maximum=5.0
            )
        if "tier" in friendliness:
            item["tier"] = _plain_string(
                friendliness["tier"], "state.identity.friendliness.tier", maximum=32
            )
        result["friendliness"] = item
    familiarity = value.get("familiarity")
    if familiarity is not None:
        if not isinstance(familiarity, dict) or set(familiarity) - {"coefficient", "tier"}:
            raise RemoteVisionError(400, "invalid_field", field="state.identity.familiarity")
        item = {}
        if "coefficient" in familiarity:
            item["coefficient"] = _number(
                familiarity["coefficient"],
                "state.identity.familiarity.coefficient",
                minimum=0.0,
                maximum=10.0,
            )
        if "tier" in familiarity:
            item["tier"] = _plain_string(
                familiarity["tier"], "state.identity.familiarity.tier", maximum=32
            )
        result["familiarity"] = item
    return result


def _sanitize_state(value: Any) -> dict:
    if not isinstance(value, dict):
        raise RemoteVisionError(400, "invalid_field", field="state")
    _reject_unknown(value, _STATE_FIELDS, "state")
    result: dict[str, Any] = {
        "person_present": _boolean(value.get("person_present", False), "state.person_present"),
        "primary_user_detected": _boolean(
            value.get("primary_user_detected", False), "state.primary_user_detected"
        ),
        "primary_user_track_id": _optional_text(
            value.get("primary_user_track_id", "none"), "state.primary_user_track_id", 128
        ) or "none",
        "face_emotion": _enum(
            value.get("face_emotion", "unknown"),
            "state.face_emotion",
            {"angry", "happy", "sad", "neutral", "fear", "disgust", "surprise", "unknown"},
            "unknown",
        ),
        "eye_contact": _boolean(value.get("eye_contact", False), "state.eye_contact"),
        "gesture": _enum(
            value.get("gesture", "none"),
            "state.gesture",
            {"none", "wave", "reach", "cover_camera"},
            "none",
        ),
        "hand_gesture": _hand_gesture(value.get("hand_gesture", "none")),
        "distance_trend": _enum(
            value.get("distance_trend", "unknown"),
            "state.distance_trend",
            {"approaching", "leaving", "stable", "unknown"},
            "unknown",
        ),
        "distance_level": _enum(
            value.get("distance_level", "unknown"),
            "state.distance_level",
            {"too_close", "near", "mid", "far", "unknown"},
            "unknown",
        ),
        "face_target_screen": _sanitize_face_target(value.get("face_target_screen")),
        "identity": _sanitize_identity(value.get("identity", {})),
    }
    for name in ("hand_gesture_score", "confidence"):
        result[name] = _number(
            value.get(name, 0.0), f"state.{name}", minimum=0.0, maximum=1.0
        )
    target_horizontal = value.get("target_horizontal")
    result["target_horizontal"] = (
        None
        if target_horizontal is None
        else _number(target_horizontal, "state.target_horizontal", minimum=-1.0, maximum=1.0)
    )
    lost_for = value.get("lost_for_seconds")
    result["lost_for_seconds"] = (
        None
        if lost_for is None
        else _number(lost_for, "state.lost_for_seconds", minimum=0.0, maximum=3600.0)
    )
    if "recognizer" in value:
        result["recognizer"] = _plain_string(value["recognizer"], "state.recognizer", maximum=64)
    state_meta = value.get("meta", {})
    if not isinstance(state_meta, dict):
        raise RemoteVisionError(400, "invalid_field", field="state.meta")
    _reject_unknown(state_meta, _STATE_META_FIELDS, "state.meta")
    clean_meta: dict[str, Any] = {}
    for name in ("status", "recognizer", "frame_id"):
        if name in state_meta:
            clean_meta[name] = _plain_string(
                state_meta[name], f"state.meta.{name}", maximum=128
            )
    if "inference_ms" in state_meta:
        clean_meta["inference_ms"] = _number(
            state_meta["inference_ms"], "state.meta.inference_ms", minimum=0.0, maximum=60000.0
        )
    result["meta"] = clean_meta

    # Contradictory action-driving fields are neutralized rather than allowed
    # to claim a face or primary user that the same packet says is absent.
    if not result["person_present"]:
        result["primary_user_detected"] = False
        result["gesture"] = (
            "cover_camera" if result["gesture"] == "cover_camera" else "none"
        )
    if not result["primary_user_detected"]:
        result.update({
            "primary_user_track_id": "none",
            "face_emotion": "unknown",
            "eye_contact": False,
            "hand_gesture": "none",
            "hand_gesture_score": 0.0,
            "distance_trend": "unknown",
            "distance_level": "unknown",
            "confidence": 0.0,
            "face_target_screen": None,
            "target_horizontal": None,
            "identity": {"status": "unknown", "display_label": None, "stale": True},
        })
    return result


class RemoteVisionReceiver:
    """Authenticate, validate and persist the latest Orin B-line packet."""

    def __init__(self, config: dict):
        self.allowed_source = _plain_string(
            config.get("allowed_source", "orin"), "remote_vision_input.allowed_source", maximum=64
        )
        self.snapshot_path = Path(config["snapshot"])
        self.retired_session_cache = max(1, int(config.get("retired_session_cache", 8)))
        self.wall_clock_synchronized = bool(config.get("wall_clock_synchronized", False))
        token_env = _plain_string(
            config.get("token_env", "BANGBOO_VISION_TOKEN"),
            "remote_vision_input.token_env",
            maximum=128,
        )
        token = os.environ.get(token_env)
        if not token:
            raise RuntimeError(f"remote vision token environment variable is not set: {token_env}")
        self._token = token
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._active_key: tuple[str, str] | None = None
        self._last_sequence: int | None = None
        self._retired: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._latest: dict | None = None

    def authenticated(self, authorization: str | None) -> bool:
        if not isinstance(authorization, str) or not authorization.startswith("Bearer "):
            return False
        candidate = authorization[len("Bearer "):]
        return bool(candidate) and hmac.compare_digest(candidate, self._token)

    def accept(
        self,
        payload: Any,
        *,
        received_at: float | None = None,
        received_monotonic: float | None = None,
    ) -> dict:
        if not isinstance(payload, dict):
            raise RemoteVisionError(400, "invalid_payload")
        _reject_unknown(payload, _TOP_LEVEL_FIELDS, "payload")
        missing = sorted(_TOP_LEVEL_REQUIRED_FIELDS - payload.keys())
        if missing:
            raise RemoteVisionError(400, "missing_field", field=missing[0])
        source = _plain_string(payload["source"], "source", maximum=64)
        if source != self.allowed_source:
            raise RemoteVisionError(400, "source_not_allowed")
        session_id = _plain_string(payload["session_id"], "session_id", maximum=128)
        sequence = payload["sequence"]
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
            raise RemoteVisionError(400, "invalid_field", field="sequence")
        captured_at = _number(payload["captured_at"], "captured_at", minimum=0.0)
        remote_monotonic = _number(payload["monotonic_at"], "monotonic_at", minimum=0.0)
        frame_ref = _sanitize_frame_ref(payload.get("frame_ref"))
        state = _sanitize_state(payload["state"])
        wall_now = time.time() if received_at is None else _number(received_at, "received_at")
        monotonic_now = (
            time.monotonic()
            if received_monotonic is None
            else _number(received_monotonic, "received_monotonic", minimum=0.0)
        )
        key = (source, session_id)
        with self._lock:
            if key in self._retired:
                raise RemoteVisionError(
                    409,
                    "retired_session",
                    last_sequence=self._retired[key],
                )
            if self._active_key == key:
                assert self._last_sequence is not None
                if sequence <= self._last_sequence:
                    raise RemoteVisionError(
                        409,
                        "stale_or_duplicate_sequence",
                        last_sequence=self._last_sequence,
                    )
            elif self._active_key is not None:
                assert self._last_sequence is not None
                self._retired[self._active_key] = self._last_sequence
                self._retired.move_to_end(self._active_key)
                while len(self._retired) > self.retired_session_cache:
                    self._retired.popitem(last=False)

            transport_age_ms = (
                max(0.0, (wall_now - captured_at) * 1000.0)
                if self.wall_clock_synchronized
                else None
            )
            snapshot = {
                "schema_version": 1,
                "source": source,
                "session_id": session_id,
                "sequence": sequence,
                "captured_at": captured_at,
                "remote_monotonic_at": remote_monotonic,
                "frame_ref": frame_ref,
                "received_at": wall_now,
                "received_monotonic": monotonic_now,
                "transport_age_ms": (
                    round(transport_age_ms, 3) if transport_age_ms is not None else None
                ),
                "state": state,
                "meta": {"available": True, "stale": False, "status": "ok"},
            }
            self._active_key = key
            self._last_sequence = sequence
            self._latest = snapshot

        # Serializing writes independently from the state lock lets another
        # request validate while fsync is running, without allowing an older
        # accepted request to overwrite a newer snapshot.
        self._persist_latest(snapshot)
        return {"ok": True, "session_id": session_id, "sequence": sequence}

    def _persist_latest(self, accepted_snapshot: dict) -> None:
        with self._write_lock:
            with self._lock:
                latest = self._latest
                if latest is None:
                    return
                snapshot = deepcopy(latest)
            atomic_write_json(self.snapshot_path, snapshot)

    def latest(self) -> dict | None:
        with self._lock:
            return deepcopy(self._latest)
