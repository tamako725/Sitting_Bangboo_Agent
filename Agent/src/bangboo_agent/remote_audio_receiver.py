from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlparse

from .ipc import put_latest
from .state_io import atomic_write_json


REMOTE_AUDIO_PATH = "/api/v1/perception/audio"
_TOP_LEVEL_FIELDS = {
    "schema_version",
    "source",
    "session_id",
    "sequence",
    "captured_at",
    "monotonic_at",
    "state",
    "event_counters",
    "meta",
}
_COUNTER_FIELDS = {
    "loud_noise",
    "keyword_just_detected",
    "environmental_play_just_detected",
}
# Older Orin senders may still include this retired field. Accept it during
# rolling deployment, but deliberately discard it so speech cannot recreate
# the removed COMMAND_STOP decision path.
_RETIRED_COUNTER_FIELDS = {"command_stop_just_detected"}
_STRING_STATE_FIELDS = {
    "asr_text",
    "speech_emotion",
    "keyword",
    "semantic_intent",
    "asr_status",
    "asr_error",
    "recognizer",
}
_BOOLEAN_STATE_FIELDS = {"speech_detected", "beat_detected"}
_NUMBER_STATE_FIELDS = {
    "semantic_intent_confidence",
    "rms",
    "rms_normalized",
    "vad_probability",
    "clipping_ratio",
    "noise_floor_rms",
    "dc_offset",
    "calibration_progress",
    "asr_latency_seconds",
    "asr_audio_seconds",
    "asr_result_age_seconds",
}


class RemoteAudioError(ValueError):
    def __init__(self, status: int, error: str, **details: Any):
        super().__init__(error)
        self.status = status
        self.error = error
        self.details = details

    def response(self) -> dict:
        return {"error": self.error, **self.details}


def _reject_json_constant(value: str):
    raise ValueError(f"non-finite JSON number: {value}")


def _unique_json_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _plain_string(
    value: Any,
    name: str,
    *,
    minimum: int = 1,
    maximum: int = 128,
) -> str:
    if not isinstance(value, str) or not minimum <= len(value) <= maximum:
        raise RemoteAudioError(400, "invalid_field", field=name)
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise RemoteAudioError(400, "invalid_field", field=name)
    return value


def _number(value: Any, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RemoteAudioError(400, "invalid_field", field=name)
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise RemoteAudioError(400, "invalid_field", field=name)
    return result


def _validate_json_value(value: Any, name: str, depth: int = 0) -> None:
    """Allow forward-compatible ASR fields while rejecting unsafe JSON values."""
    if depth > 4:
        raise RemoteAudioError(400, "invalid_field", field=name)
    if value is None or isinstance(value, (str, bool, int)):
        if isinstance(value, str) and len(value) > 4096:
            raise RemoteAudioError(400, "invalid_field", field=name)
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RemoteAudioError(400, "invalid_field", field=name)
        return
    if isinstance(value, list):
        if len(value) > 256:
            raise RemoteAudioError(400, "invalid_field", field=name)
        for index, item in enumerate(value):
            _validate_json_value(item, f"{name}[{index}]", depth + 1)
        return
    if isinstance(value, dict):
        if len(value) > 128:
            raise RemoteAudioError(400, "invalid_field", field=name)
        for key, item in value.items():
            if not isinstance(key, str) or len(key) > 128:
                raise RemoteAudioError(400, "invalid_field", field=name)
            _validate_json_value(item, f"{name}.{key}", depth + 1)
        return
    raise RemoteAudioError(400, "invalid_field", field=name)


def _sanitize_state(value: Any) -> dict:
    if not isinstance(value, dict):
        raise RemoteAudioError(400, "invalid_field", field="state")
    _validate_json_value(value, "state")
    result = deepcopy(value)
    for field in _STRING_STATE_FIELDS:
        item = result.get(field)
        if item is not None and not isinstance(item, str):
            raise RemoteAudioError(400, "invalid_field", field=f"state.{field}")
    for field in _BOOLEAN_STATE_FIELDS:
        item = result.get(field)
        if item is not None and not isinstance(item, bool):
            raise RemoteAudioError(400, "invalid_field", field=f"state.{field}")
    directed = result.get("speech_directed_to_robot")
    if directed is not None and not isinstance(directed, (bool, str)):
        raise RemoteAudioError(
            400, "invalid_field", field="state.speech_directed_to_robot"
        )
    for field in _NUMBER_STATE_FIELDS:
        item = result.get(field)
        if item is not None:
            _number(item, f"state.{field}")
    dropped = result.get("asr_dropped_utterances")
    if (
        dropped is not None
        and (isinstance(dropped, bool) or not isinstance(dropped, int) or dropped < 0)
    ):
        raise RemoteAudioError(
            400, "invalid_field", field="state.asr_dropped_utterances"
        )
    result.setdefault("recognizer", "remote_silero_paraformer_seaco_bge")
    result.setdefault("asr_status", "ready")
    return result


def _sanitize_counters(value: Any) -> dict:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise RemoteAudioError(400, "invalid_field", field="event_counters")
    unknown = sorted(set(value) - _COUNTER_FIELDS - _RETIRED_COUNTER_FIELDS)
    if unknown:
        raise RemoteAudioError(
            400, "unknown_field", field=f"event_counters.{unknown[0]}"
        )
    result = {}
    for field in _COUNTER_FIELDS:
        item = value.get(field, 0)
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise RemoteAudioError(400, "invalid_field", field=f"event_counters.{field}")
        result[field] = item
    return result


class RemoteAudioReceiver:
    """Authenticate and publish the latest structured Orin C-line state."""

    def __init__(self, config: dict, audio_queue):
        self.allowed_source = _plain_string(
            config.get("allowed_source", "orin"),
            "remote_audio_input.allowed_source",
            maximum=64,
        )
        self.snapshot_path = Path(config["snapshot"])
        self.retired_session_cache = max(
            1, int(config.get("retired_session_cache", 8))
        )
        token_env = _plain_string(
            config.get("token_env", "BANGBOO_AUDIO_TOKEN"),
            "remote_audio_input.token_env",
            maximum=128,
        )
        token = os.environ.get(token_env)
        if not token:
            raise RuntimeError(
                f"remote audio token environment variable is not set: {token_env}"
            )
        self._token = token
        self._audio_queue = audio_queue
        self._lock = threading.Lock()
        self._publish_lock = threading.Lock()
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
            raise RemoteAudioError(400, "invalid_payload")
        unknown = sorted(set(payload) - _TOP_LEVEL_FIELDS)
        if unknown:
            raise RemoteAudioError(400, "unknown_field", field=unknown[0])
        for field in ("source", "session_id", "sequence", "captured_at", "state"):
            if field not in payload:
                raise RemoteAudioError(400, "missing_field", field=field)

        source = _plain_string(payload["source"], "source", maximum=64)
        if source != self.allowed_source:
            raise RemoteAudioError(400, "source_not_allowed")
        session_id = _plain_string(payload["session_id"], "session_id", maximum=128)
        sequence = payload["sequence"]
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
            raise RemoteAudioError(400, "invalid_field", field="sequence")
        captured_at = _number(payload["captured_at"], "captured_at", minimum=0.0)
        remote_monotonic = payload.get("monotonic_at")
        if remote_monotonic is not None:
            remote_monotonic = _number(
                remote_monotonic, "monotonic_at", minimum=0.0
            )
        state = _sanitize_state(payload["state"])
        counters = _sanitize_counters(payload.get("event_counters"))
        sender_meta = payload.get("meta", {})
        if not isinstance(sender_meta, dict):
            raise RemoteAudioError(400, "invalid_field", field="meta")
        _validate_json_value(sender_meta, "meta")

        wall_now = time.time() if received_at is None else _number(received_at, "received_at")
        monotonic_now = (
            time.monotonic()
            if received_monotonic is None
            else _number(received_monotonic, "received_monotonic", minimum=0.0)
        )
        key = (source, session_id)
        with self._lock:
            if key in self._retired:
                raise RemoteAudioError(
                    409, "retired_session", last_sequence=self._retired[key]
                )
            if self._active_key == key:
                assert self._last_sequence is not None
                if sequence <= self._last_sequence:
                    raise RemoteAudioError(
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

            value = {
                "schema_version": 1,
                "state": state,
                "event_counters": counters,
                "meta": {
                    "line": "C",
                    "status": "ok",
                    "error": None,
                    "transport": "ethernet_http",
                    "source": source,
                    "session_id": session_id,
                    "sequence": sequence,
                    "captured_at": captured_at,
                    "remote_monotonic_at": remote_monotonic,
                    "received_at": wall_now,
                    # C-line freshness is always based on the Pi's clock.
                    "monotonic_at": monotonic_now,
                },
            }
            self._active_key = key
            self._last_sequence = sequence
            self._latest = value

        self._publish_latest()
        return {"ok": True, "session_id": session_id, "sequence": sequence}

    def _publish_latest(self) -> None:
        # Concurrent requests may finish out of order. Always persist and queue
        # the newest accepted packet, never the request-local packet.
        with self._publish_lock:
            with self._lock:
                if self._latest is None:
                    return
                value = deepcopy(self._latest)
            atomic_write_json(self.snapshot_path, value)
            os.chmod(self.snapshot_path, 0o600)
            put_latest(self._audio_queue, value)

    def latest(self) -> dict | None:
        with self._lock:
            return deepcopy(self._latest)


class RemoteAudioHandler(BaseHTTPRequestHandler):
    server_version = "BangbooRemoteAudio/1"

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(2.0)

    def log_message(self, format: str, *args) -> None:
        return

    def _reply(self, status: int, value: dict, *, authenticate: bool = False) -> None:
        body = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if authenticate:
            self.send_header("WWW-Authenticate", "Bearer")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def do_GET(self) -> None:
        if urlparse(self.path).path != "/healthz":
            self._reply(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        receiver: RemoteAudioReceiver = self.server.receiver  # type: ignore[attr-defined]
        latest = receiver.latest()
        age = None
        if latest is not None:
            age = max(0.0, time.monotonic() - latest["meta"]["monotonic_at"])
        self._reply(
            HTTPStatus.OK,
            {
                "ok": True,
                "service": "bangboo-remote-audio",
                "transport": "ethernet_http",
                "source": receiver.allowed_source,
                "latest_sequence": latest["meta"]["sequence"] if latest else None,
                "latest_age_seconds": round(age, 3) if age is not None else None,
            },
        )

    def do_POST(self) -> None:
        if urlparse(self.path).path != REMOTE_AUDIO_PATH:
            self._reply(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        receiver: RemoteAudioReceiver = self.server.receiver  # type: ignore[attr-defined]
        if not receiver.authenticated(self.headers.get("Authorization")):
            self._reply(
                HTTPStatus.UNAUTHORIZED,
                {"error": "unauthorized"},
                authenticate=True,
            )
            return
        if self.headers.get_content_type() != "application/json":
            self._reply(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                {"error": "unsupported_media_type"},
            )
            return
        raw_length = self.headers.get("Content-Length")
        try:
            content_length = int(raw_length) if raw_length is not None else -1
        except ValueError:
            content_length = -1
        if content_length <= 0:
            self._reply(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
            return
        maximum = int(self.server.max_body_bytes)  # type: ignore[attr-defined]
        if content_length > maximum:
            self._reply(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "body_too_large"})
            return
        try:
            body = self.rfile.read(content_length)
        except TimeoutError:
            self._reply(HTTPStatus.REQUEST_TIMEOUT, {"error": "request_timeout"})
            return
        if len(body) != content_length:
            self._reply(HTTPStatus.BAD_REQUEST, {"error": "incomplete_body"})
            return
        try:
            payload = json.loads(
                body.decode("utf-8"),
                parse_constant=_reject_json_constant,
                object_pairs_hook=_unique_json_object,
            )
            response = receiver.accept(payload)
        except RemoteAudioError as error:
            self._reply(error.status, error.response())
            return
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            self._reply(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
            return
        except OSError:
            self._reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "snapshot_write_failed"})
            return
        self._reply(HTTPStatus.ACCEPTED, response)


class RemoteAudioServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def remote_audio_receiver_worker(config: dict, audio_queue, stop_event) -> None:
    remote = config["remote_audio_input"]
    receiver = RemoteAudioReceiver(remote, audio_queue)
    server = RemoteAudioServer(
        (str(remote["host"]), int(remote["port"])), RemoteAudioHandler
    )
    server.timeout = 0.1
    server.receiver = receiver
    server.max_body_bytes = int(remote.get("max_body_bytes", 65536))
    print(
        f"[remote-audio-input] listening on {remote['host']}:{remote['port']}",
        flush=True,
    )
    try:
        while not stop_event.is_set():
            server.handle_request()
    finally:
        server.server_close()
