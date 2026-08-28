from __future__ import annotations

from copy import deepcopy
from collections import deque
from http import HTTPStatus
from urllib.error import HTTPError
from urllib.request import Request, build_opener
import json
import os
import queue
import threading
import time
import uuid

from ..state_io import atomic_write_json
from ..video_frame_ref import normalize_frame_ref


class RemoteVisionSender:
    """Publish latest-only structured B-line state without blocking vision."""

    def __init__(self, config: dict):
        self.enabled = bool(config.get("enabled", False))
        self.endpoint = str(config.get("endpoint", "")).strip()
        self.source = str(config.get("source", "orin")).strip()
        self.token_env = str(config.get("token_env", "BANGBOO_VISION_TOKEN")).strip()
        self.request_timeout = max(0.1, float(config.get("request_timeout_seconds", 2.0)))
        self.retry_seconds = max(0.05, float(config.get("retry_seconds", 0.5)))
        self.publish_period = 1.0 / max(0.1, float(config.get("publish_fps", 20.0)))
        # A source nominally running at the same rate commonly arrives a few
        # hundred microseconds before the floating-point deadline.  Without a
        # small tolerance, every early sample is rejected and the sender falls
        # into a stable half-rate cadence (20 Hz input becomes about 10 Hz).
        self.publish_tolerance = min(0.0025, self.publish_period * 0.05)
        self.snapshot_path = str(config.get("snapshot", "")).strip()
        self.metrics_period = 1.0 / max(
            0.1, float(config.get("metrics_snapshot_fps", 2.0))
        )
        self.session_id = uuid.uuid4().hex
        self.sequence = 0
        self.next_publish_at = 0.0
        self.last_signature: tuple | None = None
        self.pending: queue.Queue[dict | None] = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.last_error: str | None = None
        self.opener = build_opener()
        self.token = ""
        self.metrics_lock = threading.Lock()
        self.started_at = time.time()
        self.started_monotonic = time.monotonic()
        self.next_metrics_write_at = 0.0
        self.sent_events: deque[float] = deque()
        self.metrics = {
            "connection_state": "disabled" if not self.enabled else "starting",
            "submitted": 0,
            "sent": 0,
            "replaced_frames": 0,
            "retry_count": 0,
            "consecutive_failures": 0,
            "last_http_status": None,
            "last_acked_sequence": None,
            "pending_sequence": None,
            "last_success_at": None,
            "last_error": None,
        }

    def start(self) -> bool:
        if not self.enabled:
            self._write_snapshot(force=True)
            return False
        if not self.endpoint.startswith(("http://", "https://")):
            raise ValueError("remote vision endpoint must use http:// or https://")
        if not self.source or len(self.source) > 64:
            raise ValueError("remote vision source must contain 1 to 64 characters")
        if not self.token_env:
            raise ValueError("remote vision token_env must not be empty")
        self.token = os.environ.get(self.token_env, "")
        if not self.token:
            raise ValueError(
                f"remote vision token environment variable is not set: {self.token_env}"
            )
        with self.metrics_lock:
            self.metrics["connection_state"] = "connecting"
        self.thread = threading.Thread(
            target=self._run, name="remote-vision-http", daemon=True
        )
        self.thread.start()
        self._write_snapshot(force=True)
        print(
            f"Remote vision output endpoint={self.endpoint} source={self.source} "
            f"session={self.session_id}",
            flush=True,
        )
        return True

    @staticmethod
    def _signature(value: dict) -> tuple:
        identity = value.get("identity", {})
        return (
            value.get("person_present"),
            value.get("primary_user_detected"),
            value.get("primary_user_track_id"),
            value.get("face_emotion"),
            value.get("eye_contact"),
            value.get("gesture"),
            value.get("hand_gesture"),
            value.get("distance_trend"),
            value.get("distance_level"),
            json.dumps(value.get("face_target_screen"), sort_keys=True),
            identity.get("status"),
            identity.get("profile_revision"),
            value.get("meta", {}).get("status"),
            value.get("meta", {}).get("error"),
        )

    @staticmethod
    def _transport_state(value: dict) -> dict:
        """Keep the wire payload inside the Pi receiver's strict allowlist."""
        allowed = {
            "person_present",
            "primary_user_detected",
            "primary_user_track_id",
            "face_emotion",
            "eye_contact",
            "gesture",
            "hand_gesture_score",
            "distance_trend",
            "distance_level",
            "confidence",
            "target_horizontal",
            "face_target_screen",
            "lost_for_seconds",
            "recognizer",
        }
        result = {name: deepcopy(value[name]) for name in allowed if name in value}
        gesture_names = {
            "None": "none",
            "Closed_Fist": "fist",
            "Open_Palm": "open_palm",
            "Pointing_Up": "pointing_up",
            "Thumb_Down": "thumbs_down",
            "Thumb_Up": "thumbs_up",
            "Victory": "victory",
            "ILoveYou": "love_you",
        }
        hand_gesture = value.get("hand_gesture", "none")
        result["hand_gesture"] = gesture_names.get(hand_gesture, hand_gesture)

        identity = deepcopy(value.get("identity", {}))
        if identity.get("status") == "known":
            identity["status"] = "recognized"
        result["identity"] = identity

        local_meta = value.get("meta", {})
        clean_meta = {}
        for name in ("status", "recognizer", "frame_id"):
            item = local_meta.get(name)
            if isinstance(item, str) and item:
                clean_meta[name] = item
        performance = local_meta.get("performance", {})
        inference_ms = performance.get("vision_total_ms")
        if isinstance(inference_ms, (int, float)) and not isinstance(inference_ms, bool):
            clean_meta["inference_ms"] = float(inference_ms)
        result["meta"] = clean_meta
        return result

    def submit(self, value: dict) -> None:
        if self.thread is None or self.stop_event.is_set():
            return
        signature = self._signature(value)
        now = time.monotonic()
        unchanged = signature == self.last_signature
        if unchanged and now + self.publish_tolerance < self.next_publish_at:
            return
        if unchanged and self.next_publish_at > 0.0:
            if now > self.next_publish_at + self.publish_period:
                self.next_publish_at = now + self.publish_period
            else:
                self.next_publish_at += self.publish_period
        else:
            self.next_publish_at = now + self.publish_period
        self.last_signature = signature
        self.sequence += 1
        meta = value.get("meta", {})
        payload = {
            "source": self.source,
            "session_id": self.session_id,
            "sequence": self.sequence,
            "captured_at": float(meta.get("captured_at", time.time())),
            "monotonic_at": float(meta.get("monotonic_at", now)),
            "state": self._transport_state(value),
        }
        frame_ref = normalize_frame_ref(meta.get("frame_ref"))
        if frame_ref is not None:
            payload["frame_ref"] = frame_ref
        with self.metrics_lock:
            self.metrics["submitted"] += 1
            self.metrics["pending_sequence"] = self.sequence
        try:
            self.pending.put_nowait(payload)
            return
        except queue.Full:
            pass
        try:
            self.pending.get_nowait()
            with self.metrics_lock:
                self.metrics["replaced_frames"] += 1
        except queue.Empty:
            pass
        try:
            self.pending.put_nowait(payload)
        except queue.Full:
            pass

    def close(self) -> None:
        self.stop_event.set()
        if self.thread is None:
            self._set_connection_state("stopped" if self.enabled else "disabled")
            self._write_snapshot(force=True)
            return
        try:
            self.pending.put_nowait(None)
        except queue.Full:
            try:
                self.pending.get_nowait()
                self.pending.put_nowait(None)
            except queue.Empty:
                pass
        self.thread.join(timeout=self.request_timeout + 1.0)
        self.thread = None
        self._set_connection_state("stopped")
        self._write_snapshot(force=True)

    def _set_connection_state(self, value: str) -> None:
        with self.metrics_lock:
            self.metrics["connection_state"] = value

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self.metrics_lock:
            while self.sent_events and now - self.sent_events[0] > 3.0:
                self.sent_events.popleft()
            span = (
                self.sent_events[-1] - self.sent_events[0]
                if len(self.sent_events) > 1 else 0.0
            )
            sent_fps = (len(self.sent_events) - 1) / span if span > 0 else 0.0
            metrics = deepcopy(self.metrics)
        return {
            "schema_version": 1,
            "enabled": self.enabled,
            "endpoint": self.endpoint,
            "source": self.source,
            "session_id": self.session_id,
            "started_at": self.started_at,
            "uptime_seconds": round(max(0.0, now - self.started_monotonic), 3),
            "sent_fps": round(sent_fps, 2),
            **metrics,
            "updated_at": time.time(),
            "updated_monotonic": now,
        }

    def _write_snapshot(self, *, force: bool = False) -> None:
        if not self.snapshot_path:
            return
        now = time.monotonic()
        if not force and now < self.next_metrics_write_at:
            return
        self.next_metrics_write_at = now + self.metrics_period
        try:
            atomic_write_json(self.snapshot_path, self.snapshot())
        except OSError as error:
            message = f"{type(error).__name__}: {error}"
            if message != self.last_error:
                print(f"[remote-vision] metrics snapshot failed: {message}", flush=True)

    def _send(self, payload: dict) -> bool:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        request = Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json; charset=utf-8",
            },
        )
        try:
            with self.opener.open(request, timeout=self.request_timeout) as response:
                with self.metrics_lock:
                    self.metrics["last_http_status"] = int(response.status)
                if response.status != HTTPStatus.ACCEPTED:
                    raise RuntimeError(f"unexpected HTTP status {response.status}")
            return True
        except HTTPError as error:
            with self.metrics_lock:
                self.metrics["last_http_status"] = int(error.code)
            if error.code == HTTPStatus.CONFLICT:
                try:
                    detail = json.loads(error.read().decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    detail = {}
                if int(detail.get("last_sequence", -1)) >= int(payload["sequence"]):
                    return True
            raise

    def _run(self) -> None:
        current: dict | None = None
        retry_at = 0.0
        while not self.stop_event.is_set():
            try:
                newer = self.pending.get(timeout=0.1 if current is None else 0.0)
                if newer is None:
                    break
                if current is not None:
                    with self.metrics_lock:
                        self.metrics["replaced_frames"] += 1
                current = newer
                with self.metrics_lock:
                    self.metrics["pending_sequence"] = current["sequence"]
            except queue.Empty:
                pass
            if current is None:
                self._write_snapshot()
                continue
            now = time.monotonic()
            if now < retry_at:
                self._write_snapshot()
                self.stop_event.wait(min(0.05, retry_at - now))
                continue
            try:
                if self._send(current):
                    acknowledged_at = time.time()
                    with self.metrics_lock:
                        self.metrics["sent"] += 1
                        self.metrics["last_acked_sequence"] = current["sequence"]
                        self.metrics["pending_sequence"] = None
                        self.metrics["consecutive_failures"] = 0
                        self.metrics["last_success_at"] = acknowledged_at
                        self.metrics["last_error"] = None
                        self.metrics["connection_state"] = "ok"
                        self.sent_events.append(time.monotonic())
                    current = None
                    self.last_error = None
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                with self.metrics_lock:
                    self.metrics["retry_count"] += 1
                    self.metrics["consecutive_failures"] += 1
                    self.metrics["last_error"] = message
                    self.metrics["connection_state"] = "error"
                if message != self.last_error:
                    print(f"[remote-vision] send failed: {message}", flush=True)
                    self.last_error = message
                retry_at = time.monotonic() + self.retry_seconds
            self._write_snapshot()
        self._write_snapshot(force=True)
