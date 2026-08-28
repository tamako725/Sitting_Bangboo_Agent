from __future__ import annotations

from copy import deepcopy
from http import HTTPStatus
from urllib.error import HTTPError
from urllib.request import Request, build_opener
import json
import os
import queue
import threading
import time
import uuid


class RemoteAudioSender:
    """Publish the latest completed C-line state without blocking audio capture."""

    def __init__(self, config: dict):
        self.enabled = bool(config.get("enabled", False))
        self.endpoint = str(config.get("endpoint", "")).strip()
        self.source = str(config.get("source", "orin")).strip()
        self.token_env = str(config.get("token_env", "BANGBOO_AUDIO_TOKEN")).strip()
        self.token_file = str(config.get("token_file", "")).strip()
        self.connect_timeout = max(0.1, float(config.get("connect_timeout_seconds", 1.0)))
        self.request_timeout = max(
            self.connect_timeout, float(config.get("request_timeout_seconds", 2.0))
        )
        self.retry_seconds = max(0.05, float(config.get("retry_seconds", 0.5)))
        self.publish_period = 1.0 / max(0.1, float(config.get("publish_fps", 10.0)))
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

    def start(self) -> bool:
        if not self.enabled:
            return False
        if not self.endpoint.startswith(("http://", "https://")):
            raise ValueError("remote audio endpoint must use http:// or https://")
        if not self.source or len(self.source) > 64:
            raise ValueError("remote audio source must contain 1 to 64 characters")
        if not self.token_env:
            raise ValueError("remote audio token_env must not be empty")
        self.token = os.environ.get(self.token_env, "")
        if not self.token and self.token_file:
            token_path = os.path.expanduser(self.token_file)
            try:
                self.token = open(token_path, encoding="utf-8").read().strip()
            except OSError as error:
                raise ValueError(f"cannot read remote audio token file: {token_path}: {error}") from error
        if not self.token:
            if not self.token_file:
                raise ValueError(
                    f"remote audio token environment variable is not set: {self.token_env}"
                )
            raise ValueError(
                f"remote audio token is unavailable: env={self.token_env} file={self.token_file or '-'}"
            )
        self.thread = threading.Thread(
            target=self._run, name="remote-audio-http", daemon=True
        )
        self.thread.start()
        print(
            f"Remote audio output endpoint={self.endpoint} source={self.source} "
            f"session={self.session_id}",
            flush=True,
        )
        return True

    def submit(self, value: dict) -> None:
        if self.thread is None or self.stop_event.is_set():
            return
        state = value.get("state", {})
        counters = value.get("event_counters", {})
        signature = (
            state.get("speech_detected"),
            state.get("asr_text"),
            state.get("asr_status"),
            tuple(sorted(counters.items())),
        )
        now = time.monotonic()
        if now < self.next_publish_at and signature == self.last_signature:
            return
        self.next_publish_at = now + self.publish_period
        self.last_signature = signature
        self.sequence += 1
        payload = {
            "source": self.source,
            "session_id": self.session_id,
            "sequence": self.sequence,
            "captured_at": float(value.get("meta", {}).get("captured_at", time.time())),
            "state": deepcopy(state),
            "event_counters": deepcopy(counters),
        }
        try:
            self.pending.put_nowait(payload)
            return
        except queue.Full:
            pass
        try:
            self.pending.get_nowait()
        except queue.Empty:
            pass
        try:
            self.pending.put_nowait(payload)
        except queue.Full:
            pass

    def close(self) -> None:
        self.stop_event.set()
        if self.thread is None:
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

    def _send(self, payload: dict) -> bool:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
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
                if response.status != HTTPStatus.ACCEPTED:
                    raise RuntimeError(f"unexpected HTTP status {response.status}")
            return True
        except HTTPError as error:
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
                    return
                current = newer
            except queue.Empty:
                pass
            if current is None:
                continue
            now = time.monotonic()
            if now < retry_at:
                self.stop_event.wait(min(0.05, retry_at - now))
                continue
            try:
                if self._send(current):
                    current = None
                    self.last_error = None
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                if message != self.last_error:
                    print(f"[remote-audio] send failed: {message}", flush=True)
                    self.last_error = message
                retry_at = time.monotonic() + self.retry_seconds
