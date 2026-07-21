from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any


def read_json(path: str | Path, default: Any = None) -> Any:
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return default


def atomic_write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


class ChangeAwareWriter:
    def __init__(self, path: str | Path, heartbeat_seconds: float = 1.0):
        self.path = Path(path)
        self.heartbeat_seconds = heartbeat_seconds
        self._last_payload: str | None = None
        self._last_write = float("-inf")

    def write(self, value: Any, monotonic_now: float) -> bool:
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if payload == self._last_payload and monotonic_now - self._last_write < self.heartbeat_seconds:
            return False
        atomic_write_json(self.path, value)
        self._last_payload = payload
        self._last_write = monotonic_now
        return True

