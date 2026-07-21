from __future__ import annotations

from queue import Empty, Full
from typing import Any


def put_latest(queue, item: Any) -> None:
    try:
        queue.put_nowait(item)
        return
    except Full:
        pass
    try:
        queue.get_nowait()
    except Empty:
        pass
    try:
        queue.put_nowait(item)
    except Full:
        pass


def drain_latest(queue, fallback: Any = None) -> Any:
    latest = fallback
    while True:
        try:
            latest = queue.get_nowait()
        except Empty:
            return latest

