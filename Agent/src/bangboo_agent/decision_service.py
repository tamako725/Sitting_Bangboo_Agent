from __future__ import annotations

from queue import Full
import time

from .decision import RuleEngine
from .ipc import drain_latest
from .state_io import ChangeAwareWriter


def decision_worker(config: dict, input_queue, relationship_queue, stop_event) -> None:
    """The sole owner and writer of decision_snapshot.json."""
    engine = RuleEngine(config["decision"])
    writer = ChangeAwareWriter(f"{config['paths']['runtime']}/decision_snapshot.json", 0.5)
    period = 1.0 / float(config["decision"]["update_fps"])
    snapshot = {"sequence": 0, "lines": {}}
    next_file_write = 0.0
    last_action = None
    relationship_sequence = time.monotonic_ns()
    dropped_relationship_messages = 0
    while not stop_event.is_set():
        started = time.monotonic()
        snapshot = drain_latest(input_queue, snapshot)
        age = started - float(snapshot.get("monotonic_at", started))
        effective = snapshot if age <= float(config["decision"]["input_ttl_seconds"]) else {
            "sequence": snapshot.get("sequence"), "lines": {}, "input_stale": True,
        }
        decision = engine.update(effective, started)
        decision["input_stale"] = age > float(config["decision"]["input_ttl_seconds"])
        vision = (
            effective.get("lines", {})
            .get("B", {})
            .get("data")
            or {}
        )
        identity = vision.get("identity") or {}
        session_id = identity.get("session_id")
        primary_present = bool(vision.get("primary_user_detected", False))
        if (
            config.get("user_library", {}).get("enabled", False)
            and session_id
            and primary_present
        ):
            relationship_sequence += 1
            relationship = {
                "session_id": str(session_id),
                "sequence": relationship_sequence,
                "M": decision["M"],
                "fired_stimuli": list(decision.get("fired_stimuli", [])),
                "monotonic_at": started,
                "captured_at": time.time(),
            }
            try:
                relationship_queue.put(relationship, timeout=min(0.02, period * 0.25))
            except Full:
                dropped_relationship_messages += 1
        decision["profile_delivery_dropped"] = dropped_relationship_messages
        urgent_change = decision["action_code"] != last_action or any(decision["events"].values())
        if urgent_change or started >= next_file_write:
            writer.write(decision, started)
            next_file_write = started + 0.2
            last_action = decision["action_code"]
        stop_event.wait(max(0.0, period - (time.monotonic() - started)))
