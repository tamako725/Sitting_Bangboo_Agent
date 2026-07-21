from __future__ import annotations

import time

from .decision import RuleEngine
from .ipc import drain_latest
from .state_io import ChangeAwareWriter


def decision_worker(config: dict, input_queue, stop_event) -> None:
    """The sole owner and writer of decision_snapshot.json."""
    engine = RuleEngine(config["decision"])
    writer = ChangeAwareWriter(f"{config['paths']['runtime']}/decision_snapshot.json", 0.5)
    period = 1.0 / float(config["decision"]["update_fps"])
    snapshot = {"sequence": 0, "lines": {}}
    next_file_write = 0.0
    last_action = None
    while not stop_event.is_set():
        started = time.monotonic()
        snapshot = drain_latest(input_queue, snapshot)
        age = started - float(snapshot.get("monotonic_at", started))
        effective = snapshot if age <= float(config["decision"]["input_ttl_seconds"]) else {
            "sequence": snapshot.get("sequence"), "lines": {}, "input_stale": True,
        }
        decision = engine.update(effective, started)
        decision["input_stale"] = age > float(config["decision"]["input_ttl_seconds"])
        urgent_change = decision["action_code"] != last_action or any(decision["events"].values())
        if urgent_change or started >= next_file_write:
            writer.write(decision, started)
            next_file_write = started + 0.2
            last_action = decision["action_code"]
        stop_event.wait(max(0.0, period - (time.monotonic() - started)))
