#!/usr/bin/env python3
"""Private web-test server backed by the production ExperienceEngine."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from bangboo_agent.experience import ExperienceEngine, OpenAICompatibleSelector  # noqa: E402
from bangboo_agent.config import load_config  # noqa: E402


class TestState:
    def __init__(self, engine: ExperienceEngine):
        self.engine = engine
        self.lock = threading.Lock()
        self.sequence = 0
        self.latest: dict = {"status": "ready", "result": None}

    def simulate(self, payload: dict) -> dict:
        with self.lock:
            self.sequence += 1
            snapshot = payload.get("snapshot")
            if snapshot is None:
                snapshot = self._snapshot_from_controls(payload.get("controls") or {})
            result = self.engine.update(
                snapshot, commit=bool(payload.get("commit", False))
            )
            self.latest = {"status": "ready", "sequence": self.sequence, "result": result}
            return self.latest

    def _snapshot_from_controls(self, controls: dict) -> dict:
        touch_active = bool(controls.get("touch_active", False))
        return {
            "sequence": self.sequence,
            "captured_at": time.time(),
            "monotonic_at": time.monotonic(),
            "lines": {
                "B": {"stale": False, "data": {
                    "primary_user_detected": bool(controls.get("face_present", False)),
                    "eye_contact": bool(controls.get("eye_contact", False)),
                    "hand_gesture": str(controls.get("gesture", "none")),
                    "track_id": "web-test-visitor",
                }},
                "C": {"stale": False, "data": {"state": {
                    "speech_detected": bool(controls.get("speech_detected", False)),
                    "asr_text": str(controls.get("asr_text", "")),
                    "asr_is_final": bool(controls.get("asr_is_final", False)),
                    "semantic_intent": str(controls.get("intent", "unknown")),
                    "semantic_intent_confidence": float(controls.get("confidence", 0.0)),
                    "keyword": str(controls.get("keyword", "none")),
                    "abuse_level": int(controls.get("abuse_level", 0)),
                }, "event_counters": {}}},
                "D": {"stale": False, "data": {
                    "touch_state": {
                        "touch_detected": touch_active,
                        "touch_area": str(controls.get("touch_area", "none")),
                        "force": float(controls.get("touch_force", 0.0)),
                        "rough": bool(controls.get("rough_touch", False)),
                    },
                    "safety_state": {
                        "emergency_stop": bool(controls.get("emergency_stop", False)),
                    },
                }},
            },
        }


class Handler(BaseHTTPRequestHandler):
    server_version = "BangbooAgentTest/1"

    def log_message(self, format: str, *args) -> None:
        return

    def _reply(self, status: int, value: dict) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "http://127.0.0.1:8766")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "http://127.0.0.1:8766")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path == "/healthz":
            self._reply(HTTPStatus.OK, {"ok": True, "service": "bangboo-agent-test"})
        elif self.path == "/api/v1/test/state":
            self._reply(HTTPStatus.OK, self.server.state.latest)
        else:
            self._reply(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def do_POST(self) -> None:
        if self.path != "/api/v1/test/simulate":
            self._reply(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 262144:
                raise ValueError("invalid_content_length")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("payload_must_be_an_object")
            self._reply(HTTPStatus.OK, self.server.state.simulate(payload))
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
            self._reply(HTTPStatus.BAD_REQUEST, {"error": str(error)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--llm-endpoint", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--llm-model", default="qwen3-vl-4b-instruct")
    parser.add_argument("--llm-timeout", type=float, default=8.0)
    args = parser.parse_args()
    selector = (
        OpenAICompatibleSelector(args.llm_endpoint, args.llm_model, args.llm_timeout)
        if args.llm else None
    )
    config = load_config(ROOT / "config" / "agent.toml")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.state = TestState(ExperienceEngine(selector, config["character"]["profile"]))
    print(f"[agent-test] http://{args.host}:{args.port} llm={args.llm}", flush=True)
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    from bangboo_agent.web_server import main as web_main

    raise SystemExit(web_main(ROOT))
