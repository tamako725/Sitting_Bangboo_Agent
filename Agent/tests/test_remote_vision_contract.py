from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import threading

from bangboo_agent.remote_vision_contract import run_contract


def _receiver(token: str, max_body_bytes: int = 4096):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            return

        def reply(self, status, value):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length > max_body_bytes:
                self.rfile.read(length)
                self.reply(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "body_too_large"})
                return
            body = self.rfile.read(length)
            if self.headers.get_content_type() != "application/json":
                self.reply(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "content_type"})
                return
            supplied = self.headers.get("Authorization", "").removeprefix("Bearer ")
            if not hmac.compare_digest(supplied, token):
                self.reply(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                return
            try:
                payload = json.loads(body)
            except json.JSONDecodeError:
                self.reply(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
                return
            required = {"source", "session_id", "sequence", "captured_at",
                        "monotonic_at", "state"}
            if (not isinstance(payload, dict) or not required <= payload.keys()
                    or not isinstance(payload["sequence"], int)
                    or payload["sequence"] < 1):
                self.reply(HTTPStatus.BAD_REQUEST, {"error": "invalid_schema"})
                return
            session = payload["session_id"]
            if session in self.server.retired:
                self.reply(HTTPStatus.CONFLICT, {
                    "error": "retired_session", "last_sequence":
                    self.server.sequences.get(session, payload["sequence"]),
                })
                return
            if self.server.active is not None and session != self.server.active:
                self.server.retired.add(self.server.active)
            previous = self.server.sequences.get(session, -1)
            if payload["sequence"] <= previous:
                self.reply(HTTPStatus.CONFLICT, {
                    "error": "stale_or_duplicate_sequence", "last_sequence": previous,
                })
                return
            self.server.active = session
            self.server.sequences[session] = payload["sequence"]
            self.reply(HTTPStatus.ACCEPTED, {
                "ok": True, "session_id": session, "sequence": payload["sequence"],
            })

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.active = None
    server.retired = set()
    server.sequences = {}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_contract_cli_checks_receiver_security_and_ordering():
    token = "contract-secret"
    server, thread = _receiver(token)
    try:
        results = run_contract(
            f"http://127.0.0.1:{server.server_port}/api/v1/perception/vision",
            token,
            timeout=1.0,
            max_body_bytes=4096,
        )
        assert len(results) == 9
        assert all(result.passed for result in results), results
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=1.0)
