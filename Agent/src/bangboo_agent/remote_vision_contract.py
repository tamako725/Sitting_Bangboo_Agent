"""Protocol acceptance checks for the Raspberry Pi remote-vision receiver."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from http import HTTPStatus
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import uuid


@dataclass(frozen=True)
class CheckResult:
    name: str
    expected_status: int
    actual_status: int | None
    passed: bool
    detail: str = ""


def neutral_payload(session_id: str, sequence: int, source: str = "orin") -> dict:
    now = time.time()
    return {
        "source": source,
        "session_id": session_id,
        "sequence": sequence,
        "captured_at": now,
        "monotonic_at": time.monotonic(),
        "state": {
            "person_present": False,
            "primary_user_detected": False,
            "primary_user_track_id": "none",
            "face_emotion": "unknown",
            "eye_contact": False,
            "gesture": "none",
            "hand_gesture": "none",
            "hand_gesture_score": 0.0,
            "distance_trend": "unknown",
            "distance_level": "unknown",
            "confidence": 0.0,
            "target_horizontal": None,
            "face_target_screen": None,
            "identity": {"status": "unknown", "profile_revision": 0},
            "meta": {"status": "ok"},
        },
    }


def _request(
    endpoint: str,
    token: str,
    body: bytes,
    *,
    content_type: str = "application/json",
    timeout: float = 2.0,
) -> tuple[int | None, dict, str]:
    request = Request(
        endpoint,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": content_type,
        },
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
            status = int(response.status)
    except HTTPError as error:
        status = int(error.code)
        raw = error.read()
    except (URLError, TimeoutError, OSError) as error:
        return None, {}, f"{type(error).__name__}: {error}"
    try:
        value = json.loads(raw.decode("utf-8")) if raw else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        value = {}
    return status, value, ""


def _json(value: dict) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def run_contract(
    endpoint: str,
    token: str,
    *,
    timeout: float = 2.0,
    max_body_bytes: int = 262_144,
    source: str = "orin",
) -> list[CheckResult]:
    session_a = f"contract-a-{uuid.uuid4().hex}"
    session_b = f"contract-b-{uuid.uuid4().hex}"
    checks: list[tuple[str, int, str, bytes, str]] = [
        ("valid_payload", HTTPStatus.ACCEPTED, token,
         _json(neutral_payload(session_a, 1, source)), "application/json"),
        ("duplicate_sequence", HTTPStatus.CONFLICT, token,
         _json(neutral_payload(session_a, 1, source)), "application/json"),
        ("wrong_token", HTTPStatus.UNAUTHORIZED, token + "-wrong",
         _json(neutral_payload(session_a, 2, source)), "application/json"),
        ("malformed_json", HTTPStatus.BAD_REQUEST, token,
         b'{"source":', "application/json"),
        ("wrong_content_type", HTTPStatus.UNSUPPORTED_MEDIA_TYPE, token,
         _json(neutral_payload(session_a, 2, source)), "text/plain"),
        ("invalid_schema", HTTPStatus.BAD_REQUEST, token,
         _json({"source": source, "sequence": -1}),
         "application/json"),
        ("oversized_body", HTTPStatus.REQUEST_ENTITY_TOO_LARGE, token,
         b"{" + b" " * max_body_bytes + b"}", "application/json"),
        ("new_session", HTTPStatus.ACCEPTED, token,
         _json(neutral_payload(session_b, 1, source)), "application/json"),
        ("retired_session_replay", HTTPStatus.CONFLICT, token,
         _json(neutral_payload(session_a, 2, source)), "application/json"),
    ]
    results = []
    for name, expected, request_token, body, content_type in checks:
        status, response, error = _request(
            endpoint, request_token, body, content_type=content_type, timeout=timeout
        )
        detail = error
        if not detail and response:
            detail = json.dumps(response, ensure_ascii=False, separators=(",", ":"))
        results.append(CheckResult(
            name=name,
            expected_status=int(expected),
            actual_status=status,
            passed=status == int(expected),
            detail=detail,
        ))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate the Raspberry Pi remote-vision receiver contract"
    )
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:18765/api/v1/perception/vision",
    )
    parser.add_argument("--token-env", default="BANGBOO_VISION_TOKEN")
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--max-body-bytes", type=int, default=262_144)
    parser.add_argument("--source", default="orin")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    if not args.endpoint.startswith(("http://", "https://")):
        parser.error("--endpoint must use http:// or https://")
    token = os.environ.get(args.token_env, "")
    if not token:
        parser.error(f"token environment variable is not set: {args.token_env}")
    results = run_contract(
        args.endpoint,
        token,
        timeout=max(0.1, args.timeout),
        max_body_bytes=max(1024, args.max_body_bytes),
        source=args.source,
    )
    if args.as_json:
        print(json.dumps([asdict(result) for result in results], ensure_ascii=False))
    else:
        for result in results:
            actual = "network-error" if result.actual_status is None else result.actual_status
            marker = "PASS" if result.passed else "FAIL"
            print(
                f"[{marker}] {result.name}: expected={result.expected_status} "
                f"actual={actual} {result.detail}"
            )
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
