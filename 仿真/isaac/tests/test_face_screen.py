from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import math
from pathlib import Path
import sys
import threading
import time

import numpy as np
from PIL import Image


ISAAC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ISAAC_DIR))

from face_screen import (  # noqa: E402
    ExpressionTextureStream,
    SCREEN_HEIGHT_M,
    SCREEN_MOUNT_CENTER_NEUTRAL_M,
    SCREEN_WIDTH_M,
    neutral_screen_pose_in_yaw_body,
)
from yaw_mesh_alignment import dominant_face_normal, rotation_between  # noqa: E402


ROOT = Path(__file__).resolve().parents[3]
YAW_MESH = ROOT / "complete_robot_usd_mjcf_portable/assets/visual_meshes/neck yaw.STL"


def test_screen_dimensions_match_the_serial_web_simulator() -> None:
    assert SCREEN_WIDTH_M == 0.148
    assert math.isclose(SCREEN_HEIGHT_M, 0.148 * 262 / 640, abs_tol=1.0e-12)


def test_screen_mount_reproduces_reference_pose_at_calibrated_yaw_zero() -> None:
    face_normal = dominant_face_normal(YAW_MESH)
    body_zero_rotation = rotation_between(face_normal, np.asarray((0.0, 0.0, 1.0)))
    translation, local_rotation = neutral_screen_pose_in_yaw_body(face_normal)

    world_center = body_zero_rotation @ translation
    world_rotation = body_zero_rotation @ local_rotation
    expected_center = np.asarray((0.112, 0.0, 0.005))
    expected_width = np.asarray((0.0, -1.0, 0.0))
    expected_normal = np.asarray((math.cos(math.radians(20.0)), 0.0, math.sin(math.radians(20.0))))
    expected_up = np.asarray((-math.sin(math.radians(20.0)), 0.0, math.cos(math.radians(20.0))))

    np.testing.assert_allclose(SCREEN_MOUNT_CENTER_NEUTRAL_M, expected_center, atol=1.0e-10)
    np.testing.assert_allclose(world_center, expected_center, atol=1.0e-10)
    np.testing.assert_allclose(world_rotation[:, 0], expected_width, atol=1.0e-10)
    np.testing.assert_allclose(world_rotation[:, 1], expected_normal, atol=1.0e-10)
    np.testing.assert_allclose(world_rotation[:, 2], expected_up, atol=1.0e-10)
    np.testing.assert_allclose(local_rotation.T @ local_rotation, np.eye(3), atol=1.0e-10)
    assert np.linalg.det(local_rotation) > 0.999999


def test_expression_stream_accepts_first_frame_after_server_sequence_restart() -> None:
    def png(red: int) -> bytes:
        buffer = BytesIO()
        Image.new("RGBA", (640, 262), (red, 0, 0, 255)).save(buffer, format="PNG")
        return buffer.getvalue()

    state = {"sequence": 100, "payload": png(10)}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:
            return

        def do_GET(self) -> None:
            payload = state["payload"]
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("ETag", f'"{state["sequence"]}"')
            self.send_header("X-Bangboo-Expression-Sequence", str(state["sequence"]))
            self.end_headers()
            self.wfile.write(payload)

    class Provider:
        def __init__(self) -> None:
            self.uploads: list[tuple[list[int], list[int]]] = []

        def set_bytes_data(self, data: list[int], size: list[int]) -> None:
            self.uploads.append((data, size))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    provider = Provider()
    stream = ExpressionTextureStream(
        f"http://127.0.0.1:{server.server_port}", provider, rate_hz=100.0
    )

    def wait_until_applied(sequence: int) -> bool:
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            stream.update()
            if stream.applied_sequence == sequence:
                return True
            time.sleep(0.005)
        return False

    try:
        assert wait_until_applied(100)
        state.update(sequence=1, payload=png(200))
        assert wait_until_applied(1)
        assert provider.uploads[-1][1] == [640, 262]
        assert provider.uploads[-1][0][:4] == [200, 0, 0, 255]
    finally:
        stream.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=1.0)
