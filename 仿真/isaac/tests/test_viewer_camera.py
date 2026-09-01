from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ISAAC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ISAAC_DIR))

from viewer_camera import default_front_camera_view  # noqa: E402


def test_default_viewer_camera_is_centered_on_robot_front() -> None:
    eye, target = default_front_camera_view()

    np.testing.assert_allclose(eye, (0.62, 0.0, 0.24), atol=1.0e-12)
    np.testing.assert_allclose(target, (0.0, 0.0, 0.10), atol=1.0e-12)
    assert eye[0] > target[0]
    assert eye[1] == target[1] == 0.0

    look_direction = np.asarray(target) - np.asarray(eye)
    assert look_direction[0] < 0.0
    assert abs(look_direction[1]) < 1.0e-12
