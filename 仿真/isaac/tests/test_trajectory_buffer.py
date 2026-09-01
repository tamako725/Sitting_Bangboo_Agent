from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ISAAC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ISAAC_DIR))

from trajectory_buffer import TaskTrajectoryBuffer  # noqa: E402


def test_buffer_interpolates_between_timestamped_task_states() -> None:
    buffer = TaskTrajectoryBuffer(delay_seconds=0.025, max_extrapolation_seconds=0.03)
    buffer.push(1.0, {"axis": [0.0]}, {"axis": [1.0]}, {"axis": [0.0]})
    buffer.push(1.1, {"axis": [0.1]}, {"axis": [1.0]}, {"axis": [0.0]})

    midpoint = buffer.sample(1.075)
    np.testing.assert_allclose(midpoint["axis"], [0.05], atol=1.0e-12)


def test_buffer_extrapolation_is_bounded_when_packets_pause() -> None:
    buffer = TaskTrajectoryBuffer(delay_seconds=0.0, max_extrapolation_seconds=0.03)
    buffer.push(2.0, {"axis": [1.0]}, {"axis": [2.0]}, {"axis": [0.0]})

    delayed = buffer.sample(2.2)
    np.testing.assert_allclose(delayed["axis"], [1.06], atol=1.0e-12)


def test_clear_discards_samples_from_the_previous_control_mode() -> None:
    buffer = TaskTrajectoryBuffer(delay_seconds=0.025, max_extrapolation_seconds=0.03)
    buffer.push(1.0, {"axis": [1.0]}, {"axis": [0.0]}, {"axis": [0.0]})

    buffer.clear()

    assert buffer.sample(1.1) is None
