"""Timestamped task-space interpolation independent of the Isaac runtime."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class TaskSample:
    timestamp: float
    positions: dict[str, np.ndarray]
    velocities: dict[str, np.ndarray]
    accelerations: dict[str, np.ndarray]


class TaskTrajectoryBuffer:
    def __init__(self, delay_seconds: float, max_extrapolation_seconds: float):
        self.delay_seconds = max(0.0, float(delay_seconds))
        self.max_extrapolation_seconds = max(0.0, float(max_extrapolation_seconds))
        self.samples: deque[TaskSample] = deque(maxlen=8)

    @staticmethod
    def _arrays(values: Mapping[str, Sequence[float]]) -> dict[str, np.ndarray]:
        result = {name: np.asarray(items, dtype=float).copy() for name, items in values.items()}
        if not result or not all(items.ndim == 1 and np.all(np.isfinite(items)) for items in result.values()):
            raise ValueError("task trajectory values must be finite vectors")
        return result

    def push(self, timestamp, positions, velocities, accelerations) -> None:
        sample = TaskSample(
            float(timestamp),
            self._arrays(positions),
            self._arrays(velocities),
            self._arrays(accelerations),
        )
        if self.samples and sample.timestamp <= self.samples[-1].timestamp:
            return
        if not (
            sample.positions.keys() == sample.velocities.keys() == sample.accelerations.keys()
            and all(
                sample.positions[name].shape == sample.velocities[name].shape
                == sample.accelerations[name].shape
                for name in sample.positions
            )
        ):
            raise ValueError("task trajectory position/velocity/acceleration shapes differ")
        self.samples.append(sample)

    def clear(self) -> None:
        self.samples.clear()

    def sample(self, now: float) -> dict[str, np.ndarray] | None:
        if not self.samples:
            return None
        target = float(now) - self.delay_seconds
        while len(self.samples) > 2 and self.samples[1].timestamp <= target:
            self.samples.popleft()
        if target <= self.samples[0].timestamp:
            return {name: values.copy() for name, values in self.samples[0].positions.items()}
        if len(self.samples) == 1:
            return self._extrapolate(self.samples[0], target)
        left, right = self.samples[0], self.samples[1]
        if target >= right.timestamp:
            return self._extrapolate(right, target)
        duration = right.timestamp - left.timestamp
        ratio = (target - left.timestamp) / duration
        h00 = 2.0 * ratio**3 - 3.0 * ratio**2 + 1.0
        h10 = ratio**3 - 2.0 * ratio**2 + ratio
        h01 = -2.0 * ratio**3 + 3.0 * ratio**2
        h11 = ratio**3 - ratio**2
        return {
            name: (
                h00 * left.positions[name]
                + h10 * duration * left.velocities[name]
                + h01 * right.positions[name]
                + h11 * duration * right.velocities[name]
            )
            for name in left.positions
        }

    def _extrapolate(self, sample: TaskSample, target: float) -> dict[str, np.ndarray]:
        delta = min(
            self.max_extrapolation_seconds,
            max(0.0, float(target) - sample.timestamp),
        )
        return {
            name: (
                sample.positions[name]
                + sample.velocities[name] * delta
                + 0.5 * sample.accelerations[name] * delta * delta
            )
            for name in sample.positions
        }
