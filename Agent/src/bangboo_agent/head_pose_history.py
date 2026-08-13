from __future__ import annotations

from bisect import bisect_left
from collections import deque
import math


class ActualHeadPoseHistory:
    """Bounded Pi-monotonic history of measured pitch/roll/yaw joint poses."""

    def __init__(
        self,
        history_seconds: float = 5.0,
        max_interpolation_gap_seconds: float = 0.05,
    ) -> None:
        self.history_seconds = max(0.1, float(history_seconds))
        self.max_interpolation_gap_seconds = max(
            0.001, float(max_interpolation_gap_seconds)
        )
        self._samples: deque[tuple[float, float, float, float, int]] = deque()
        self.out_of_order_samples = 0

    def append(
        self,
        monotonic_at: float,
        pitch: float,
        roll: float,
        yaw: float,
        *,
        sequence: int = 0,
    ) -> bool:
        values = tuple(float(value) for value in (monotonic_at, pitch, roll, yaw))
        if not all(math.isfinite(value) for value in values):
            raise ValueError("actual head pose samples must be finite")
        timestamp, pitch_value, roll_value, yaw_value = values
        sample = (
            timestamp,
            pitch_value,
            roll_value,
            yaw_value,
            int(sequence),
        )
        if self._samples and timestamp < self._samples[-1][0]:
            self.out_of_order_samples += 1
            return False
        if self._samples and timestamp == self._samples[-1][0]:
            self._samples[-1] = sample
        else:
            self._samples.append(sample)
        cutoff = timestamp - self.history_seconds
        while len(self._samples) > 1 and self._samples[1][0] < cutoff:
            self._samples.popleft()
        return True

    def lookup(self, captured_at: float) -> dict:
        timestamp = float(captured_at)
        if not math.isfinite(timestamp):
            return {"status": "invalid_capture_timestamp", "pose": None}
        if not self._samples:
            return {"status": "actual_feedback_unavailable", "pose": None}
        samples = tuple(self._samples)
        timestamps = [sample[0] for sample in samples]
        index = bisect_left(timestamps, timestamp)
        if index < len(samples) and samples[index][0] == timestamp:
            sample = samples[index]
            return {
                "status": "exact_actual_feedback",
                "pose": sample[1:4],
                "before_monotonic_at": sample[0],
                "after_monotonic_at": sample[0],
                "interpolation_fraction": 0.0,
            }
        if index == 0 or index >= len(samples):
            return {
                "status": "actual_feedback_outside_history",
                "pose": None,
                "oldest_monotonic_at": samples[0][0],
                "latest_monotonic_at": samples[-1][0],
            }
        before = samples[index - 1]
        after = samples[index]
        gap = after[0] - before[0]
        if gap <= 0.0 or gap > self.max_interpolation_gap_seconds:
            return {
                "status": "actual_feedback_interpolation_gap",
                "pose": None,
                "before_monotonic_at": before[0],
                "after_monotonic_at": after[0],
                "gap_seconds": gap,
            }
        fraction = (timestamp - before[0]) / gap
        pose = tuple(
            before[axis] + fraction * (after[axis] - before[axis])
            for axis in (1, 2, 3)
        )
        return {
            "status": "interpolated_actual_feedback",
            "pose": pose,
            "before_monotonic_at": before[0],
            "after_monotonic_at": after[0],
            "interpolation_fraction": fraction,
            "gap_seconds": gap,
        }

    def snapshot(self, monotonic_now: float) -> dict:
        now = float(monotonic_now)
        latest = self._samples[-1] if self._samples else None
        return {
            "sample_count": len(self._samples),
            "history_seconds": self.history_seconds,
            "max_interpolation_gap_seconds": self.max_interpolation_gap_seconds,
            "latest_monotonic_at": latest[0] if latest is not None else None,
            "latest_age_seconds": (
                max(0.0, now - latest[0]) if latest is not None else None
            ),
            "latest_pitch_degrees": (
                math.degrees(latest[1]) if latest is not None else None
            ),
            "latest_roll_degrees": (
                math.degrees(latest[2]) if latest is not None else None
            ),
            "latest_yaw_degrees": (
                math.degrees(latest[3]) if latest is not None else None
            ),
            "latest_sequence": latest[4] if latest is not None else None,
            "out_of_order_samples": self.out_of_order_samples,
        }
