#!/usr/bin/env python3
# Copyright 2026 zero
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""ROS-independent helpers for Bangboo hardware metric collection."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


DM_AXES = ("yaw", "roll", "pitch")
EAR_AXES = ("left_roll", "left_pitch", "right_roll", "right_pitch")


def parse_key_value_status(text: str) -> dict[str, str]:
    """
    Parse the stable key=value portion of the ear status message.

    Fault descriptions may contain spaces. Tokens without '=' are deliberately
    ignored so they cannot corrupt the telemetry fields that precede them.
    """
    result: dict[str, str] = {}
    for token in text.split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        if key:
            result[key] = value
    return result


def finite_float(value: object) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


@dataclass
class RunningStats:
    count: int = 0
    total: float = 0.0
    total_abs: float = 0.0
    total_squares: float = 0.0
    minimum: float = math.inf
    maximum: float = -math.inf
    peak_abs: float = 0.0

    def add(self, value: float) -> None:
        if not math.isfinite(value):
            return
        self.count += 1
        self.total += value
        self.total_abs += abs(value)
        self.total_squares += value * value
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)
        self.peak_abs = max(self.peak_abs, abs(value))

    def summary(self) -> dict[str, float | int | None]:
        if self.count == 0:
            return {
                "count": 0,
                "mean": None,
                "mean_abs": None,
                "rms": None,
                "min": None,
                "max": None,
                "peak_abs": None,
            }
        return {
            "count": self.count,
            "mean": self.total / self.count,
            "mean_abs": self.total_abs / self.count,
            "rms": math.sqrt(self.total_squares / self.count),
            "min": self.minimum,
            "max": self.maximum,
            "peak_abs": self.peak_abs,
        }


def add_metrics(
    stats: dict[str, RunningStats], values: Iterable[tuple[str, float | None]]
) -> None:
    for name, value in values:
        if value is None or not math.isfinite(value):
            continue
        stats.setdefault(name, RunningStats()).add(value)
