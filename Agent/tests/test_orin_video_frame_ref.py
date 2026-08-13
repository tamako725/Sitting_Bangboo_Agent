from __future__ import annotations

from fractions import Fraction
import importlib.util
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).parents[1] / "tools" / "orin_video_frame_ref.py"
SPEC = importlib.util.spec_from_file_location("orin_video_frame_ref", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FakeProgram:
    metadata = {"service_name": "pi-camera-test-session"}


class FakeContainer:
    programs = [FakeProgram()]


class FakeFrame:
    pts = 9000
    time_base = Fraction(1, 90000)


def test_pyav_helpers_preserve_session_and_convert_pts_to_source_frame_id():
    session_id = MODULE.stream_session_id(FakeContainer())
    assert MODULE.frame_reference(FakeFrame(), session_id) == {
        "stream_session_id": "pi-camera-test-session",
        "frame_id": 2,
        "video_pts": 9000,
        "video_time_base_num": 1,
        "video_time_base_den": 90000,
    }


def test_pyav_helper_rejects_unaligned_or_missing_pts():
    class Unaligned:
        pts = 1000
        time_base = Fraction(1, 90000)

    with pytest.raises(ValueError, match="not aligned"):
        MODULE.frame_reference(Unaligned(), "pi-camera-test")
