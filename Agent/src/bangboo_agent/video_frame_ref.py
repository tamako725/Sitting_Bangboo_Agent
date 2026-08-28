from __future__ import annotations

from typing import Mapping


MPEG_TS_CLOCK_HZ = 90_000
VIDEO_FPS = 20
VIDEO_PTS_STEP = MPEG_TS_CLOCK_HZ // VIDEO_FPS
ROS_FRAME_REF_PREFIX = "bangboo-frame-v1|"


def normalize_frame_ref(value) -> dict | None:
    if not isinstance(value, Mapping):
        return None
    try:
        stream_session_id = str(value["stream_session_id"])
        frame_id = int(value["frame_id"])
        video_pts = int(value["video_pts"])
        time_base_num = int(value["video_time_base_num"])
        time_base_den = int(value["video_time_base_den"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if (
        not stream_session_id
        or len(stream_session_id) > 128
        or "|" in stream_session_id
        or frame_id < 0
        or video_pts < 0
        or time_base_num <= 0
        or time_base_den <= 0
    ):
        return None
    return {
        "stream_session_id": stream_session_id,
        "frame_id": frame_id,
        "video_pts": video_pts,
        "video_time_base_num": time_base_num,
        "video_time_base_den": time_base_den,
    }


def frame_ref_from_mux_stats(
    stream_session_id: str | None,
    pts: int,
    time_base_num: int,
    time_base_den: int,
) -> dict | None:
    if not stream_session_id or time_base_num <= 0 or time_base_den <= 0:
        return None
    scaled_numerator = int(pts) * int(time_base_num) * MPEG_TS_CLOCK_HZ
    if scaled_numerator < 0 or scaled_numerator % int(time_base_den):
        return None
    video_pts = scaled_numerator // int(time_base_den)
    if video_pts % VIDEO_PTS_STEP:
        return None
    return normalize_frame_ref({
        "stream_session_id": stream_session_id,
        "frame_id": video_pts // VIDEO_PTS_STEP,
        "video_pts": video_pts,
        "video_time_base_num": 1,
        "video_time_base_den": MPEG_TS_CLOCK_HZ,
    })


def encode_frame_ref_header(frame_ref, fallback: str) -> str:
    value = normalize_frame_ref(frame_ref)
    if value is None:
        return fallback
    return ROS_FRAME_REF_PREFIX + "|".join(str(value[name]) for name in (
        "stream_session_id",
        "frame_id",
        "video_pts",
        "video_time_base_num",
        "video_time_base_den",
    ))


def decode_frame_ref_header(value: str) -> dict | None:
    if not isinstance(value, str) or not value.startswith(ROS_FRAME_REF_PREFIX):
        return None
    fields = value[len(ROS_FRAME_REF_PREFIX):].split("|")
    if len(fields) != 5:
        return None
    return normalize_frame_ref({
        "stream_session_id": fields[0],
        "frame_id": fields[1],
        "video_pts": fields[2],
        "video_time_base_num": fields[3],
        "video_time_base_den": fields[4],
    })
