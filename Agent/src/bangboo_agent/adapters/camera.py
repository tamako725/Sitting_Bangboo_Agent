from __future__ import annotations

import math
import os
from pathlib import Path
import pickle
import queue
import struct
import subprocess
import sys
import threading
import time
import uuid

from .remote_vision_sender import RemoteVisionSender
from collections import deque

from ..face_reid import AsyncFaceReidentifier
from ..ipc import drain_latest, put_latest
from ..video_frame_ref import decode_frame_ref_header


class CameraFrameError(RuntimeError):
    """A recoverable camera-source failure that must not reload ML models."""


class FaceRecognitionTrigger:
    """Gate SFace work on meaningful primary-face appearance events."""

    def __init__(self, face_loss_seconds: float = 0.5, retry_seconds: float = 1.0):
        self.face_loss_seconds = max(0.0, float(face_loss_seconds))
        self.retry_seconds = max(0.1, float(retry_seconds))
        self.identity_version: int | None = None
        self.last_face_seen_at: float | None = None
        self.last_attempt_at = float("-inf")
        self.armed = True

    def should_attempt(
        self, *, face_visible: bool, identity_version: int, monotonic_at: float
    ) -> bool:
        now = float(monotonic_at)
        if identity_version != self.identity_version:
            self.identity_version = identity_version
            self.last_face_seen_at = None
            self.last_attempt_at = float("-inf")
            self.armed = True

        if not face_visible:
            if (
                self.last_face_seen_at is not None
                and now - self.last_face_seen_at >= self.face_loss_seconds
            ):
                self.last_face_seen_at = None
                self.last_attempt_at = float("-inf")
                self.armed = True
            return False

        self.last_face_seen_at = now
        if not self.armed or now - self.last_attempt_at < self.retry_seconds:
            return False
        self.last_attempt_at = now
        return True

    def record_result(self, succeeded: bool) -> None:
        if succeeded:
            self.armed = False


class VisionPerformance:
    """Thread-safe rolling rates, latency samples and component error counters."""

    def __init__(self, window_seconds: float = 3.0):
        self.window_seconds = max(1.0, float(window_seconds))
        self.lock = threading.Lock()
        self.events = {name: deque() for name in ("capture", "inference", "preview", "yolo")}
        self.latencies: dict[str, float] = {}
        self.counters: dict[str, int] = {
            "dropped_capture_frames": 0,
            "dropped_inference_frames": 0,
            "single_frame_errors": 0,
            "camera_timeouts": 0,
            "camera_restarts": 0,
            "camera_reconnect_attempts": 0,
            "camera_reconnect_failures": 0,
            "model_loads": 0,
            "model_reloads": 0,
            "yolo_restarts": 0,
        }
        self.last_capture_sequence = 0
        self.last_capture_event_sequence = 0
        self.last_error: str | None = None

    def event(self, name: str, now: float | None = None, sequence: int | None = None) -> None:
        now = time.monotonic() if now is None else float(now)
        with self.lock:
            if name == "capture" and sequence is not None:
                if sequence == self.last_capture_event_sequence:
                    return
                if self.last_capture_sequence and sequence > self.last_capture_sequence + 1:
                    self.counters["dropped_capture_frames"] += sequence - self.last_capture_sequence - 1
                self.last_capture_sequence = sequence
                self.last_capture_event_sequence = sequence
            values = self.events[name]
            values.append(now)
            self._trim(values, now)

    def latency(self, name: str, seconds: float) -> None:
        milliseconds = max(0.0, float(seconds) * 1000.0)
        with self.lock:
            previous = self.latencies.get(name)
            self.latencies[name] = milliseconds if previous is None else previous * 0.8 + milliseconds * 0.2

    def increment(self, name: str, error: Exception | str | None = None) -> None:
        with self.lock:
            self.counters[name] = self.counters.get(name, 0) + 1
            if error is not None:
                self.last_error = str(error)

    def set_counter(self, name: str, value: int) -> None:
        with self.lock:
            self.counters[name] = max(0, int(value))

    def _trim(self, values, now: float) -> None:
        while values and now - values[0] > self.window_seconds:
            values.popleft()

    def snapshot(self, *, source_monotonic: float | None = None) -> dict:
        now = time.monotonic()
        with self.lock:
            rates = {}
            for name, values in self.events.items():
                self._trim(values, now)
                span = values[-1] - values[0] if len(values) > 1 else 0.0
                rates[f"{name}_fps"] = round((len(values) - 1) / span, 2) if span > 0 else 0.0
            result = {
                **rates,
                **{f"{name}_ms": round(value, 2) for name, value in self.latencies.items()},
                **self.counters,
                "last_error": self.last_error,
            }
        result["frame_age_ms"] = (
            round(max(0.0, now - source_monotonic) * 1000.0, 2)
            if source_monotonic is not None else None
        )
        return result


def _identity_state(
    status: str = "disabled",
    *,
    session_id: str | None = None,
    stale: bool = False,
) -> dict:
    return {
        "status": status,
        "display_label": None,
        "friendliness": {"score": 3.0, "tier": "清晰信号"},
        "familiarity": {"coefficient": 1.0, "tier": "访客权限"},
        "enrollment": "disabled" if status == "disabled" else "no_primary",
        "profile_revision": 0,
        "session_id": session_id,
        "stale": stale,
    }


def _stamp(state: dict, status: str = "ok", error: str | None = None) -> dict:
    state["meta"] = {
        "line": "B", "status": status, "error": error,
        "captured_at": time.time(), "monotonic_at": time.monotonic(),
        "recognizer": "legacy_full",
    }
    return state


def neutral_state(
    status: str = "disabled",
    error: str | None = None,
    *,
    identity_status: str = "disabled",
) -> dict:
    return _stamp({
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
        "identity": _identity_state(identity_status),
    }, status, error)


def face_target_screen(
    face_bbox,
    frame_width: int,
    frame_height: int,
    horizontal_fov_degrees: float,
) -> dict:
    """Convert a face-box centre into normalized screen offsets and ray angles.

    The image has already passed through the configured rotation and mirror.
    Horizontal output is intentionally reversed for robot face-following:
    screen-right produces negative X/azimuth and screen-left produces positive
    X/azimuth. Positive Y/elevation still means screen-up. Square pixels are
    assumed when deriving vertical FOV.
    """
    width = float(frame_width)
    height = float(frame_height)
    horizontal_fov = float(horizontal_fov_degrees)
    if width <= 0.0 or height <= 0.0:
        raise ValueError("camera frame dimensions must be positive")
    if not math.isfinite(horizontal_fov) or not 0.0 < horizontal_fov < 180.0:
        raise ValueError("camera.horizontal_fov_degrees must be between 0 and 180")
    if not isinstance(face_bbox, (tuple, list)) or len(face_bbox) != 4:
        raise ValueError("face_bbox must contain x1, y1, x2, y2")
    x1, y1, x2, y2 = (float(value) for value in face_bbox)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("face_bbox values must be finite")

    center_x = (x1 + x2) * 0.5
    center_y = (y1 + y2) * 0.5
    focal_pixels = width * 0.5 / math.tan(math.radians(horizontal_fov) * 0.5)
    vertical_fov = math.degrees(2.0 * math.atan(height * 0.5 / focal_pixels))
    azimuth = -math.degrees(math.atan((center_x - width * 0.5) / focal_pixels))
    elevation = math.degrees(math.atan((height * 0.5 - center_y) / focal_pixels))
    return {
        "x_normalized": round((0.5 - center_x / width) * 2.0, 4),
        "y_normalized": round((0.5 - center_y / height) * 2.0, 4),
        "azimuth_degrees": round(azimuth, 4),
        "elevation_degrees": round(elevation, 4),
        "horizontal_fov_degrees": round(horizontal_fov, 4),
        "vertical_fov_degrees": round(vertical_fov, 4),
    }


def _device_candidates(value) -> list[int | str]:
    if value != "auto":
        try:
            return [int(value)]
        except (TypeError, ValueError):
            return [str(value)]
    indices = []
    for path in sorted(Path("/dev").glob("video*")):
        suffix = path.name.removeprefix("video")
        if suffix.isdigit():
            indices.append(int(suffix))
    return indices or [0, 1, 2, 3]


class YoloInferenceWorker:
    """Latest-only single-slot asynchronous YOLO subprocess.

    The subprocess can have one request in flight and this queue can hold one
    request waiting behind it.  When inference falls behind, replacing that
    waiting request is essential: rejecting the new request would preserve the
    oldest frame and turn a depth-one queue into a source of visible latency.
    """

    def __init__(
        self, model_name: str, confidence: float, inference_imgsz: int, cpu_threads: int = 2
    ):
        worker_path = Path(__file__).with_name("yolo_process_worker.py")
        self._process = subprocess.Popen(
            [
                sys.executable,
                str(worker_path),
                model_name,
                str(confidence),
                str(inference_imgsz),
                str(max(1, int(cpu_threads))),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            start_new_session=True,
        )
        self._requests: queue.Queue = queue.Queue(maxsize=1)
        self._latest_persons: list[dict] = []
        self._result_sequence = 0
        self._latest_latency_seconds = 0.0
        self._io_error: Exception | None = None
        self._io_thread = threading.Thread(
            target=self._run_io, name="bangboo-yolo-io", daemon=True
        )
        self._io_thread.start()

    def submit(self, frame) -> bool:
        if self._io_error is not None:
            raise RuntimeError(f"YOLO worker failed: {self._io_error}")
        if self._process.poll() is not None:
            raise RuntimeError(f"YOLO worker exited with code {self._process.returncode}")
        request = (frame.copy(), time.monotonic())
        try:
            self._requests.put_nowait(request)
            return True
        except queue.Full:
            pass
        try:
            self._requests.get_nowait()
        except queue.Empty:
            # The I/O thread took the previous request between put() failing
            # and get().  The slot is empty now, so the newest request can
            # still be submitted below.
            pass
        try:
            self._requests.put_nowait(request)
        except queue.Full:
            return False
        # False means an older pending inference was dropped.  The caller uses
        # this to expose dropped_inference_frames in performance diagnostics.
        return False

    def latest_persons(self) -> list[dict]:
        return self._latest_persons

    def latest_metrics(self) -> tuple[int, float]:
        return self._result_sequence, self._latest_latency_seconds

    @staticmethod
    def _read_exact(stream, size: int) -> bytes | None:
        data = bytearray()
        while len(data) < size:
            chunk = stream.read(size - len(data))
            if not chunk:
                return None
            data.extend(chunk)
        return bytes(data)

    def _run_io(self) -> None:
        try:
            while True:
                request = self._requests.get()
                if request is None:
                    return
                frame, submitted_at = request
                payload = pickle.dumps(frame, protocol=pickle.HIGHEST_PROTOCOL)
                assert self._process.stdin is not None
                assert self._process.stdout is not None
                self._process.stdin.write(struct.pack("!I", len(payload)))
                self._process.stdin.write(payload)
                self._process.stdin.flush()
                header = self._read_exact(self._process.stdout, 4)
                if header is None:
                    raise RuntimeError("worker closed its response pipe")
                (size,) = struct.unpack("!I", header)
                response = self._read_exact(self._process.stdout, size)
                if response is None:
                    raise RuntimeError("worker response ended early")
                self._latest_persons = pickle.loads(response)
                self._latest_latency_seconds = time.monotonic() - submitted_at
                self._result_sequence += 1
        except (BrokenPipeError, EOFError, OSError, pickle.PickleError, RuntimeError) as error:
            self._io_error = error

    def close(self) -> None:
        process = self._process
        if process is None:
            return
        # Replace any pending latest-only request with the stop sentinel.  A
        # full queue previously prevented the sentinel from being delivered,
        # forcing the supervisor to kill the process during CUDA teardown.
        try:
            while True:
                self._requests.get_nowait()
        except queue.Empty:
            pass
        try:
            self._requests.put_nowait(None)
        except queue.Full:
            pass
        self._io_thread.join(timeout=3.0)
        if process.poll() is None:
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            try:
                process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                process.terminate()
        if process.poll() is None:
            process.terminate()
        self._process = None


class RosImageCapture:
    """VideoCapture-compatible reader for a ROS 2 sensor_msgs/Image topic."""

    def __init__(self, topic: str, timeout_seconds: float = 3.0):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import (
            DurabilityPolicy,
            HistoryPolicy,
            QoSProfile,
            ReliabilityPolicy,
        )
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import Image

        self.rclpy = rclpy
        self.timeout_seconds = max(0.1, float(timeout_seconds))
        self.condition = threading.Condition()
        self.frame = None
        self.frame_sequence = 0
        self.frame_received_at = None
        self.frame_received_monotonic = None
        self.frame_ref = None
        self.last_read_sequence = 0
        self.last_read_frame_ref = None
        self.closed = False
        # Use a private context.  The camera worker is intentionally allowed to
        # tear down and recreate this adapter after a stream timeout; Jazzy's
        # default global context cannot be initialized again after shutdown.
        self.context = Context()
        rclpy.init(
            args=None,
            context=self.context,
            signal_handler_options=SignalHandlerOptions.NO,
        )
        self.node = Node("bangboo_agent_camera_input", context=self.context)
        # DDS must also be a one-frame mailbox.  The sensor-data default keeps
        # several samples on some ROS distributions, which lets callbacks
        # replay old images after a short CPU/GPU scheduling pause.
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.subscription = self.node.create_subscription(
            Image, topic, self._on_image, qos
        )
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(
            target=self.executor.spin, name="ros-camera-input", daemon=True
        )
        self.thread.start()

    def _on_image(self, message) -> None:
        import numpy as np

        encoding = message.encoding.lower()
        channels = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4,
                    "mono8": 1, "8uc1": 1}.get(encoding)
        if channels is None:
            return
        height, width, step = int(message.height), int(message.width), int(message.step)
        raw = np.frombuffer(message.data, dtype=np.uint8)
        if raw.size < step * height:
            return
        pixels = raw[:step * height].reshape(height, step)[:, :width * channels]
        frame = (pixels.reshape(height, width) if channels == 1
                 else pixels.reshape(height, width, channels))
        if encoding == "rgb8":
            frame = frame[:, :, ::-1]
        elif encoding == "rgba8":
            frame = frame[:, :, [2, 1, 0, 3]]
        frame_ref = decode_frame_ref_header(message.header.frame_id)
        with self.condition:
            self.frame = frame.copy()
            self.frame_sequence += 1
            self.frame_received_at = time.time()
            self.frame_received_monotonic = time.monotonic()
            self.frame_ref = frame_ref
            self.condition.notify_all()

    def isOpened(self) -> bool:
        return not self.closed

    def read(self):
        deadline = time.monotonic() + self.timeout_seconds
        with self.condition:
            while self.frame_sequence <= self.last_read_sequence and not self.closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False, None
                self.condition.wait(remaining)
            if self.frame is None:
                return False, None
            self.last_read_sequence = self.frame_sequence
            frame_ref = getattr(self, "frame_ref", None)
            self.last_read_frame_ref = (
                dict(frame_ref) if frame_ref is not None else None
            )
            return True, self.frame.copy()

    def snapshot_latest(self):
        with self.condition:
            if self.frame is None:
                return None
            return (
                self.frame.copy(),
                self.frame_sequence,
                self.frame_received_at,
                self.frame_received_monotonic,
            )

    def release(self) -> None:
        if self.closed:
            return
        self.closed = True
        with self.condition:
            self.condition.notify_all()
        self.executor.shutdown(timeout_sec=1.0)
        self.thread.join(timeout=1.0)
        self.executor.remove_node(self.node)
        self.node.destroy_node()
        self.rclpy.shutdown(context=self.context)


class OpenCVCameraAdapter:
    """Current camera acquisition wrapped around the original full B-line recognizer."""

    def __init__(
        self,
        config: dict,
        profile_config: dict,
        identity_queue,
        profile_result_queue,
    ):
        from .. import legacy_vision as legacy

        self.legacy = legacy
        self.cv2 = legacy.cv2
        self.cv2.setNumThreads(max(1, int(config.get("opencv_threads", 1))))
        self.performance = VisionPerformance(config.get("performance_window_seconds", 3.0))
        self.preview_lock = threading.Lock()
        self.latest_frame = None
        self.latest_frame_sequence = 0
        self.latest_frame_captured_at = None
        self.latest_frame_monotonic = None
        self.last_preview_sequence = 0
        self.overlay_persons: list[dict] = []
        self.overlay_primary = None
        self.overlay_face_bbox = None
        self.overlay_state = neutral_state(
            identity_status="pending" if profile_config.get("enabled", False) else "disabled"
        )
        self.overlay_updated_monotonic = 0.0
        self.local_frame_sequence = 0
        self.last_yolo_submit_at = float("-inf")
        self.last_yolo_result_sequence = 0
        self.yolo_interval = 1.0 / max(0.1, float(config.get("yolo_fps", 8.0)))
        self.candidate_scout_interval = 1.0 / max(
            0.1, float(config.get("candidate_face_fps", 5.0))
        )
        self.config = config
        self.profile_config = profile_config
        self.identity_queue = identity_queue
        self.profile_result_queue = profile_result_queue
        self.profile_enabled = bool(profile_config.get("enabled", False))
        self.camera_epoch = uuid.uuid4().hex
        self.identity_sequence = 0
        self.last_identity_publish_at = float("-inf")
        self.last_identity_session_id: str | None = None
        self.last_identity_primary_present: bool | None = None
        self.identity_heartbeat_seconds = 0.5
        self.latest_profile_result: dict | None = None
        self.profile_received_at = 0.0
        self.recognition_interval = max(
            0.1, float(profile_config.get("recognition_interval_seconds", 1.0))
        )
        self.face_recognition_trigger = FaceRecognitionTrigger(
            retry_seconds=self.recognition_interval
        )
        self.profile_result_ttl = max(
            0.1, float(profile_config.get("result_ttl_seconds", 2.0))
        )
        legacy.ensure_gesture_recognizer_model(config["gesture_recognizer_model"])
        tensorrt_required = bool(config.get("tensorrt_required", False))
        self.face_backend = "mediapipe"
        self.face_landmarker = None
        self.face_scout_landmarker = None
        if config.get("face_backend") == "tensorrt":
            try:
                from .tensorrt_face import TensorRTFaceLandmarker

                landmarker = TensorRTFaceLandmarker(
                    config["face_detector_model"],
                    config["face_landmarker_engine"],
                    legacy.FACE_MIN_DETECTION_CONFIDENCE,
                    legacy.FACE_MIN_PRESENCE_CONFIDENCE,
                )
                self.face_landmarker = landmarker
                self.face_scout_landmarker = landmarker
                self.face_backend = "tensorrt"
            except Exception as error:
                if tensorrt_required:
                    raise RuntimeError(f"TensorRT face initialization failed: {error}") from error
                print(f"TensorRT face unavailable, using MediaPipe: {error}", flush=True)
        if self.face_landmarker is None:
            if not Path(config["face_landmarker_model"]).exists():
                raise FileNotFoundError(config["face_landmarker_model"])
            face_options = legacy.mp_vision.FaceLandmarkerOptions(
                base_options=legacy.mp_tasks.BaseOptions(
                    model_asset_path=str(config["face_landmarker_model"])
                ),
                running_mode=legacy.mp_vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=legacy.FACE_MIN_DETECTION_CONFIDENCE,
                min_face_presence_confidence=legacy.FACE_MIN_PRESENCE_CONFIDENCE,
                min_tracking_confidence=legacy.FACE_MIN_TRACKING_CONFIDENCE,
            )
            self.face_landmarker = (
                legacy.mp_vision.FaceLandmarker.create_from_options(face_options)
            )
            face_scout_options = legacy.mp_vision.FaceLandmarkerOptions(
                base_options=legacy.mp_tasks.BaseOptions(
                    model_asset_path=str(config["face_landmarker_model"])
                ),
                running_mode=legacy.mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=legacy.FACE_MIN_DETECTION_CONFIDENCE,
                min_face_presence_confidence=legacy.FACE_MIN_PRESENCE_CONFIDENCE,
            )
            self.face_scout_landmarker = (
                legacy.mp_vision.FaceLandmarker.create_from_options(
                    face_scout_options
                )
            )

        self.gesture_backend = "mediapipe"
        self.gesture_recognizer = None
        if config.get("gesture_backend") == "tensorrt":
            try:
                from .tensorrt_gesture import TensorRTGestureRecognizer

                self.gesture_recognizer = TensorRTGestureRecognizer(
                    config["hand_detector_engine"],
                    config["hand_landmarker_engine"],
                    config["gesture_embedder_engine"],
                    config["gesture_classifier_engine"],
                    legacy.HAND_GESTURE_MIN_HAND_DETECTION_CONFIDENCE,
                    legacy.HAND_GESTURE_MIN_HAND_PRESENCE_CONFIDENCE,
                )
                self.gesture_backend = "tensorrt"
            except Exception as error:
                if tensorrt_required:
                    raise RuntimeError(f"TensorRT gesture initialization failed: {error}") from error
                print(f"TensorRT gesture unavailable, using MediaPipe: {error}", flush=True)
        if self.gesture_recognizer is None:
            gesture_options = legacy.mp_vision.GestureRecognizerOptions(
                base_options=legacy.mp_tasks.BaseOptions(
                    model_asset_path=str(config["gesture_recognizer_model"])
                ),
                running_mode=legacy.mp_vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=(
                    legacy.HAND_GESTURE_MIN_HAND_DETECTION_CONFIDENCE
                ),
                min_hand_presence_confidence=(
                    legacy.HAND_GESTURE_MIN_HAND_PRESENCE_CONFIDENCE
                ),
                min_tracking_confidence=legacy.HAND_GESTURE_MIN_TRACKING_CONFIDENCE,
            )
            self.gesture_recognizer = (
                legacy.mp_vision.GestureRecognizer.create_from_options(
                    gesture_options
                )
            )

        self.tracker = legacy.PrimaryUserTracker()
        self.emotion = legacy.EmotionRecognizer(
            config["hsemotion_model"],
            1.0 / max(0.1, float(config.get("emotion_fps", 2.0))),
        )
        self.eye_contact = legacy.EyeContactDetector()
        self.hand_gesture = legacy.HandGestureRecognizer(
            self.gesture_recognizer,
            1.0 / max(0.1, float(config.get("gesture_fps", 5.0))),
        )
        self.face_reid = (
            AsyncFaceReidentifier(profile_config)
            if self.profile_enabled
            else None
        )
        self.occlusion = legacy.CameraOcclusionDetector()
        self.candidate_scout_last_time = 0.0
        self.candidate_scout_cache: list[dict] = []
        self.previous_identity_version = self.tracker.identity_version
        self.started_at = time.time()
        self.last_timestamp_ms = -1
        self.capture = None
        self.device = None
        self.yolo_worker = YoloInferenceWorker(
            str(config["yolo_model"]),
            legacy.CONF_THRESHOLD,
            int(config.get("yolo_inference_imgsz", legacy.YOLO_INFERENCE_IMGSZ)),
            int(config.get("yolo_threads", 2)),
        )

    def _new_yolo_worker(self):
        return YoloInferenceWorker(
            str(self.config["yolo_model"]),
            self.legacy.CONF_THRESHOLD,
            int(self.config.get("yolo_inference_imgsz", self.legacy.YOLO_INFERENCE_IMGSZ)),
            int(self.config.get("yolo_threads", 2)),
        )

    def _restart_yolo(self, error: Exception) -> None:
        self.performance.increment("yolo_restarts", error)
        try:
            self.yolo_worker.close()
        except Exception:
            pass
        self.yolo_worker = self._new_yolo_worker()
        self.last_yolo_submit_at = float("-inf")
        self.last_yolo_result_sequence = 0

    def reopen_capture(self, *, count_restart: bool = True) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.performance.increment("camera_reconnect_attempts")
        try:
            self.open()
        except Exception as error:
            self.performance.increment("camera_reconnect_failures", error)
            raise
        with self.preview_lock:
            self.last_preview_sequence = 0
        with self.performance.lock:
            self.performance.last_capture_sequence = 0
            self.performance.last_capture_event_sequence = 0
            self.performance.last_error = None
        if count_restart:
            self.performance.increment("camera_restarts")

    def preview_packet(self):
        snapshot = (
            self.capture.snapshot_latest()
            if self.capture is not None and hasattr(self.capture, "snapshot_latest")
            else None
        )
        if snapshot is not None:
            raw_frame, sequence, captured_at, source_monotonic = snapshot
            frame = self._orient(raw_frame)
        else:
            with self.preview_lock:
                if self.latest_frame is None:
                    return None
                frame = self.latest_frame.copy()
                sequence = self.latest_frame_sequence
                captured_at = self.latest_frame_captured_at
                source_monotonic = self.latest_frame_monotonic
        with self.preview_lock:
            if sequence <= self.last_preview_sequence:
                return None
            self.last_preview_sequence = sequence
            persons = list(self.overlay_persons)
            primary = self.overlay_primary
            face_bbox = self.overlay_face_bbox
            state = dict(self.overlay_state)
            overlay_age = time.monotonic() - self.overlay_updated_monotonic
        if overlay_age > float(self.config.get("overlay_ttl_seconds", 0.5)):
            persons, primary, face_bbox = [], None, None
        began = time.monotonic()
        state["meta"] = dict(state.get("meta", {}))
        state["meta"]["performance"] = self.performance.snapshot(
            source_monotonic=source_monotonic
        )
        jpeg = self._jpeg(frame, persons, primary, face_bbox, state)
        self.performance.latency("jpeg", time.monotonic() - began)
        self.performance.event("capture", source_monotonic, sequence)
        self.performance.event("preview")
        performance = self.performance.snapshot(source_monotonic=source_monotonic)
        return {
            "captured_at": float(captured_at or time.time()),
            "monotonic_at": float(source_monotonic or time.monotonic()),
            "sequence": int(sequence),
            "frame": jpeg,
            "performance": performance,
        }

    def _session_id(self) -> str:
        return f"{self.camera_epoch}:{self.tracker.identity_version}"

    def _publish_identity_observation(
        self,
        *,
        primary_present: bool,
        face_area_ratio: float,
        face_jpeg: bytes | None,
        monotonic_at: float,
        captured_at: float,
        embedding=None,
        embeddings=None,
    ) -> str:
        session_id = self._session_id()
        state_changed = (
            session_id != self.last_identity_session_id
            or primary_present != self.last_identity_primary_present
        )
        should_publish = (
            embedding is not None
            or bool(embeddings)
            or face_jpeg is not None
            or state_changed
            or monotonic_at - self.last_identity_publish_at
            >= self.identity_heartbeat_seconds
        )
        if not should_publish:
            return session_id
        self.identity_sequence += 1
        message = {
            "session_id": session_id,
            "sequence": self.identity_sequence,
            "primary_present": primary_present,
            "face_area_ratio": float(face_area_ratio),
            "monotonic_at": monotonic_at,
            "captured_at": captured_at,
        }
        if embeddings:
            message["embeddings"] = {
                str(pipeline): [float(value) for value in vector]
                for pipeline, vector in embeddings.items()
            }
        elif embedding is not None:
            message["embedding"] = [float(value) for value in embedding]
        if face_jpeg is not None:
            message["face_jpeg"] = face_jpeg
        put_latest(self.identity_queue, message)
        self.last_identity_publish_at = monotonic_at
        self.last_identity_session_id = session_id
        self.last_identity_primary_present = primary_present
        return session_id

    def _current_identity(
        self, session_id: str, primary_present: bool, monotonic_at: float
    ) -> dict:
        latest = drain_latest(self.profile_result_queue, None)
        if latest is not None and latest.get("session_id") == session_id:
            self.latest_profile_result = latest
            self.profile_received_at = monotonic_at

        if not self.profile_enabled:
            return _identity_state("disabled", session_id=session_id)
        if not primary_present:
            return _identity_state("unknown", session_id=session_id)
        if (
            self.latest_profile_result is None
            or self.latest_profile_result.get("session_id") != session_id
        ):
            return _identity_state("pending", session_id=session_id)
        if monotonic_at - self.profile_received_at > self.profile_result_ttl:
            return _identity_state("pending", session_id=session_id, stale=True)

        allowed = {
            "status",
            "display_label",
            "friendliness",
            "familiarity",
            "enrollment",
            "profile_revision",
            "session_id",
        }
        sanitized = {
            key: value
            for key, value in self.latest_profile_result.items()
            if key in allowed
        }
        sanitized["stale"] = False
        return sanitized

    def open(self) -> None:
        if self.config["backend"] == "ros2_image":
            topic = str(self.config.get("topic", "/camera/image_raw"))
            capture = RosImageCapture(
                topic, float(self.config.get("frame_timeout_seconds", 3.0))
            )
            ok, _ = capture.read()
            if ok:
                self.capture, self.device = capture, topic
                return
            capture.release()
            raise RuntimeError(f"no ROS image received from {topic}")
        cv2 = self.cv2
        for candidate in _device_candidates(self.config["device"]):
            capture = cv2.VideoCapture(candidate)
            if capture.isOpened():
                ok, _ = capture.read()
                if ok:
                    self.capture, self.device = capture, candidate
                    return
            capture.release()
        raise RuntimeError(f"no usable camera from {_device_candidates(self.config['device'])}")

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.face_landmarker.close()
        self.face_scout_landmarker.close()
        self.gesture_recognizer.close()
        if self.face_reid is not None:
            self.face_reid.close()
        self.yolo_worker.close()

    def _orient(self, frame):
        rotation = int(self.config.get("rotation_degrees", 0)) % 360
        codes = {
            0: None,
            90: self.cv2.ROTATE_90_CLOCKWISE,
            180: self.cv2.ROTATE_180,
            270: self.cv2.ROTATE_90_COUNTERCLOCKWISE,
        }
        if rotation not in codes:
            raise ValueError("camera.rotation_degrees must be 0/90/180/270")
        oriented = frame if codes[rotation] is None else self.cv2.rotate(frame, codes[rotation])
        if bool(self.config.get("mirror_horizontal", False)):
            oriented = self.cv2.flip(oriented, 1)
        return oriented

    def _jpeg(self, frame, persons: list[dict], primary_user: dict | None,
              face_bbox, state: dict) -> bytes:
        """Draw the B-line part of the original Bombu overlay after inference."""
        cv2 = self.cv2
        annotated = frame.copy()
        for person in persons:
            x1, y1, x2, y2 = (int(value) for value in person["bbox"])
            is_primary = primary_user is not None and person["bbox"] == primary_user["bbox"]
            color = (0, 0, 255) if is_primary else (0, 255, 0)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3 if is_primary else 1)
            candidate_face = person.get("face_bbox")
            if candidate_face is not None:
                fx1, fy1, fx2, fy2 = (int(value) for value in candidate_face)
                cv2.rectangle(
                    annotated, (fx1, fy1), (fx2, fy2),
                    (0, 255, 255) if is_primary else (255, 255, 0), 2 if is_primary else 1,
                )
        if face_bbox is not None:
            fx1, fy1, fx2, fy2 = (int(value) for value in face_bbox)
            cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), (255, 235, 80), 2)
            cv2.circle(annotated, ((fx1 + fx2) // 2, (fy1 + fy2) // 2),
                       5, (255, 235, 80), -1)

        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (900, 175), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, annotated, 0.5, 0, annotated)
        lost = state.get("lost_for_seconds")
        lost_status = "" if lost is None else f"  lost_for={lost:.1f}s"
        line1 = (
            f"person_present={state['person_present']}  "
            f"primary_user_detected={state['primary_user_detected']}{lost_status}"
        )
        line2 = (
            f"distance_trend={state['distance_trend']}  "
            f"distance_level={state['distance_level']}  gesture={state['gesture']}"
        )
        target = state.get("face_target_screen")
        target_text = (
            "none" if target is None
            else f"az={target['azimuth_degrees']:.1f} el={target['elevation_degrees']:.1f}"
        )
        line3 = (
            f"face_emotion={state['face_emotion']}  eye_contact={state['eye_contact']}  "
            f"face_ray={target_text}"
        )
        line4 = (
            f"hand_gesture={state['hand_gesture']}  "
            f"score={state['hand_gesture_score']:.2f}"
        )
        identity = state.get("identity", {})
        line5 = (
            f"identity={identity.get('display_label') or identity.get('status', 'unknown')}  "
            f"friendliness={identity.get('friendliness', {}).get('score', 3.0):.2f}  "
            f"familiarity={identity.get('familiarity', {}).get('coefficient', 1.0):.1f}"
        )
        cv2.putText(annotated, line1, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1)
        cv2.putText(annotated, line2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 1)
        cv2.putText(annotated, line3, (10, 75), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 200, 255), 1)
        cv2.putText(annotated, line4, (10, 100), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 220, 100), 1)
        performance = state.get("meta", {}).get("performance", {})
        line6 = (
            f"capture={performance.get('capture_fps', 0.0):.1f}fps  "
            f"preview={performance.get('preview_fps', 0.0):.1f}fps  "
            f"inference={performance.get('inference_fps', 0.0):.1f}fps  "
            f"age={performance.get('frame_age_ms') or 0.0:.0f}ms"
        )
        cv2.putText(annotated, line5, (10, 125), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (180, 255, 180), 1)
        cv2.putText(annotated, line6, (10, 150), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (120, 255, 255), 1)
        quality = max(35, min(95, int(self.config.get("jpeg_quality", 78))))
        ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("failed to encode annotated camera frame")
        return encoded.tobytes()

    def read(self) -> tuple[dict, None]:
        inference_began = time.monotonic()
        if self.capture is None:
            raise CameraFrameError("camera is not open")
        capture_began = time.monotonic()
        ok, frame = self.capture.read()
        self.performance.latency("capture_wait", time.monotonic() - capture_began)
        if not ok or frame is None:
            self.performance.increment("camera_timeouts", f"camera {self.device!r} returned an empty frame")
            raise CameraFrameError(f"camera {self.device!r} returned an empty frame")
        processing_began = time.monotonic()
        frame = self._orient(frame)
        legacy = self.legacy
        cv2 = self.cv2
        frame_height, frame_width = frame.shape[:2]
        now = time.time()
        monotonic_now = time.monotonic()
        if hasattr(self.capture, "last_read_sequence"):
            sequence = int(self.capture.last_read_sequence)
            captured_at = float(self.capture.frame_received_at or now)
            source_monotonic = float(self.capture.frame_received_monotonic or monotonic_now)
            frame_ref = getattr(self.capture, "last_read_frame_ref", None)
        else:
            self.local_frame_sequence += 1
            sequence = self.local_frame_sequence
            captured_at = now
            source_monotonic = monotonic_now
            frame_ref = None
        with self.preview_lock:
            self.latest_frame = frame.copy()
            self.latest_frame_sequence = sequence
            self.latest_frame_captured_at = captured_at
            self.latest_frame_monotonic = source_monotonic
        self.performance.event("capture", source_monotonic, sequence)
        raw_timestamp_ms = int((now - self.started_at) * 1000)
        timestamp_ms = max(raw_timestamp_ms, self.last_timestamp_ms + 1)
        self.last_timestamp_ms = timestamp_ms

        # Candidate face scouting is throttled, except for the current primary.
        should_scout_candidates = (
            now - self.candidate_scout_last_time
            >= self.candidate_scout_interval
        )
        if should_scout_candidates:
            self.candidate_scout_last_time = now
        new_candidate_scout_cache = []
        person_pipeline_began = time.monotonic()

        if monotonic_now - self.last_yolo_submit_at >= self.yolo_interval:
            try:
                if not self.yolo_worker.submit(frame):
                    self.performance.increment("dropped_inference_frames")
                self.last_yolo_submit_at = monotonic_now
            except Exception as error:
                self._restart_yolo(error)
        result_sequence, yolo_latency = self.yolo_worker.latest_metrics()
        if result_sequence != self.last_yolo_result_sequence:
            self.last_yolo_result_sequence = result_sequence
            self.performance.event("yolo")
            self.performance.latency("yolo", yolo_latency)
        persons = []
        for detection in self.yolo_worker.latest_persons():
            bbox = detection["bbox"]
            area_ratio = legacy.compute_area_ratio(bbox, frame_width, frame_height)
            face_bbox = None
            face_area_ratio = 0.0
            if area_ratio > legacy.AREA_THRESHOLD:
                is_current_primary = (
                    self.tracker.primary_user is not None
                    and legacy.compute_iou(
                        self.tracker.primary_user["bbox"], bbox
                    ) > legacy.IOU_MATCH_THRESHOLD
                )
                if is_current_primary or should_scout_candidates:
                    face_bbox = legacy.detect_candidate_face_bbox(
                        frame, bbox, self.face_scout_landmarker
                    )
                    if face_bbox is not None:
                        face_area_ratio = legacy.compute_area_ratio(
                            face_bbox, frame_width, frame_height
                        )
                    new_candidate_scout_cache.append({
                        "bbox": bbox,
                        "face_area_ratio": face_area_ratio,
                    })
                else:
                    face_area_ratio = legacy.lookup_cached_face_area_ratio(
                        self.candidate_scout_cache, bbox
                    )
            persons.append({
                "bbox": bbox,
                "area_ratio": area_ratio,
                "face_bbox": face_bbox,
                "face_area_ratio": face_area_ratio,
                "conf": detection["conf"],
            })
        self.performance.latency(
            "person_pipeline", time.monotonic() - person_pipeline_began
        )

        if should_scout_candidates:
            self.candidate_scout_cache = new_candidate_scout_cache

        primary = self.tracker.update(persons, legacy.FACE_AREA_THRESHOLD, now)
        distance_trend = self.tracker.get_distance_trend()
        distance_level = self.tracker.get_distance_level()
        person_present = bool(persons)
        primary_face_area_ratio = (
            primary.get("face_area_ratio", 0.0) if primary is not None else 0.0
        )
        occlusion_began = time.monotonic()
        is_occluded, _ = self.occlusion.update(
            frame, person_present, now, primary_face_area_ratio
        )
        self.performance.latency("occlusion", time.monotonic() - occlusion_began)

        if self.tracker.identity_version != self.previous_identity_version:
            self.emotion.reset()
            self.eye_contact.reset()
            self.hand_gesture.reset()
            self.previous_identity_version = self.tracker.identity_version

        face_detected = False
        face_emotion = "unknown"
        eye_contact = False
        gesture = "none"
        hand_gesture = "none"
        hand_gesture_score = 0.0
        head_pose = None
        face_bbox = None
        face_embeddings = None
        face_jpeg = None

        reid_result = (
            self.face_reid.poll(self.tracker.identity_version)
            if self.face_reid is not None
            else None
        )
        if reid_result is not None:
            face_embeddings = reid_result.embeddings or None
            face_jpeg = reid_result.context.get("face_jpeg")
            if "face_area_ratio" in reid_result.context:
                primary_face_area_ratio = float(
                    reid_result.context["face_area_ratio"]
                )
            required_pipelines = {
                self.face_reid.sface_pipeline,
                self.face_reid.arcface_pipeline,
            }
            self.face_recognition_trigger.record_result(
                bool(face_embeddings)
                and required_pipelines.issubset(face_embeddings)
            )

        primary_pipeline_began = time.monotonic()
        if primary is not None:
            crop_box = legacy.crop_primary_user_region(frame, primary["bbox"])
            face_began = time.monotonic()
            cropped_bgr, landmarks = legacy.detect_face_landmarks(
                frame, crop_box, self.face_landmarker, timestamp_ms
            )
            self.performance.latency("face", time.monotonic() - face_began)
            # Debug drawing must never contaminate HSEmotion/SFace/gesture input.
            cropped_display = cropped_bgr.copy()
            if landmarks is not None:
                face_detected = True
                legacy.draw_face_landmarks_manual(cropped_display, landmarks)
                crop_h, crop_w = cropped_display.shape[:2]
                x1, y1, x2, y2 = legacy.compute_face_bbox_from_landmarks(
                    landmarks, crop_w, crop_h
                )
                cx1, cy1, _, _ = crop_box
                face_bbox = (cx1 + x1, cy1 + y1, cx1 + x2, cy1 + y2)
                face_only_crop = cropped_bgr[y1:y2, x1:x2]
                emotion_began = time.monotonic()
                face_emotion = self.emotion.maybe_update(
                    face_only_crop, now
                )
                self.performance.latency("emotion_call", time.monotonic() - emotion_began)
                eye_contact, head_pose = self.eye_contact.update(
                    landmarks, crop_w, crop_h, now
                )
                if head_pose is not None:
                    cv2.line(cropped_display, head_pose["nose_2d"],
                             head_pose["direction_end_2d"], (0, 220, 255), 2)
                if (
                    self.face_reid is not None
                    and face_only_crop.size > 0
                    and self.face_recognition_trigger.should_attempt(
                        face_visible=True,
                        identity_version=self.tracker.identity_version,
                        monotonic_at=monotonic_now,
                    )
                ):
                    eye_points = legacy.estimate_eye_centers_from_landmarks(
                        landmarks, crop_w, crop_h, offset_x=x1, offset_y=y1
                    )
                    request_jpeg = None
                    if bool(self.profile_config.get("store_photos", False)):
                        ok, encoded = cv2.imencode(".jpg", face_only_crop)
                        if ok:
                            request_jpeg = encoded.tobytes()
                    precise_face_area_ratio = legacy.compute_area_ratio(
                        face_bbox, frame_width, frame_height
                    )
                    self.face_reid.submit(
                        face_only_crop,
                        eye_points=eye_points,
                        generation=self.tracker.identity_version,
                        context={
                            "face_area_ratio": precise_face_area_ratio,
                            "face_jpeg": request_jpeg,
                        },
                    )
            else:
                self.face_recognition_trigger.should_attempt(
                    face_visible=False,
                    identity_version=self.tracker.identity_version,
                    monotonic_at=monotonic_now,
                )
                face_emotion = self.emotion.maybe_update(None, now)
                eye_contact, head_pose = self.eye_contact.update(None, 0, 0, now)

            if is_occluded:
                gesture = "cover_camera"
                hand_gesture, hand_gesture_score = self.hand_gesture.update(
                    None, now, timestamp_ms
                )
            else:
                hand_gesture, hand_gesture_score = self.hand_gesture.update(
                    cropped_bgr, now, timestamp_ms
                )
        else:
            self.face_recognition_trigger.should_attempt(
                face_visible=False,
                identity_version=self.tracker.identity_version,
                monotonic_at=monotonic_now,
            )
            if is_occluded:
                gesture = "cover_camera"
            hand_gesture, hand_gesture_score = self.hand_gesture.update(
                None, now, timestamp_ms
            )
        self.performance.latency(
            "primary_pipeline", time.monotonic() - primary_pipeline_began
        )

        if face_bbox is None and self.face_reid is not None:
            self.face_recognition_trigger.should_attempt(
                face_visible=False,
                identity_version=self.tracker.identity_version,
                monotonic_at=monotonic_now,
            )

        state = legacy.build_vision_state(
            person_present, primary, self.tracker, distance_trend, distance_level,
            face_detected, face_emotion, eye_contact, gesture,
            hand_gesture, hand_gesture_score,
        )
        face_target = (
            face_target_screen(
                face_bbox,
                frame_width,
                frame_height,
                float(self.config.get("horizontal_fov_degrees", 90.0)),
            )
            if face_bbox is not None else None
        )
        state.update({
            "target_horizontal": (
                round(face_target["x_normalized"], 3)
                if face_target is not None else None
            ),
            "face_target_screen": face_target,
            "lost_for_seconds": (
                round(now - self.tracker.lost_since, 3)
                if self.tracker.lost_since is not None else None
            ),
            "device": str(self.device),
            "recognizer": (
                f"yolov8_{self.face_backend}_face_"
                f"{self.gesture_backend}_gesture_hsemotion"
            ),
        })
        session_id = self._publish_identity_observation(
            primary_present=primary is not None,
            face_area_ratio=primary_face_area_ratio,
            embeddings=face_embeddings,
            face_jpeg=face_jpeg,
            monotonic_at=monotonic_now,
            captured_at=captured_at,
        )
        state["identity"] = self._current_identity(
            session_id, primary is not None, monotonic_now
        )
        self.performance.latency(
            "vision_processing", time.monotonic() - processing_began
        )
        stamped = _stamp(state)
        stamped["meta"].update({
            "captured_at": captured_at,
            "monotonic_at": source_monotonic,
            "frame_sequence": sequence,
        })
        if frame_ref is not None:
            stamped["meta"]["frame_ref"] = frame_ref
        self.performance.event("inference")
        self.performance.latency("vision_total", time.monotonic() - inference_began)
        stamped["meta"]["performance"] = self.performance.snapshot(
            source_monotonic=source_monotonic
        )
        with self.preview_lock:
            self.overlay_persons = list(persons)
            self.overlay_primary = primary
            self.overlay_face_bbox = face_bbox
            self.overlay_state = stamped
            self.overlay_updated_monotonic = time.monotonic()
        return stamped, None


def reconnect_camera_capture(
    adapter: OpenCVCameraAdapter,
    camera_config: dict,
    profile_config: dict,
    publish,
    stop_event,
    *,
    initial: bool = False,
) -> bool:
    """Reconnect only the capture transport while keeping all ML models warm."""
    reconnect_delay = float(camera_config["reconnect_min_seconds"])
    while not stop_event.is_set():
        try:
            adapter.reopen_capture(count_restart=not initial)
            return True
        except Exception as error:
            reconnecting = neutral_state(
                "reconnecting",
                f"{type(error).__name__}: {error}",
                identity_status=(
                    "pending"
                    if profile_config.get("enabled", False)
                    else "disabled"
                ),
            )
            reconnecting["stale"] = True
            reconnecting["meta"]["performance"] = adapter.performance.snapshot()
            publish(reconnecting)
            stop_event.wait(reconnect_delay)
            reconnect_delay = min(
                float(camera_config["reconnect_max_seconds"]),
                reconnect_delay * 2.0,
            )
    return False


def camera_worker(
    config: dict,
    output_queue,
    video_queue,
    identity_queue,
    profile_result_queue,
    stop_event,
    remote_config: dict | None = None,
) -> None:
    camera_config = config["camera"]
    profile_config = config["user_library"]
    remote_options = dict(remote_config or {})
    remote_options.setdefault(
        "snapshot",
        str(Path(config["paths"]["runtime"]) / "remote_vision_output_snapshot.json"),
    )
    remote_sender = RemoteVisionSender(remote_options)
    try:
        remote_sender.start()
    except Exception as error:
        print(
            f"Remote vision output unavailable: {type(error).__name__}: {error}",
            flush=True,
        )

    def publish(value: dict) -> None:
        put_latest(output_queue, value)
        remote_sender.submit(value)

    if not camera_config["enabled"]:
        publish(neutral_state(
                identity_status="disabled"
                if not profile_config.get("enabled", False)
                else "unknown"
            ))
        stop_event.wait()
        remote_sender.close()
        return
    if camera_config["backend"] not in {"opencv", "ros2_image"}:
        raise ValueError(f"unsupported camera backend: {camera_config['backend']}")

    thread_limits = {
        "OMP_NUM_THREADS": camera_config.get("yolo_threads", 2),
        "OPENBLAS_NUM_THREADS": camera_config.get("openblas_threads", 1),
        "MKL_NUM_THREADS": 1,
        "NUMEXPR_NUM_THREADS": 1,
    }
    for name, value in thread_limits.items():
        os.environ[name] = str(max(1, int(value)))

    delay = float(camera_config["reconnect_min_seconds"])
    inference_period = 1.0 / max(
        0.1, float(camera_config.get("vision_state_fps", 10.0))
    )
    preview_period = 1.0 / max(
        0.1, float(camera_config.get("preview_fps", 15.0))
    )
    single_frame_error_limit = max(
        1, int(camera_config.get("single_frame_error_limit", 5))
    )
    model_loads = 0

    while not stop_event.is_set():
        adapter = None
        preview_stop = threading.Event()
        preview_thread = None
        try:
            adapter = OpenCVCameraAdapter(
                camera_config,
                profile_config,
                identity_queue,
                profile_result_queue,
            )
            model_loads += 1
            adapter.performance.set_counter("model_loads", model_loads)
            adapter.performance.set_counter("model_reloads", model_loads - 1)
            if not reconnect_camera_capture(
                adapter,
                camera_config,
                profile_config,
                publish,
                stop_event,
                initial=True,
            ):
                break
            delay = float(camera_config["reconnect_min_seconds"])

            if camera_config.get("share_annotated_frames", True):
                def publish_preview() -> None:
                    while not stop_event.is_set() and not preview_stop.is_set():
                        began = time.monotonic()
                        try:
                            packet = adapter.preview_packet()
                            if packet is not None:
                                put_latest(video_queue, packet)
                        except Exception as error:
                            adapter.performance.increment("single_frame_errors", error)
                        preview_stop.wait(max(0.0, preview_period - (time.monotonic() - began)))

                preview_thread = threading.Thread(
                    target=publish_preview,
                    name="bangboo-camera-preview",
                    daemon=True,
                )
                preview_thread.start()

            consecutive_frame_errors = 0
            while not stop_event.is_set():
                began = time.monotonic()
                try:
                    state, _ = adapter.read()
                except CameraFrameError as error:
                    degraded = neutral_state(
                        "reconnecting",
                        f"{type(error).__name__}: {error}",
                        identity_status="pending" if profile_config.get("enabled", False) else "disabled",
                    )
                    degraded["meta"]["performance"] = adapter.performance.snapshot()
                    degraded["stale"] = True
                    publish(degraded)
                    if not reconnect_camera_capture(
                        adapter,
                        camera_config,
                        profile_config,
                        publish,
                        stop_event,
                    ):
                        break
                    consecutive_frame_errors = 0
                    continue
                except Exception as error:
                    adapter.performance.increment("single_frame_errors", error)
                    consecutive_frame_errors += 1
                    degraded = neutral_state(
                        "degraded",
                        f"{type(error).__name__}: {error}",
                        identity_status="pending" if profile_config.get("enabled", False) else "disabled",
                    )
                    degraded["meta"]["performance"] = adapter.performance.snapshot()
                    publish(degraded)
                    if consecutive_frame_errors >= single_frame_error_limit:
                        raise RuntimeError(
                            f"vision failed {consecutive_frame_errors} consecutive frames: {error}"
                        ) from error
                    stop_event.wait(max(0.0, inference_period - (time.monotonic() - began)))
                    continue

                consecutive_frame_errors = 0
                publish(state)
                stop_event.wait(max(0.0, inference_period - (time.monotonic() - began)))
        except Exception as error:
            reconnecting = neutral_state(
                "reconnecting",
                f"{type(error).__name__}: {error}",
                identity_status="pending"
                if profile_config.get("enabled", False)
                else "disabled",
            )
            if adapter is not None:
                reconnecting["meta"]["performance"] = adapter.performance.snapshot()
            publish(reconnecting)
            stop_event.wait(delay)
            delay = min(
                float(camera_config["reconnect_max_seconds"]), delay * 2.0
            )
        finally:
            preview_stop.set()
            if preview_thread is not None:
                preview_thread.join(timeout=1.0)
            if adapter is not None:
                adapter.close()
    remote_sender.close()
