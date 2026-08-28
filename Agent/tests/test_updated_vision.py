from __future__ import annotations

import math
from pathlib import Path
from queue import Queue
import threading
import time
from types import SimpleNamespace

import numpy as np

from bangboo_agent import legacy_vision as vision
from bangboo_agent.config import load_config
from bangboo_agent.adapters.camera import (
    FaceRecognitionTrigger,
    OpenCVCameraAdapter,
    RosImageCapture,
    VisionPerformance,
    face_target_screen,
    neutral_state,
    reconnect_camera_capture,
)


def _person(bbox, *, body=0.2, face=0.0, confidence=0.9):
    return {
        "bbox": bbox,
        "area_ratio": body,
        "face_area_ratio": face,
        "conf": confidence,
    }


def test_default_vision_configuration_requires_fp16_tensorrt_engines():
    camera = load_config()["camera"]

    assert camera["accelerator"] == "tensorrt"
    assert camera["tensorrt_required"] is True
    assert camera["face_backend"] == "tensorrt"
    assert camera["gesture_backend"] == "tensorrt"
    for name in (
        "yolo_model",
        "face_detector_model",
        "face_landmarker_engine",
        "hand_detector_engine",
        "hand_landmarker_engine",
        "gesture_embedder_engine",
        "gesture_classifier_engine",
        "hsemotion_model",
    ):
        path = Path(camera[name])
        assert path.suffix == ".engine"
        assert path.is_file(), name


def test_camera_reconnect_keeps_adapter_and_loaded_models_alive():
    published = []

    class FakeStopEvent:
        def __init__(self):
            self.waits = []

        def is_set(self):
            return False

        def wait(self, seconds):
            self.waits.append(seconds)
            return False

    class FakeAdapter:
        def __init__(self):
            self.performance = VisionPerformance()
            self.calls = []

        def reopen_capture(self, *, count_restart=True):
            self.calls.append(count_restart)
            self.performance.increment("camera_reconnect_attempts")
            if len(self.calls) < 3:
                error = RuntimeError("camera still unavailable")
                self.performance.increment("camera_reconnect_failures", error)
                raise error
            if count_restart:
                self.performance.increment("camera_restarts")

    adapter = FakeAdapter()
    stop_event = FakeStopEvent()
    connected = reconnect_camera_capture(
        adapter,
        {"reconnect_min_seconds": 0.5, "reconnect_max_seconds": 2.0},
        {"enabled": True},
        published.append,
        stop_event,
    )

    assert connected is True
    assert adapter.calls == [True, True, True]
    assert stop_event.waits == [0.5, 1.0]
    assert len(published) == 2
    assert all(value["meta"]["status"] == "reconnecting" for value in published)
    assert all(value["stale"] is True for value in published)
    performance = adapter.performance.snapshot()
    assert performance["camera_reconnect_attempts"] == 3
    assert performance["camera_reconnect_failures"] == 2
    assert performance["camera_restarts"] == 1


def test_initial_camera_wait_does_not_count_as_camera_restart():
    class StopAfterOneWait:
        def __init__(self):
            self.stopped = False

        def is_set(self):
            return self.stopped

        def wait(self, _seconds):
            self.stopped = True
            return True

    class MissingCameraAdapter:
        def __init__(self):
            self.performance = VisionPerformance()
            self.count_restart = None

        def reopen_capture(self, *, count_restart=True):
            self.count_restart = count_restart
            self.performance.increment("camera_reconnect_attempts")
            raise RuntimeError("no stream yet")

    adapter = MissingCameraAdapter()
    connected = reconnect_camera_capture(
        adapter,
        {"reconnect_min_seconds": 0.5, "reconnect_max_seconds": 2.0},
        {"enabled": True},
        lambda _value: None,
        StopAfterOneWait(),
        initial=True,
    )

    assert connected is False
    assert adapter.count_restart is False
    assert adapter.performance.snapshot()["camera_restarts"] == 0


def test_primary_user_selection_and_distance_use_face_area():
    tracker = vision.PrimaryUserTracker()
    large_body_without_face = _person((0, 0, 90, 90), body=0.8, face=0.0)
    smaller_body_with_face = _person((100, 0, 150, 80), body=0.2, face=0.11)

    selected = tracker.update(
        [large_body_without_face, smaller_body_with_face],
        vision.FACE_AREA_THRESHOLD,
        1.0,
    )

    assert selected is smaller_body_with_face
    assert tracker.get_distance_level() == "near"

    # Identity continuity uses body IoU, so one face-scout miss does not drop the user.
    same_body_face_missing = _person((101, 0, 151, 80), body=0.2, face=0.0)
    assert tracker.update([same_body_face_missing], vision.FACE_AREA_THRESHOLD, 1.1) is same_body_face_missing


def test_face_scout_cache_transfers_only_matching_body():
    cache = [{"bbox": (10, 10, 50, 80), "face_area_ratio": 0.035}]
    assert vision.lookup_cached_face_area_ratio(cache, (11, 10, 51, 80)) == 0.035
    assert vision.lookup_cached_face_area_ratio(cache, (200, 200, 240, 270)) == 0.0


def test_hsemotion_rgb_mapping_and_per_class_thresholds(monkeypatch):
    instances = []

    class FakeHSEmotion:
        def __init__(self, model_name, model_path=None):
            assert model_name == "enet_b2_7"
            self.result = ("Happiness", np.array([0.7], dtype=np.float32))
            self.last_image = None
            instances.append(self)

        def predict_emotions(self, image, logits=False):
            assert logits is False
            self.last_image = image.copy()
            return self.result

    monkeypatch.setattr(vision, "HSEmotionRecognizer", FakeHSEmotion)
    recognizer = vision.EmotionRecognizer()
    bgr = np.array([[[10, 20, 30]]], dtype=np.uint8)

    assert recognizer.maybe_update(bgr, 1.0) == "happy"
    assert instances[0].last_image[0, 0].tolist() == [30, 20, 10]

    recognizer.reset()
    instances[0].result = ("Anger", np.array([0.79], dtype=np.float32))
    assert recognizer.maybe_update(bgr, 2.0) == "unknown"


def test_hsemotion_missing_is_a_clear_construction_error(monkeypatch):
    class MissingRuntime:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("onnxruntime is required for HSEmotion inference")

    monkeypatch.setattr(vision, "HSEmotionRecognizer", MissingRuntime)
    try:
        vision.EmotionRecognizer()
    except RuntimeError as error:
        assert "onnxruntime" in str(error)
    else:
        raise AssertionError("missing HSEmotion dependency must fail at construction")


def test_static_hand_gesture_mapping_threshold_and_throttle(monkeypatch):
    calls = []
    category = SimpleNamespace(category_name="Thumb_Up", score=0.91)

    class FakeGestureTask:
        def recognize_for_video(self, image, timestamp_ms):
            calls.append((image, timestamp_ms))
            return SimpleNamespace(gestures=[[category]])

    monkeypatch.setattr(vision.mp, "Image", lambda image_format, data: data)
    monkeypatch.setattr(vision.mp, "ImageFormat", SimpleNamespace(SRGB="rgb"))
    recognizer = vision.HandGestureRecognizer(FakeGestureTask())
    frame = np.zeros((3, 3, 3), dtype=np.uint8)

    assert recognizer.update(frame, 1.0, 100) == ("thumbs_up", 0.91)
    assert recognizer.update(frame, 1.1, 101) == ("thumbs_up", 0.91)
    assert len(calls) == 1

    recognizer.reset()
    category.score = 0.3
    assert recognizer.update(frame, 2.0, 200)[0] == "none"


def test_visible_primary_face_overrides_indirect_occlusion_signals(monkeypatch):
    monkeypatch.setattr(vision, "compute_brightness", lambda frame: 10.0)
    monkeypatch.setattr(vision, "compute_laplacian_variance", lambda frame: 0.0)
    monkeypatch.setattr(vision, "compute_skin_ratio", lambda frame: 1.0)
    detector = vision.CameraOcclusionDetector()
    detector.brightness_baseline = 100.0

    occluded, debug = detector.update(
        np.zeros((2, 2, 3), dtype=np.uint8), False, 1.0, 0.02
    )

    assert occluded is False
    assert debug["signals_hit"] == 3
    assert debug["face_clearly_visible"] is True
    assert debug["detection_fail_streak"] == 1


def test_face_embedding_extractor_aligns_then_uses_sface_skip(monkeypatch):
    recorded = {}

    class FakeDeepFace:
        @staticmethod
        def represent(**kwargs):
            recorded.update(kwargs)
            return [{"embedding": [0.25, 0.75]}]

    monkeypatch.setattr(vision, "DeepFace", FakeDeepFace)
    monkeypatch.setattr(
        vision,
        "align_face_by_eyes",
        lambda image, left, right: image + 1,
    )
    extractor = vision.FaceEmbeddingExtractor()
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    embedding = extractor.extract(image, eye_points=((0, 0), (1, 0)))

    assert embedding.tolist() == [0.25, 0.75]
    assert recorded["model_name"] == "SFace"
    assert recorded["detector_backend"] == "skip"
    assert np.all(recorded["img_path"] == 1)


def test_sface_triggers_on_first_face_and_after_half_second_face_box_loss():
    trigger = FaceRecognitionTrigger(face_loss_seconds=0.5, retry_seconds=1.0)

    assert trigger.should_attempt(
        face_visible=True, identity_version=1, monotonic_at=1.0
    )
    trigger.record_result(True)
    assert not trigger.should_attempt(
        face_visible=True, identity_version=1, monotonic_at=1.2
    )

    assert not trigger.should_attempt(
        face_visible=False, identity_version=1, monotonic_at=1.6
    )
    assert not trigger.should_attempt(
        face_visible=True, identity_version=1, monotonic_at=1.69
    )

    assert not trigger.should_attempt(
        face_visible=False, identity_version=1, monotonic_at=2.2
    )
    assert trigger.should_attempt(
        face_visible=True, identity_version=1, monotonic_at=2.21
    )
    trigger.record_result(True)
    assert not trigger.should_attempt(
        face_visible=True, identity_version=1, monotonic_at=4.0
    )


def test_sface_triggers_immediately_when_primary_user_changes():
    trigger = FaceRecognitionTrigger(face_loss_seconds=0.5, retry_seconds=1.0)
    assert trigger.should_attempt(
        face_visible=True, identity_version=3, monotonic_at=1.0
    )
    trigger.record_result(True)

    assert trigger.should_attempt(
        face_visible=True, identity_version=4, monotonic_at=1.1
    )


def test_sface_failed_extraction_retries_at_throttled_interval():
    trigger = FaceRecognitionTrigger(face_loss_seconds=0.5, retry_seconds=1.0)
    assert trigger.should_attempt(
        face_visible=True, identity_version=1, monotonic_at=1.0
    )
    trigger.record_result(False)

    assert not trigger.should_attempt(
        face_visible=True, identity_version=1, monotonic_at=1.9
    )
    assert trigger.should_attempt(
        face_visible=True, identity_version=1, monotonic_at=2.0
    )
    trigger.record_result(True)
    assert not trigger.should_attempt(
        face_visible=True, identity_version=1, monotonic_at=3.0
    )


def test_camera_contract_and_runtime_wiring_use_updated_pipeline():
    state = neutral_state()
    assert state["hand_gesture"] == "none"
    assert state["hand_gesture_score"] == 0.0
    assert state["identity"]["status"] == "disabled"
    assert state["face_target_screen"] is None

    camera_source = Path(__file__).parents[1] / "src/bangboo_agent/adapters/camera.py"
    source = camera_source.read_text(encoding="utf-8")
    read_source = source[source.index("    def read(self)"):source.index("\n\ndef camera_worker")]
    assert "cropped_display = cropped_bgr.copy()" in read_source
    assert "detect_candidate_face_bbox" in read_source
    assert "FACE_AREA_THRESHOLD" in read_source
    assert "self.face_recognition_trigger.should_attempt(" in read_source
    assert "self.hand_gesture.update(\n                    cropped_bgr" in read_source
    assert "detect_pose_landmarks" not in read_source
    assert "self.pose_landmarker" not in source

    worker_source = (
        Path(__file__).parents[1]
        / "src/bangboo_agent/adapters/yolo_process_worker.py"
    ).read_text(encoding="utf-8")
    assert "imgsz=inference_imgsz" in worker_source


def test_face_target_screen_uses_90_degree_hfov_and_reversed_horizontal_axis():
    centered = face_target_screen((300, 220, 340, 260), 640, 480, 90.0)
    assert centered["x_normalized"] == 0.0
    assert centered["y_normalized"] == 0.0
    assert centered["azimuth_degrees"] == 0.0
    assert centered["elevation_degrees"] == 0.0
    assert math.isclose(centered["vertical_fov_degrees"], 73.7398, abs_tol=1e-4)

    right_and_up = face_target_screen((460, -20, 500, 20), 640, 480, 90.0)
    assert right_and_up["x_normalized"] == -0.5
    assert right_and_up["y_normalized"] == 1.0
    assert math.isclose(right_and_up["azimuth_degrees"], -26.5651, abs_tol=1e-4)
    assert math.isclose(right_and_up["elevation_degrees"], 36.8699, abs_tol=1e-4)


def test_camera_profile_result_is_session_scoped_sanitized_and_expires():
    adapter = object.__new__(OpenCVCameraAdapter)
    adapter.profile_result_queue = Queue()
    adapter.profile_enabled = True
    adapter.latest_profile_result = None
    adapter.profile_received_at = 0.0
    adapter.profile_result_ttl = 2.0

    adapter.profile_result_queue.put({
        "status": "recognized",
        "display_label": "known99",
        "friendliness": {"score": 5.0, "tier": "共鸣频道"},
        "familiarity": {"coefficient": 1.5, "tier": "最高权限"},
        "enrollment": "recognized",
        "profile_revision": 99,
        "session_id": "old-session",
        "user_id": "must-never-leak",
    })
    pending = adapter._current_identity("current-session", True, 10.0)
    assert pending["status"] == "pending"
    assert pending["display_label"] is None

    adapter.profile_result_queue.put({
        "status": "recognized",
        "display_label": "known01",
        "friendliness": {"score": 3.5, "tier": "清晰信号"},
        "familiarity": {"coefficient": 1.1, "tier": "临时授权"},
        "enrollment": "recognized",
        "profile_revision": 2,
        "session_id": "current-session",
        "embedding": [0.1, 0.2],
        "user_id": "must-never-leak",
    })
    recognized = adapter._current_identity("current-session", True, 10.1)
    assert recognized["display_label"] == "known01"
    assert "embedding" not in recognized
    assert "user_id" not in recognized

    stale = adapter._current_identity("current-session", True, 12.2)
    assert stale["status"] == "pending"
    assert stale["stale"] is True
    assert stale["display_label"] is None


def test_camera_private_observation_stays_on_identity_queue():
    adapter = object.__new__(OpenCVCameraAdapter)
    adapter.camera_epoch = "camera-epoch"
    adapter.tracker = SimpleNamespace(identity_version=7)
    adapter.identity_sequence = 0
    adapter.last_identity_publish_at = float("-inf")
    adapter.last_identity_session_id = None
    adapter.last_identity_primary_present = None
    adapter.identity_heartbeat_seconds = 0.5
    adapter.identity_queue = Queue(maxsize=1)

    session_id = adapter._publish_identity_observation(
        primary_present=True,
        face_area_ratio=0.04,
        embedding=np.array([0.25, 0.75], dtype=np.float32),
        face_jpeg=b"private-jpeg",
        monotonic_at=5.0,
        captured_at=1005.0,
    )
    private = adapter.identity_queue.get_nowait()

    assert session_id == "camera-epoch:7"
    assert private["embedding"] == [0.25, 0.75]
    assert private["face_jpeg"] == b"private-jpeg"
    assert private["session_id"] == session_id


def test_embedding_message_is_not_immediately_replaced_by_empty_heartbeat():
    adapter = object.__new__(OpenCVCameraAdapter)
    adapter.camera_epoch = "camera-epoch"
    adapter.tracker = SimpleNamespace(identity_version=7)
    adapter.identity_sequence = 0
    adapter.last_identity_publish_at = float("-inf")
    adapter.last_identity_session_id = None
    adapter.last_identity_primary_present = None
    adapter.identity_heartbeat_seconds = 0.5
    adapter.identity_queue = Queue(maxsize=1)

    adapter._publish_identity_observation(
        primary_present=True,
        face_area_ratio=0.04,
        embedding=np.array([0.25, 0.75], dtype=np.float32),
        face_jpeg=None,
        monotonic_at=5.0,
        captured_at=1005.0,
    )
    adapter._publish_identity_observation(
        primary_present=True,
        face_area_ratio=0.04,
        embedding=None,
        face_jpeg=None,
        monotonic_at=5.1,
        captured_at=1005.1,
    )

    preserved = adapter.identity_queue.get_nowait()
    assert preserved["embedding"] == [0.25, 0.75]
    assert adapter.identity_sequence == 1


def test_ros_image_capture_waits_for_a_strictly_new_sequence():
    capture = object.__new__(RosImageCapture)
    capture.timeout_seconds = 0.5
    capture.condition = threading.Condition()
    capture.frame = np.zeros((2, 2, 3), dtype=np.uint8)
    capture.frame_sequence = 1
    capture.frame_received_at = 100.0
    capture.frame_received_monotonic = 10.0
    capture.last_read_sequence = 0
    capture.closed = False

    ok, first = capture.read()
    assert ok is True
    assert first.shape == (2, 2, 3)
    assert capture.last_read_sequence == 1

    result = []
    reader = threading.Thread(target=lambda: result.append(capture.read()))
    reader.start()
    time.sleep(0.03)
    assert reader.is_alive(), "read must not return the cached frame again"
    with capture.condition:
        capture.frame = np.ones((2, 2, 3), dtype=np.uint8)
        capture.frame_sequence = 2
        capture.condition.notify_all()
    reader.join(timeout=0.5)
    assert result[0][0] is True
    assert np.all(result[0][1] == 1)


def test_vision_performance_reports_independent_rates_age_and_drops():
    performance = VisionPerformance(window_seconds=3.0)
    base = time.monotonic()
    performance.event("capture", base, 1)
    performance.event("capture", base + 0.1, 3)
    performance.event("inference", base)
    performance.event("inference", base + 0.2)
    performance.latency("vision_total", 0.125)
    snapshot = performance.snapshot(source_monotonic=time.monotonic() - 0.05)

    assert snapshot["capture_fps"] == 10.0
    assert snapshot["inference_fps"] == 5.0
    assert snapshot["dropped_capture_frames"] == 1
    assert snapshot["vision_total_ms"] == 125.0
    assert 0.0 <= snapshot["frame_age_ms"] < 500.0
