from __future__ import annotations

from pathlib import Path
import pickle
import queue
import struct
import subprocess
import sys
import threading
import time

from ..ipc import put_latest


def _stamp(state: dict, status: str = "ok", error: str | None = None) -> dict:
    state["meta"] = {
        "line": "B", "status": status, "error": error,
        "captured_at": time.time(), "monotonic_at": time.monotonic(),
        "recognizer": "legacy_full",
    }
    return state


def neutral_state(status: str = "disabled", error: str | None = None) -> dict:
    return _stamp({
        "person_present": False,
        "primary_user_detected": False,
        "primary_user_track_id": "none",
        "face_emotion": "unknown",
        "eye_contact": False,
        "gesture": "none",
        "distance_trend": "unknown",
        "distance_level": "unknown",
        "confidence": 0.0,
        "target_horizontal": None,
    }, status, error)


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
    """Original Bombu single-slot asynchronous YOLO subprocess."""

    def __init__(self, model_name: str, confidence: float):
        worker_path = Path(__file__).with_name("yolo_process_worker.py")
        self._process = subprocess.Popen(
            [sys.executable, str(worker_path), model_name, str(confidence)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            start_new_session=True,
        )
        self._requests: queue.Queue = queue.Queue(maxsize=1)
        self._latest_persons: list[dict] = []
        self._io_error: Exception | None = None
        self._io_thread = threading.Thread(
            target=self._run_io, name="bangboo-yolo-io", daemon=True
        )
        self._io_thread.start()

    def submit(self, frame) -> None:
        if self._io_error is not None:
            raise RuntimeError(f"YOLO worker failed: {self._io_error}")
        if self._process.poll() is not None:
            raise RuntimeError(f"YOLO worker exited with code {self._process.returncode}")
        try:
            self._requests.put_nowait(frame.copy())
        except queue.Full:
            pass

    def latest_persons(self) -> list[dict]:
        return self._latest_persons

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
                frame = self._requests.get()
                if frame is None:
                    return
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
        except (BrokenPipeError, EOFError, OSError, pickle.PickleError, RuntimeError) as error:
            self._io_error = error

    def close(self) -> None:
        process = self._process
        if process is None:
            return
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


class OpenCVCameraAdapter:
    """Current camera acquisition wrapped around the original full B-line recognizer."""

    def __init__(self, config: dict):
        from .. import legacy_vision as legacy

        self.legacy = legacy
        self.cv2 = legacy.cv2
        self.config = config
        legacy.ensure_face_landmarker_model()
        legacy.ensure_pose_landmarker_model()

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
        self.face_landmarker = legacy.mp_vision.FaceLandmarker.create_from_options(face_options)
        pose_options = legacy.mp_vision.PoseLandmarkerOptions(
            base_options=legacy.mp_tasks.BaseOptions(
                model_asset_path=str(config["pose_landmarker_model"])
            ),
            running_mode=legacy.mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=legacy.POSE_MIN_DETECTION_CONFIDENCE,
            min_pose_presence_confidence=legacy.POSE_MIN_PRESENCE_CONFIDENCE,
            min_tracking_confidence=legacy.POSE_MIN_TRACKING_CONFIDENCE,
        )
        self.pose_landmarker = legacy.mp_vision.PoseLandmarker.create_from_options(pose_options)

        self.tracker = legacy.PrimaryUserTracker()
        self.emotion = legacy.EmotionRecognizer()
        self.eye_contact = legacy.EyeContactDetector()
        self.gesture = legacy.GestureDetector()
        self.occlusion = legacy.CameraOcclusionDetector()
        self.previous_identity_version = self.tracker.identity_version
        self.started_at = time.time()
        self.last_timestamp_ms = -1
        self.capture = None
        self.device = None
        self.yolo_worker = YoloInferenceWorker(
            str(config["yolo_model"]), legacy.CONF_THRESHOLD
        )

    def open(self) -> None:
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
        self.pose_landmarker.close()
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
        if face_bbox is not None:
            fx1, fy1, fx2, fy2 = (int(value) for value in face_bbox)
            cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), (255, 235, 80), 2)
            cv2.circle(annotated, ((fx1 + fx2) // 2, (fy1 + fy2) // 2),
                       5, (255, 235, 80), -1)

        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (900, 100), (0, 0, 0), -1)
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
        target = state.get("target_horizontal")
        target_text = "none" if target is None else f"{target:.2f}"
        line3 = (
            f"face_emotion={state['face_emotion']}  eye_contact={state['eye_contact']}  "
            f"target_x={target_text}"
        )
        cv2.putText(annotated, line1, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1)
        cv2.putText(annotated, line2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 1)
        cv2.putText(annotated, line3, (10, 75), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 200, 255), 1)
        quality = max(35, min(95, int(self.config.get("jpeg_quality", 78))))
        ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("failed to encode annotated camera frame")
        return encoded.tobytes()

    def read(self) -> tuple[dict, bytes]:
        if self.capture is None:
            raise RuntimeError("camera is not open")
        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"camera {self.device!r} returned an empty frame")
        frame = self._orient(frame)
        legacy = self.legacy
        cv2 = self.cv2
        frame_height, frame_width = frame.shape[:2]
        now = time.time()
        raw_timestamp_ms = int((now - self.started_at) * 1000)
        timestamp_ms = max(raw_timestamp_ms, self.last_timestamp_ms + 1)
        self.last_timestamp_ms = timestamp_ms

        # Match bombu_live_demo.py: enqueue the newest frame and consume the
        # most recent completed detection without blocking this visual loop.
        self.yolo_worker.submit(frame)
        persons = []
        for detection in self.yolo_worker.latest_persons():
            bbox = detection["bbox"]
            persons.append({
                "bbox": bbox,
                "area_ratio": legacy.compute_area_ratio(bbox, frame_width, frame_height),
                "conf": detection["conf"],
            })

        primary = self.tracker.update(persons, legacy.AREA_THRESHOLD, now)
        distance_trend = self.tracker.get_distance_trend()
        distance_level = self.tracker.get_distance_level(frame_height)
        person_present = bool(persons)
        is_occluded, _ = self.occlusion.update(frame, person_present, now)

        if self.tracker.identity_version != self.previous_identity_version:
            self.emotion.reset()
            self.eye_contact.reset()
            self.gesture.reset()
            self.previous_identity_version = self.tracker.identity_version

        face_detected = False
        face_emotion = "unknown"
        eye_contact = False
        gesture = "none"
        head_pose = None
        face_bbox = None

        if primary is not None:
            crop_box = legacy.crop_primary_user_region(frame, primary["bbox"])
            cropped_bgr, landmarks = legacy.detect_face_landmarks(
                frame, crop_box, self.face_landmarker, timestamp_ms
            )
            # Keep the original alias and drawing order. The old pipeline drew
            # face landmarks before DeepFace and drew head direction before Pose.
            cropped_display = cropped_bgr
            if landmarks is not None:
                face_detected = True
                legacy.draw_face_landmarks_manual(cropped_display, landmarks)
                crop_h, crop_w = cropped_display.shape[:2]
                x1, y1, x2, y2 = legacy.compute_face_bbox_from_landmarks(
                    landmarks, crop_w, crop_h
                )
                cx1, cy1, _, _ = crop_box
                face_bbox = (cx1 + x1, cy1 + y1, cx1 + x2, cy1 + y2)
                face_emotion = self.emotion.maybe_update(
                    cropped_bgr[y1:y2, x1:x2], now
                )
                eye_contact, head_pose = self.eye_contact.update(
                    landmarks, crop_w, crop_h, now
                )
                if head_pose is not None:
                    cv2.line(cropped_display, head_pose["nose_2d"],
                             head_pose["direction_end_2d"], (0, 220, 255), 2)
            else:
                face_emotion = self.emotion.maybe_update(None, now)
                eye_contact, head_pose = self.eye_contact.update(None, 0, 0, now)

            if is_occluded:
                gesture = "cover_camera"
            else:
                crop_h, crop_w = cropped_display.shape[:2]
                pose = legacy.detect_pose_landmarks(
                    cropped_display, self.pose_landmarker, timestamp_ms
                )
                if pose is not None:
                    legacy.draw_wrist_and_shoulder_manual(cropped_display, pose)
                gesture, _ = self.gesture.update(pose, crop_w, crop_h, now)
        elif is_occluded:
            gesture = "cover_camera"
        else:
            gesture, _ = self.gesture.update(None, 0, 0, now)

        state = legacy.build_vision_state(
            person_present, primary, self.tracker, distance_trend, distance_level,
            face_detected, face_emotion, eye_contact, gesture,
        )
        center_x = None
        if face_bbox is not None:
            center_x = ((face_bbox[0] + face_bbox[2]) * 0.5 / frame_width - 0.5) * 2.0
        state.update({
            "target_horizontal": round(center_x, 3) if center_x is not None else None,
            "lost_for_seconds": (
                round(now - self.tracker.lost_since, 3)
                if self.tracker.lost_since is not None else None
            ),
            "device": str(self.device),
            "recognizer": "legacy_bombu_async_yolov8_mediapipe_deepface",
        })
        stamped = _stamp(state)
        return stamped, self._jpeg(frame, persons, primary, face_bbox, stamped)


def camera_worker(config: dict, output_queue, video_queue, stop_event) -> None:
    if not config["enabled"]:
        put_latest(output_queue, neutral_state())
        stop_event.wait()
        return
    if config["backend"] != "opencv":
        raise ValueError(f"unsupported camera backend: {config['backend']}")
    delay = float(config["reconnect_min_seconds"])
    while not stop_event.is_set():
        adapter = None
        try:
            adapter = OpenCVCameraAdapter(config)
            adapter.open()
            delay = float(config["reconnect_min_seconds"])
            while not stop_event.is_set():
                state, jpeg = adapter.read()
                put_latest(output_queue, state)
                if config.get("share_annotated_frames", True):
                    put_latest(video_queue, (state["meta"]["captured_at"], jpeg))
        except Exception as error:
            put_latest(output_queue, neutral_state(
                "reconnecting", f"{type(error).__name__}: {error}"
            ))
            stop_event.wait(delay)
            delay = min(float(config["reconnect_max_seconds"]), delay * 2.0)
        finally:
            if adapter is not None:
                adapter.close()
