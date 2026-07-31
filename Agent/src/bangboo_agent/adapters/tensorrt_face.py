"""TensorRT replacement for the MediaPipe face detector/landmarker task."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pycuda.driver as cuda
import tensorrt as trt

from .cuda_image import CudaImagePreprocessor


@dataclass
class NormalizedLandmark:
    x: float
    y: float
    z: float
    visibility: float = 1.0
    presence: float = 1.0


class _FixedEngine:
    def __init__(self, path: str | Path, stream):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"failed to deserialize TensorRT engine: {path}")
        self.context = self.engine.create_execution_context()
        self.stream = stream
        self.inputs, self.outputs, self.buffers = [], [], {}
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            shape = tuple(self.engine.get_tensor_shape(name))
            if any(d < 0 for d in shape):
                raise RuntimeError(f"dynamic tensor is not supported here: {name}={shape}")
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            device = cuda.mem_alloc(host.nbytes)
            self.context.set_tensor_address(name, int(device))
            self.buffers[name] = (host, device, shape, dtype)
            target = self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else self.outputs
            target.append(name)

    def __call__(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if set(values) != set(self.inputs):
            raise ValueError(f"expected inputs {self.inputs}, got {sorted(values)}")
        for name, value in values.items():
            host, device, shape, dtype = self.buffers[name]
            array = np.ascontiguousarray(value, dtype=dtype)
            if array.shape != shape:
                raise ValueError(f"expected {name} shape {shape}, got {array.shape}")
            np.copyto(host, array.ravel())
            cuda.memcpy_htod_async(device, host, self.stream)
        return self.execute_preloaded()

    def execute_preloaded(self) -> dict[str, np.ndarray]:
        self.execute_device_only()
        for name in self.outputs:
            host, device, _, _ = self.buffers[name]
            cuda.memcpy_dtoh_async(host, device, self.stream)
        self.stream.synchronize()
        return {
            name: self.buffers[name][0].reshape(self.buffers[name][2]).copy()
            for name in self.outputs
        }

    def execute_device_only(self) -> None:
        if not self.context.execute_async_v3(stream_handle=self.stream.handle):
            raise RuntimeError("TensorRT face execution failed")

    def close(self):
        self.buffers.clear()
        self.context = None
        self.engine = None


def _anchors() -> np.ndarray:
    values = []
    for stride, repeats in ((8, 2), (16, 6)):
        size = 128 // stride
        for y in range(size):
            for x in range(size):
                for _ in range(repeats):
                    values.append(((x + 0.5) / size, (y + 0.5) / size))
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (896, 2):
        raise RuntimeError(f"unexpected BlazeFace anchor shape: {result.shape}")
    return result


class TensorRTFaceLandmarker:
    """MediaPipe-compatible face detector plus 478-landmark TensorRT pipeline."""

    def __init__(self, detector_model: str | Path, landmark_engine: str | Path,
                 min_detection_confidence: float = 0.5,
                 min_presence_confidence: float = 0.5):
        detector_model = Path(detector_model)
        if not detector_model.is_file():
            raise FileNotFoundError(detector_model)
        self.face_detector = None
        self.detector = None
        self.mp = None
        self.detector_backend = (
            "tensorrt" if detector_model.suffix.lower() == ".engine" else "mediapipe"
        )
        if self.detector_backend == "mediapipe":
            import mediapipe as mp
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision as mp_vision
            self.mp = mp
            detector_options = mp_vision.FaceDetectorOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(detector_model)),
                running_mode=mp_vision.RunningMode.IMAGE,
                min_detection_confidence=float(min_detection_confidence),
            )
            self.face_detector = mp_vision.FaceDetector.create_from_options(detector_options)
        cuda.init()
        if cuda.Device.count() < 1:
            raise RuntimeError("TensorRT face requested but no CUDA device is visible")
        self.cuda_context = cuda.Device(0).make_context()
        try:
            self.stream = cuda.Stream()
            if self.detector_backend == "tensorrt":
                self.detector = _FixedEngine(detector_model, self.stream)
                self.anchors = _anchors()
            self.landmarker = _FixedEngine(landmark_engine, self.stream)
            self.preprocessor = CudaImagePreprocessor(self.stream)
            self.min_detection_confidence = float(min_detection_confidence)
            self.min_presence_confidence = float(min_presence_confidence)
        finally:
            self.cuda_context.pop()
        self.closed = False

    @staticmethod
    def _letterbox(rgb: np.ndarray, size: int):
        height, width = rgb.shape[:2]
        scale = min(size / width, size / height)
        rw, rh = max(1, round(width * scale)), max(1, round(height * scale))
        resized = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
        px, py = (size - rw) // 2, (size - rh) // 2
        canvas = np.full((size, size, 3), 128, dtype=np.uint8)
        canvas[py:py + rh, px:px + rw] = resized
        return canvas, scale, px, py

    def _trt_detection(self, rgb: np.ndarray):
        image_h, image_w = rgb.shape[:2]
        input_name = self.detector.inputs[0]
        _host, input_device, shape, dtype = self.detector.buffers[input_name]
        if shape != (1, 128, 128, 3) or dtype != np.dtype(np.float32):
            raise RuntimeError(f"unexpected BlazeFace input: {shape} {dtype}")
        scale, px, py = self.preprocessor.letterbox(
            rgb,
            input_device,
            width=128,
            height=128,
            fill=128.0,
            value_scale=1.0 / 127.5,
            value_bias=-1.0,
        )
        self.detector.execute_device_only()
        _rh, regressors_device, regressors_shape, _rd = self.detector.buffers[
            "regressors"
        ]
        _lh, logits_device, logits_shape, _ld = self.detector.buffers[
            "classificators"
        ]
        if regressors_shape != (1, 896, 16) or logits_shape != (1, 896, 1):
            raise RuntimeError(
                f"unexpected BlazeFace outputs: {regressors_shape} {logits_shape}"
            )
        index, score, raw = self.preprocessor.argmax_gather(
            logits_device,
            regressors_device,
            count=896,
            dimensions=16,
        )
        if score < self.min_detection_confidence:
            return None
        center_x = (self.anchors[index, 0] + raw[0] / 128.0) * 128.0
        center_y = (self.anchors[index, 1] + raw[1] / 128.0) * 128.0
        width = max(1.0, float(raw[2]))
        height = max(1.0, float(raw[3]))
        bbox = (
            (center_x - width / 2 - px) / scale,
            (center_y - height / 2 - py) / scale,
            width / scale,
            height / scale,
        )
        keypoints = []
        for keypoint in range(6):
            offset = 4 + keypoint * 2
            x = (self.anchors[index, 0] + raw[offset] / 128.0) * 128.0
            y = (self.anchors[index, 1] + raw[offset + 1] / 128.0) * 128.0
            keypoints.append(((x - px) / scale / image_w, (y - py) / scale / image_h))
        return bbox, keypoints, score

    def _cpu_detection(self, rgb: np.ndarray):
        image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        result = self.face_detector.detect(image)
        if not result.detections:
            return None
        detection = result.detections[0]
        box = detection.bounding_box
        bbox = (float(box.origin_x), float(box.origin_y), float(box.width), float(box.height))
        keypoints = [(float(point.x), float(point.y)) for point in detection.keypoints]
        score = float(detection.categories[0].score) if detection.categories else 1.0
        return bbox, keypoints, score

    def detection(self, rgb: np.ndarray):
        return self._trt_detection(rgb) if self.detector is not None else self._cpu_detection(rgb)

    def _face_roi(self, rgb: np.ndarray):
        detection = self.detection(rgb)
        if detection is None:
            return None
        bbox, keypoints, _score = detection
        image_h, image_w = rgb.shape[:2]
        x, y, width, height = bbox
        cx, cy = x + width / 2, y + height / 2
        side = max(width, height) * 1.5
        angle = 0.0
        if len(keypoints) >= 2:
            first, second = keypoints[0], keypoints[1]
            dx = (second[0] - first[0]) * image_w
            dy = (second[1] - first[1]) * image_h
            angle = float(np.arctan2(dy, dx))
            if angle > np.pi / 2:
                angle -= np.pi
            elif angle < -np.pi / 2:
                angle += np.pi
        x_axis = np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float32)
        y_axis = np.asarray([-np.sin(angle), np.cos(angle)], dtype=np.float32)
        center = np.asarray([cx, cy], dtype=np.float32)
        source = np.asarray([
            center - x_axis * side / 2 - y_axis * side / 2,
            center + x_axis * side / 2 - y_axis * side / 2,
            center - x_axis * side / 2 + y_axis * side / 2,
        ], dtype=np.float32)
        target = np.asarray([[0, 0], [255, 0], [0, 255]], dtype=np.float32)
        matrix = cv2.getAffineTransform(source, target)
        inverse = cv2.invertAffineTransform(matrix)
        return inverse, side

    def _detect_rgb(self, rgb: np.ndarray):
        roi = self._face_roi(rgb)
        if roi is None:
            return SimpleNamespace(face_landmarks=[])
        inverse, side = roi
        input_name = self.landmarker.inputs[0]
        _host, input_device, shape, dtype = self.landmarker.buffers[input_name]
        if shape != (1, 256, 256, 3) or dtype != np.dtype(np.float32):
            raise RuntimeError(f"unexpected face-landmark input: {shape} {dtype}")
        self.preprocessor.affine(
            rgb,
            input_device,
            width=256,
            height=256,
            inverse_matrix=inverse,
            value_scale=1.0 / 255.0,
        )
        output = self.landmarker.execute_preloaded()
        # Identity_1 is the face-presence logit; Identity_2 is a different scalar.
        presence_logit = float(output["Identity_1"].reshape(-1)[0])
        presence = 1.0 / (1.0 + np.exp(-np.clip(presence_logit, -80.0, 80.0)))
        if presence < self.min_presence_confidence:
            return SimpleNamespace(face_landmarks=[])
        raw = output["Identity"].reshape(478, 3)
        image_h, image_w = rgb.shape[:2]
        xy = np.c_[raw[:, :2], np.ones(len(raw), dtype=np.float32)] @ inverse.T
        landmarks = [
            NormalizedLandmark(
                x=float(point[0] / image_w),
                y=float(point[1] / image_h),
                z=float(source[2] * side / (256.0 * image_w)),
                presence=presence,
            )
            for point, source in zip(xy, raw)
        ]
        return SimpleNamespace(face_landmarks=[landmarks])

    def detect(self, image):
        self.cuda_context.push()
        try:
            return self._detect_rgb(np.asarray(image.numpy_view()))
        finally:
            self.cuda_context.pop()

    def detect_for_video(self, image, _timestamp_ms: int):
        return self.detect(image)

    def close(self):
        if not self.closed:
            self.closed = True
            self.cuda_context.push()
            try:
                self.preprocessor.close()
                if self.detector is not None:
                    self.detector.close()
                    self.detector = None
                self.landmarker.close()
                self.landmarker = None
                self.stream = None
            finally:
                self.cuda_context.pop()
            self.cuda_context.detach()
            if self.face_detector is not None:
                self.face_detector.close()
                self.face_detector = None
