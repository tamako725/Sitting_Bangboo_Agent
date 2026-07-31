"""TensorRT replacement for MediaPipe's canned hand gesture recognizer."""
from __future__ import annotations
from dataclasses import dataclass
import math
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import pycuda.driver as cuda
from .cuda_image import CudaImagePreprocessor
from .tensorrt_face import _FixedEngine

_GESTURE_LABELS = ("None", "Closed_Fist", "Open_Palm", "Pointing_Up", "Thumb_Down", "Thumb_Up", "Victory", "ILoveYou")

@dataclass
class GestureCategory:
    category_name: str
    score: float
    index: int

def _palm_anchors() -> np.ndarray:
    values = []
    for stride, repeats in ((8, 2), (16, 6)):
        size = 192 // stride
        for y in range(size):
            for x in range(size):
                for _ in range(repeats):
                    values.append(((x + 0.5) / size, (y + 0.5) / size))
    anchors = np.asarray(values, dtype=np.float32)
    if anchors.shape != (2016, 2):
        raise RuntimeError(f"unexpected BlazePalm anchor shape: {anchors.shape}")
    return anchors

def _normalize_object_landmarks(landmarks: np.ndarray, *, rotation: float = 0.0,
                                image_size: tuple[int, int] | None = None) -> np.ndarray:
    """Match MediaPipe object normalization for the gesture embedder."""
    points = np.asarray(landmarks, dtype=np.float32).copy()
    if image_size is not None:
        width, height = image_size
        max_dim = float(max(width, height))
        points[:, 0] = (points[:, 0] - 0.5) * (width / max_dim) + 0.5
        points[:, 1] = (points[:, 1] - 0.5) * (height / max_dim) + 0.5
    cos_rotation = math.cos(rotation)
    sin_rotation = math.sin(-rotation)
    centered_xy = points[:, :2] - 0.5
    points[:, 0] = centered_xy[:, 0] * cos_rotation - centered_xy[:, 1] * sin_rotation + 0.5
    points[:, 1] = centered_xy[:, 1] * cos_rotation + centered_xy[:, 0] * sin_rotation + 0.5
    points -= points[0]
    scale = max(float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1]))) + 1e-5
    return (points / scale).astype(np.float32)

class TensorRTGestureRecognizer:
    """MediaPipe-compatible one-hand canned gesture TensorRT pipeline."""
    def __init__(self, detector_engine: str | Path, landmarker_engine: str | Path,
                 embedder_engine: str | Path, classifier_engine: str | Path,
                 min_detection_confidence: float = 0.5,
                 min_presence_confidence: float = 0.5):
        cuda.init()
        if cuda.Device.count() < 1:
            raise RuntimeError("TensorRT gesture requested but no CUDA device is visible")
        self.cuda_context = cuda.Device(0).make_context()
        try:
            self.stream = cuda.Stream()
            self.detector = _FixedEngine(detector_engine, self.stream)
            self.landmarker = _FixedEngine(landmarker_engine, self.stream)
            self.embedder = _FixedEngine(embedder_engine, self.stream)
            self.classifier = _FixedEngine(classifier_engine, self.stream)
            self.preprocessor = CudaImagePreprocessor(self.stream)
        finally:
            self.cuda_context.pop()
        self.anchors = _palm_anchors()
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_presence_confidence = float(min_presence_confidence)
        self.closed = False

    @staticmethod
    def _letterbox(rgb: np.ndarray, size: int = 192):
        height, width = rgb.shape[:2]
        scale = min(size / width, size / height)
        rw, rh = max(1, round(width * scale)), max(1, round(height * scale))
        resized = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
        px, py = (size - rw) // 2, (size - rh) // 2
        canvas = np.full((size, size, 3), 128, dtype=np.uint8)
        canvas[py:py + rh, px:px + rw] = resized
        return canvas, scale, px, py

    def _palm_detection(self, rgb: np.ndarray):
        input_name = self.detector.inputs[0]
        _host, input_device, shape, dtype = self.detector.buffers[input_name]
        if shape != (1, 192, 192, 3) or dtype != np.dtype(np.float32):
            raise RuntimeError(f"unexpected BlazePalm input: {shape} {dtype}")
        scale, px, py = self.preprocessor.letterbox(
            rgb,
            input_device,
            width=192,
            height=192,
            fill=128.0,
            value_scale=1.0 / 255.0,
            value_bias=0.0,
        )
        self.detector.execute_device_only()
        _rh, regressors_device, regressors_shape, _rd = self.detector.buffers[
            "Identity"
        ]
        _lh, logits_device, logits_shape, _ld = self.detector.buffers[
            "Identity_1"
        ]
        if regressors_shape != (1, 2016, 18) or logits_shape != (1, 2016, 1):
            raise RuntimeError(
                f"unexpected BlazePalm outputs: {regressors_shape} {logits_shape}"
            )
        index, score, raw = self.preprocessor.argmax_gather(
            logits_device,
            regressors_device,
            count=2016,
            dimensions=18,
        )
        if score < self.min_detection_confidence:
            return None
        center_x = (self.anchors[index, 0] + raw[0] / 192.0) * 192.0
        center_y = (self.anchors[index, 1] + raw[1] / 192.0) * 192.0
        width, height = max(1.0, float(raw[2])), max(1.0, float(raw[3]))
        bbox = ((center_x - width / 2 - px) / scale, (center_y - height / 2 - py) / scale,
                width / scale, height / scale)
        keypoints = []
        for keypoint in range(7):
            offset = 4 + keypoint * 2
            x = (self.anchors[index, 0] + raw[offset] / 192.0) * 192.0
            y = (self.anchors[index, 1] + raw[offset + 1] / 192.0) * 192.0
            keypoints.append(np.asarray([(x - px) / scale, (y - py) / scale]))
        return bbox, keypoints, score

    def _hand_roi(self, rgb: np.ndarray):
        detection = self._palm_detection(rgb)
        if detection is None:
            return None
        (x, y, width, height), keypoints, score = detection
        delta = keypoints[2] - keypoints[0]
        angle = math.atan2(float(delta[1]), float(delta[0])) + math.pi / 2
        side = max(width, height) * 2.8
        x_axis = np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float32)
        y_axis = np.asarray([-math.sin(angle), math.cos(angle)], dtype=np.float32)
        center = np.asarray([x + width / 2, y + height / 2], dtype=np.float32)
        source = np.asarray([center - x_axis * side / 2 - y_axis * side / 2,
                             center + x_axis * side / 2 - y_axis * side / 2,
                             center - x_axis * side / 2 + y_axis * side / 2], dtype=np.float32)
        matrix = cv2.getAffineTransform(source, np.asarray([[0, 0], [223, 0], [0, 223]], dtype=np.float32))
        inverse = cv2.invertAffineTransform(matrix)
        return inverse, side, angle, score

    def _recognize_rgb(self, rgb: np.ndarray):
        roi = self._hand_roi(rgb)
        if roi is None:
            return SimpleNamespace(gestures=[], handedness=[], hand_landmarks=[])
        inverse, side, angle, _score = roi
        input_name = self.landmarker.inputs[0]
        _host, input_device, shape, dtype = self.landmarker.buffers[input_name]
        if shape != (1, 224, 224, 3) or dtype != np.dtype(np.float32):
            raise RuntimeError(f"unexpected hand-landmark input: {shape} {dtype}")
        self.preprocessor.affine(
            rgb,
            input_device,
            width=224,
            height=224,
            inverse_matrix=inverse,
            value_scale=1.0 / 255.0,
        )
        output = self.landmarker.execute_preloaded()
        presence = float(output["Identity_1"].reshape(-1)[0])
        if presence < self.min_presence_confidence:
            return SimpleNamespace(gestures=[], handedness=[], hand_landmarks=[])
        crop_landmarks = output["Identity"].reshape(21, 3)
        world_landmarks = output["Identity_3"].reshape(21, 3)
        handedness_score = float(output["Identity_2"].reshape(-1)[0])
        image_h, image_w = rgb.shape[:2]
        xy = np.c_[crop_landmarks[:, :2], np.ones(21, dtype=np.float32)] @ inverse.T
        image_landmarks = np.c_[
            xy[:, 0] / image_w,
            xy[:, 1] / image_h,
            crop_landmarks[:, 2] / 224.0 * side / image_w,
        ].astype(np.float32)
        normalized_hand = _normalize_object_landmarks(
            image_landmarks, rotation=angle, image_size=(image_w, image_h))
        normalized_world = _normalize_object_landmarks(world_landmarks, rotation=angle)

        def classify(hand: np.ndarray, world_hand: np.ndarray) -> np.ndarray:
            embedding = self.embedder({"hand": hand[None], "world_hand": world_hand[None],
                                       "handedness": np.asarray([[handedness_score]], dtype=np.float32)})["Identity"]
            return self.classifier({"hand_embedding": embedding})["Identity"][0]

        scores = classify(normalized_hand, normalized_world)
        index = int(np.argmax(scores))
        if index == 0:
            rotation = np.asarray([[math.cos(angle), -math.sin(angle)],
                                   [math.sin(angle), math.cos(angle)]], dtype=np.float32)
            directional_world = np.c_[world_landmarks[:, :2] @ rotation.T,
                                      world_landmarks[:, 2]].astype(np.float32)
            directional_scores = classify(image_landmarks, directional_world)
            directional_index = int(np.argmax(directional_scores))
            if directional_index != 0:
                scores, index = directional_scores, directional_index
        category = GestureCategory(_GESTURE_LABELS[index], float(scores[index]), index)
        landmarks = [SimpleNamespace(x=float(point[0] / image_w), y=float(point[1] / image_h),
                                     z=float(source[2] * side / (224.0 * image_w)),
                                     visibility=1.0, presence=presence)
                     for point, source in zip(xy, crop_landmarks)]
        handed_label = "Right" if handedness_score >= 0.5 else "Left"
        handed_category = GestureCategory(handed_label,
                                           handedness_score if handed_label == "Right" else 1.0 - handedness_score,
                                           1 if handed_label == "Right" else 0)
        return SimpleNamespace(gestures=[[category]], handedness=[[handed_category]], hand_landmarks=[landmarks])

    def recognize(self, image):
        self.cuda_context.push()
        try:
            return self._recognize_rgb(np.asarray(image.numpy_view()))
        finally:
            self.cuda_context.pop()

    def recognize_for_video(self, image, _timestamp_ms: int):
        return self.recognize(image)

    def close(self):
        if self.closed:
            return
        self.closed = True; self.cuda_context.push()
        try:
            self.preprocessor.close()
            for name in ("detector", "landmarker", "embedder", "classifier"):
                getattr(self, name).close(); setattr(self, name, None)
            self.stream = None
        finally:
            self.cuda_context.pop()
        self.cuda_context.detach()
