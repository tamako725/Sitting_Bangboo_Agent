"""TensorRT YOLOv8 person detector for NVIDIA Jetson.

The module intentionally has no Agent imports so it can remain isolated in the
existing single-slot vision worker process.  It accepts BGR OpenCV frames and
returns the same ``bbox``/``conf`` dictionaries as the CPU Ultralytics path.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pycuda.driver as cuda
import tensorrt as trt


class TensorRTYolo:
    """Fixed-shape FP16 TensorRT engine wrapper with CPU NMS."""

    def __init__(self, engine_path: str, confidence: float, image_size: int):
        path = Path(engine_path)
        if not path.is_file():
            raise FileNotFoundError(f"TensorRT engine not found: {path}")

        cuda.init()
        if cuda.Device.count() < 1:
            raise RuntimeError("TensorRT YOLO requested but no CUDA device is visible")
        self.cuda_context = cuda.Device(0).make_context()
        self.stream = cuda.Stream()
        self.confidence = float(confidence)
        self.image_size = int(image_size)

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"failed to deserialize TensorRT engine: {path}")
        self.context = self.engine.create_execution_context()

        inputs = []
        outputs = []
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            mode = self.engine.get_tensor_mode(name)
            (inputs if mode == trt.TensorIOMode.INPUT else outputs).append(name)
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(
                f"expected one TensorRT input/output, got {inputs=} {outputs=}"
            )
        self.input_name = inputs[0]
        self.output_name = outputs[0]
        input_shape = tuple(self.engine.get_tensor_shape(self.input_name))
        output_shape = tuple(self.engine.get_tensor_shape(self.output_name))
        if input_shape != (1, 3, self.image_size, self.image_size):
            raise RuntimeError(f"unexpected TensorRT input shape: {input_shape}")

        self.input_host = cuda.pagelocked_empty(
            int(np.prod(input_shape)), dtype=np.float32
        )
        self.output_host = cuda.pagelocked_empty(
            int(np.prod(output_shape)), dtype=np.float32
        )
        self.output_shape = output_shape
        self.input_device = cuda.mem_alloc(self.input_host.nbytes)
        self.output_device = cuda.mem_alloc(self.output_host.nbytes)
        self.context.set_tensor_address(self.input_name, int(self.input_device))
        self.context.set_tensor_address(self.output_name, int(self.output_device))

    def _preprocess(self, frame: np.ndarray):
        height, width = frame.shape[:2]
        scale = min(self.image_size / width, self.image_size / height)
        resized_width = int(round(width * scale))
        resized_height = int(round(height * scale))
        resized = cv2.resize(
            frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
        )
        pad_x = (self.image_size - resized_width) // 2
        pad_y = (self.image_size - resized_height) // 2
        canvas = np.full(
            (self.image_size, self.image_size, 3), 114, dtype=np.uint8
        )
        canvas[pad_y:pad_y + resized_height, pad_x:pad_x + resized_width] = resized
        tensor = canvas[:, :, ::-1].transpose(2, 0, 1)
        tensor = np.ascontiguousarray(tensor, dtype=np.float32) / 255.0
        np.copyto(self.input_host, tensor.ravel())
        return scale, pad_x, pad_y, width, height

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float = 0.45):
        if len(boxes) == 0:
            return []
        x1, y1, x2, y2 = boxes.T
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size:
            index = int(order[0])
            keep.append(index)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(x1[index], x1[rest])
            yy1 = np.maximum(y1[index], y1[rest])
            xx2 = np.minimum(x2[index], x2[rest])
            yy2 = np.minimum(y2[index], y2[rest])
            intersection = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            union = areas[index] + areas[rest] - intersection
            iou = intersection / np.maximum(union, 1e-9)
            order = rest[iou <= threshold]
        return keep

    def __call__(self, frame: np.ndarray) -> list[dict]:
        scale, pad_x, pad_y, width, height = self._preprocess(frame)
        cuda.memcpy_htod_async(self.input_device, self.input_host, self.stream)
        if not self.context.execute_async_v3(stream_handle=self.stream.handle):
            raise RuntimeError("TensorRT YOLO execution failed")
        cuda.memcpy_dtoh_async(self.output_host, self.output_device, self.stream)
        self.stream.synchronize()

        prediction = self.output_host.reshape(self.output_shape)[0]
        scores = prediction[4]
        selected = scores >= self.confidence
        if not np.any(selected):
            return []
        xywh = prediction[:4, selected].T
        scores = scores[selected]
        boxes = np.empty_like(xywh)
        boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
        boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
        boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
        boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2

        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
        return [
            {"bbox": tuple(float(value) for value in boxes[index]),
             "conf": float(scores[index])}
            for index in self._nms(boxes, scores)
        ]

    def __del__(self):
        context = getattr(self, "cuda_context", None)
        if context is not None:
            try:
                context.pop()
            except Exception:
                pass


class TensorRTClassifier:
    """Fixed-shape TensorRT classifier used by lightweight vision models."""

    def __init__(self, engine_path: str, input_shape: tuple[int, ...]):
        path = Path(engine_path)
        if not path.is_file():
            raise FileNotFoundError(f"TensorRT engine not found: {path}")
        cuda.init()
        if cuda.Device.count() < 1:
            raise RuntimeError("TensorRT classifier requested but no CUDA device is visible")
        self.cuda_context = cuda.Device(0).make_context()
        self.stream = cuda.Stream()
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"failed to deserialize TensorRT engine: {path}")
        self.context = self.engine.create_execution_context()
        inputs, outputs = [], []
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            mode = self.engine.get_tensor_mode(name)
            (inputs if mode == trt.TensorIOMode.INPUT else outputs).append(name)
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(f"expected one classifier input/output, got {inputs=} {outputs=}")
        self.input_name, self.output_name = inputs[0], outputs[0]
        self.input_shape = tuple(input_shape)
        if any(dimension < 0 for dimension in self.engine.get_tensor_shape(self.input_name)):
            if not self.context.set_input_shape(self.input_name, self.input_shape):
                raise RuntimeError(f"failed to set TensorRT input shape: {self.input_shape}")
        actual_input_shape = tuple(self.context.get_tensor_shape(self.input_name))
        self.output_shape = tuple(self.context.get_tensor_shape(self.output_name))
        if actual_input_shape != self.input_shape:
            raise RuntimeError(f"unexpected TensorRT input shape: {actual_input_shape}")
        self.input_host = cuda.pagelocked_empty(int(np.prod(self.input_shape)), np.float32)
        self.output_host = cuda.pagelocked_empty(int(np.prod(self.output_shape)), np.float32)
        self.input_device = cuda.mem_alloc(self.input_host.nbytes)
        self.output_device = cuda.mem_alloc(self.output_host.nbytes)
        self.context.set_tensor_address(self.input_name, int(self.input_device))
        self.context.set_tensor_address(self.output_name, int(self.output_device))
        self.cuda_context.pop()

    def __call__(self, tensor: np.ndarray) -> np.ndarray:
        value = np.ascontiguousarray(tensor, dtype=np.float32)
        if value.shape != self.input_shape:
            raise ValueError(f"expected classifier input {self.input_shape}, got {value.shape}")
        self.cuda_context.push()
        try:
            np.copyto(self.input_host, value.ravel())
            cuda.memcpy_htod_async(self.input_device, self.input_host, self.stream)
            if not self.context.execute_async_v3(stream_handle=self.stream.handle):
                raise RuntimeError("TensorRT classifier execution failed")
            cuda.memcpy_dtoh_async(self.output_host, self.output_device, self.stream)
            self.stream.synchronize()
            return self.output_host.reshape(self.output_shape).copy()
        finally:
            self.cuda_context.pop()

    def close(self):
        context = getattr(self, "cuda_context", None)
        if context is None:
            return
        context.push()
        try:
            self.input_device = None
            self.output_device = None
            self.input_host = None
            self.output_host = None
            self.context = None
            self.engine = None
            self.runtime = None
            self.stream = None
        finally:
            context.pop()
        context.detach()
        self.cuda_context = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
