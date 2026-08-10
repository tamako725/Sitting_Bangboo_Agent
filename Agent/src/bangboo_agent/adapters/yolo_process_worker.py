"""Standalone YOLO worker for the legacy Bombu visual pipeline.

The worker deliberately imports no Agent modules. Keeping PyTorch inference
outside the MediaPipe/TensorFlow process matches the original live demo and
prevents a slow detector from blocking camera acquisition.
"""

from __future__ import annotations

import pickle
from pathlib import Path
import struct
import sys


def _read_exact(stream, size: int) -> bytes | None:
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return bytes(data)


def _read_message(stream):
    header = _read_exact(stream, 4)
    if header is None:
        return None
    (size,) = struct.unpack("!I", header)
    payload = _read_exact(stream, size)
    return None if payload is None else pickle.loads(payload)


def _write_message(stream, value) -> None:
    payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("!I", len(payload)))
    stream.write(payload)
    stream.flush()


def _run_tensorrt(model_name: str, confidence: float, inference_imgsz: int) -> None:
    from tensorrt_yolo import TensorRTYolo

    detector = TensorRTYolo(model_name, confidence, inference_imgsz)
    print(
        f"YOLO backend=tensorrt engine={model_name} device=Orin",
        file=sys.stderr,
        flush=True,
    )
    try:
        while True:
            frame = _read_message(sys.stdin.buffer)
            if frame is None:
                return
            _write_message(sys.stdout.buffer, detector(frame))
    finally:
        detector.close()


def run(model_name: str, confidence: float, inference_imgsz: int) -> None:
    if Path(model_name).suffix == ".engine":
        _run_tensorrt(model_name, confidence, inference_imgsz)
        return

    from ultralytics import YOLO

    torch.set_num_threads(max(1, int(cpu_threads)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    model = YOLO(model_name)
    while True:
        frame = _read_message(sys.stdin.buffer)
        if frame is None:
            return
        results = model(
            frame,
            classes=[0],
            conf=confidence,
            verbose=False,
            device="cpu",
            imgsz=inference_imgsz,
        )
        persons = []
        for box in results[0].boxes:
            persons.append({
                "bbox": tuple(float(value) for value in box.xyxy[0].tolist()),
                "conf": float(box.conf[0].item()),
            })
        _write_message(sys.stdout.buffer, persons)


if __name__ == "__main__":
    if len(sys.argv) not in {4, 5}:
        raise SystemExit(
            "usage: yolo_process_worker.py MODEL CONFIDENCE INFERENCE_IMGSZ [CPU_THREADS]"
        )
    run(
        sys.argv[1],
        float(sys.argv[2]),
        int(sys.argv[3]),
        int(sys.argv[4]) if len(sys.argv) == 5 else 2,
    )
