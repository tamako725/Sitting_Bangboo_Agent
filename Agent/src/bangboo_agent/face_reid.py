from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
import math
import threading
from typing import Any, Callable, Mapping


SFACE_PIPELINE = "sface_2021dec_v1"
ARCFACE_PIPELINE = "insightface_buffalo_l_arcface_r50_v1"


@dataclass(frozen=True)
class _Request:
    request_id: int
    generation: int
    face_crop: Any
    eye_points: Any
    context: dict[str, Any]


@dataclass(frozen=True)
class FaceReidResult:
    request_id: int
    generation: int
    embeddings: dict[str, list[float]]
    context: dict[str, Any]
    error: str | None = None


class LocalBuffaloLExtractor:
    """InsightFace buffalo_l inference that is forbidden from downloading models."""

    REQUIRED_MODELS = ("det_10g.onnx", "w600k_r50.onnx")

    def __init__(
        self,
        model_dir: str | Path,
        *,
        providers: list[str] | tuple[str, ...] | None = None,
        detection_size: int = 640,
    ):
        self.model_dir = Path(model_dir).expanduser().resolve()
        missing = [
            str(self.model_dir / name)
            for name in self.REQUIRED_MODELS
            if not (self.model_dir / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "local InsightFace buffalo_l model is incomplete; automatic "
                f"downloads are disabled; missing: {', '.join(missing)}"
            )

        try:
            from insightface.app import FaceAnalysis
        except ImportError as error:
            raise RuntimeError(
                "InsightFace is unavailable; install the local insightface runtime"
            ) from error

        selected_providers = list(
            providers or ("CUDAExecutionProvider", "CPUExecutionProvider")
        )
        # FaceAnalysis resolves <root>/models/<name>.  All required files were
        # checked before construction, so it never needs its download path.
        root = self.model_dir.parent.parent
        self._application = FaceAnalysis(
            name=self.model_dir.name,
            root=str(root),
            allowed_modules=["detection", "recognition"],
            providers=selected_providers,
        )
        ctx_id = 0 if "CUDAExecutionProvider" in selected_providers else -1
        self._application.prepare(
            ctx_id=ctx_id,
            det_size=(int(detection_size), int(detection_size)),
        )

    def extract(self, face_crop_bgr, eye_points=None):
        del eye_points  # buffalo_l performs its own five-point alignment.
        if face_crop_bgr is None or face_crop_bgr.size == 0:
            return None
        import cv2

        height, width = face_crop_bgr.shape[:2]
        pad_x = max(24, int(round(width * 0.45)))
        pad_y = max(24, int(round(height * 0.45)))
        padded = cv2.copyMakeBorder(
            face_crop_bgr,
            pad_y,
            pad_y,
            pad_x,
            pad_x,
            cv2.BORDER_REFLECT_101,
        )
        faces = self._application.get(padded)
        if not faces:
            return None
        padded_height, padded_width = padded.shape[:2]

        def primary_score(candidate) -> tuple[float, float, float]:
            x1, y1, x2, y2 = (float(value) for value in candidate.bbox)
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            center_x = (x1 + x2) * 0.5
            center_y = (y1 + y2) * 0.5
            distance = math.hypot(
                (center_x - padded_width * 0.5) / max(1.0, padded_width),
                (center_y - padded_height * 0.5) / max(1.0, padded_height),
            )
            confidence = float(getattr(candidate, "det_score", 0.0))
            # Prefer the centred, confident face; area is a stable tie-breaker.
            return (confidence - distance, area, confidence)

        face = max(faces, key=primary_score)
        embedding = getattr(face, "normed_embedding", None)
        if embedding is None:
            return None
        vector = [float(value) for value in embedding]
        if not vector or not all(math.isfinite(value) for value in vector):
            return None
        return vector


class AsyncFaceReidentifier:
    """Run SFace and ArcFace serially off the camera thread.

    The request queue is single-slot and inference uses exactly one worker.  A
    monotonically increasing request id plus the track generation prevents a
    result from an old face/old frame being consumed after the camera moved on.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        sface_extractor=None,
        arcface_extractor=None,
        arcface_factory: Callable[..., Any] = LocalBuffaloLExtractor,
    ):
        self.sface_pipeline = str(config.get("sface_pipeline", SFACE_PIPELINE))
        self.arcface_pipeline = str(config.get("arcface_pipeline", ARCFACE_PIPELINE))

        if sface_extractor is None:
            from .legacy_vision import FaceEmbeddingExtractor

            sface_extractor = FaceEmbeddingExtractor(
                model_name=str(config.get("recognition_model", "SFace")),
                fallback_detector=str(config.get("fallback_detector", "centerface")),
            )
        if arcface_extractor is None:
            model_dir = config.get("arcface_model_dir")
            if model_dir is None:
                raise ValueError("dual face recognition requires arcface_model_dir")
            arcface_extractor = arcface_factory(
                model_dir,
                providers=list(
                    config.get(
                        "recognition_providers",
                        ("CUDAExecutionProvider", "CPUExecutionProvider"),
                    )
                ),
                detection_size=int(config.get("arcface_detection_size", 640)),
            )

        self._sface = sface_extractor
        self._arcface = arcface_extractor
        self._requests: Queue[_Request | None] = Queue(maxsize=1)
        self._results: Queue[FaceReidResult] = Queue(maxsize=1)
        self._lock = threading.Lock()
        self._latest_request_id = 0
        self._latest_generation: int | None = None
        self._outstanding = False
        self._closed = False
        self._thread = threading.Thread(
            target=self._run,
            name="bangboo-face-reid",
            daemon=True,
        )
        self._thread.start()

    def submit(
        self,
        face_crop_bgr,
        *,
        eye_points=None,
        generation: int,
        context: Mapping[str, Any] | None = None,
    ) -> int:
        if self._closed:
            raise RuntimeError("face reidentifier is closed")
        with self._lock:
            if self._outstanding and self._latest_generation == int(generation):
                return self._latest_request_id
            self._latest_request_id += 1
            request_id = self._latest_request_id
            self._latest_generation = int(generation)
            self._outstanding = True
        request = _Request(
            request_id=request_id,
            generation=int(generation),
            face_crop=face_crop_bgr.copy(),
            eye_points=eye_points,
            context=dict(context or {}),
        )
        try:
            self._requests.put_nowait(request)
        except Full:
            try:
                self._requests.get_nowait()
            except Empty:
                pass
            try:
                self._requests.put_nowait(request)
            except Full:
                pass
        return request_id

    def _is_current(self, request: _Request) -> bool:
        with self._lock:
            return (
                request.request_id == self._latest_request_id
                and request.generation == self._latest_generation
                and not self._closed
            )

    @staticmethod
    def _vector(value) -> list[float] | None:
        if value is None:
            return None
        vector = [float(item) for item in value]
        if not vector or not all(math.isfinite(item) for item in vector):
            return None
        return vector

    def _put_result(self, result: FaceReidResult) -> None:
        try:
            self._results.put_nowait(result)
        except Full:
            try:
                self._results.get_nowait()
            except Empty:
                pass
            try:
                self._results.put_nowait(result)
            except Full:
                pass

    def _run(self) -> None:
        while True:
            request = self._requests.get()
            if request is None:
                return
            if not self._is_current(request):
                continue
            embeddings: dict[str, list[float]] = {}
            errors: list[str] = []
            try:
                sface = self._vector(
                    self._sface.extract(
                        request.face_crop,
                        eye_points=request.eye_points,
                    )
                )
                if sface is not None:
                    embeddings[self.sface_pipeline] = sface
            except Exception as error:
                errors.append(f"sface: {type(error).__name__}: {error}")
            if not self._is_current(request):
                continue
            try:
                arcface = self._vector(
                    self._arcface.extract(
                        request.face_crop,
                        eye_points=request.eye_points,
                    )
                )
                if arcface is not None:
                    embeddings[self.arcface_pipeline] = arcface
            except Exception as error:
                errors.append(f"arcface: {type(error).__name__}: {error}")
            result = FaceReidResult(
                request.request_id,
                request.generation,
                embeddings,
                request.context,
                "; ".join(errors) or None,
            )
            if self._is_current(request):
                self._put_result(result)

    def poll(self, generation: int) -> FaceReidResult | None:
        latest = None
        while True:
            try:
                candidate = self._results.get_nowait()
            except Empty:
                break
            latest = candidate
        if latest is None:
            return None
        with self._lock:
            current = (
                latest.request_id == self._latest_request_id
                and latest.generation == self._latest_generation
                and latest.generation == int(generation)
            )
            if current:
                self._outstanding = False
        return latest if current else None

    def close(self) -> None:
        if self._closed:
            return
        with self._lock:
            self._closed = True
        try:
            self._requests.put_nowait(None)
        except Full:
            try:
                self._requests.get_nowait()
            except Empty:
                pass
            try:
                self._requests.put_nowait(None)
            except Full:
                pass
        self._thread.join(timeout=5.0)
