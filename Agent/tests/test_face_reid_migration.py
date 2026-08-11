from __future__ import annotations

import json
from pathlib import Path
from queue import Queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from bangboo_agent.adapters.camera import OpenCVCameraAdapter
from bangboo_agent.face_reid import (
    ARCFACE_PIPELINE,
    SFACE_PIPELINE,
    AsyncFaceReidentifier,
    LocalBuffaloLExtractor,
)
from bangboo_agent.profile_service import PUBLIC_RESULT_KEYS, ProfileService
from bangboo_agent.user_library import UserLibrary


def _dual_config(path: Path, **overrides) -> dict:
    values = {
        "path": str(path),
        "enabled": True,
        "friendliness_enabled": True,
        "max_users": 20,
        "match_threshold": 0.593,
        "arcface_nearest_threshold": 0.30,
        "arcface_centroid_threshold": 0.30,
        "arcface_match_margin": 0.08,
        "embeddings_per_user": 5,
        "store_photos": False,
        "enrollment_min_primary_seconds": 30.0,
        "min_face_area_ratio": 0.02,
        "recognition_mode": "dual_migration",
        "sface_pipeline": SFACE_PIPELINE,
        "arcface_pipeline": ARCFACE_PIPELINE,
    }
    values.update(overrides)
    return {"user_library": values}


def _write_legacy_index(root: Path) -> None:
    root.mkdir(parents=True)
    (root / "index.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "revision": 7,
                "users": {
                    "user_keep_me": {
                        "embeddings": [[1.0, 0.0]],
                        "created_at": 10.0,
                        "last_interaction_at": 20.0,
                        "photo_name": None,
                        "slot": 4,
                        "friendliness_score": 4.2,
                        "friendliness_categories": {"intent:praise": 1.2},
                        "cumulative_interaction_seconds": 123.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def test_legacy_index_is_atomically_promoted_without_changing_profile(tmp_path):
    root = tmp_path / "profiles"
    _write_legacy_index(root)

    library = UserLibrary.from_config(_dual_config(root)["user_library"])

    assert list(library.users) == ["user_keep_me"]
    record = library.users["user_keep_me"]
    assert record["embeddings_by_pipeline"] == {SFACE_PIPELINE: [[1.0, 0.0]]}
    assert record["embeddings"] == [[1.0, 0.0]]
    assert record["slot"] == 4
    assert record["friendliness_score"] == 4.2
    assert record["friendliness_categories"] == {"intent:praise": 1.2}
    assert record["cumulative_interaction_seconds"] == 123.0
    persisted = json.loads((root / "index.json").read_text(encoding="utf-8"))
    assert persisted["schema_version"] == 2
    assert persisted["revision"] == 8
    assert not list(root.glob("*.tmp"))

    reloaded = UserLibrary.from_config(_dual_config(root)["user_library"])
    assert reloaded.revision == 8
    assert reloaded.users["user_keep_me"]["embeddings"] == [[1.0, 0.0]]


def test_matching_never_compares_embeddings_across_pipelines(tmp_path):
    library = UserLibrary.from_config(
        _dual_config(tmp_path / "profiles")["user_library"]
    )
    user_id = library.enroll([1.0, 0.0], None, 1.0)
    assert user_id is not None

    result = library.match_structured([1.0, 0.0], pipeline=ARCFACE_PIPELINE)
    assert not result.accepted
    assert result.user_id is None
    assert result.reason == "no_candidates"


def test_arcface_uses_nearest_centroid_and_margin_thresholds(tmp_path):
    library = UserLibrary.from_config(
        _dual_config(tmp_path / "profiles")["user_library"]
    )
    first = library.enroll_embeddings(
        {ARCFACE_PIPELINE: [1.0, 0.0]}, None, 1.0
    )
    second = library.enroll_embeddings(
        {ARCFACE_PIPELINE: [0.95, 0.3122499]}, None, 2.0
    )
    assert first and second

    ambiguous = library.match_structured(
        [1.0, 0.0], pipeline=ARCFACE_PIPELINE
    )
    assert not ambiguous.accepted
    assert ambiguous.reason == "ambiguous_margin"
    assert ambiguous.nearest_distance == pytest.approx(0.0)
    assert ambiguous.margin == pytest.approx(0.05, abs=1e-5)

    library.users[second]["embeddings_by_pipeline"][ARCFACE_PIPELINE] = [[0.0, 1.0]]
    library.users[first]["embeddings_by_pipeline"][ARCFACE_PIPELINE] = [
        [1.0, 0.0],
        [-1.0, 0.0],
    ]
    centroid_rejected = library.match_structured(
        [1.0, 0.0], pipeline=ARCFACE_PIPELINE
    )
    assert not centroid_rejected.accepted
    assert centroid_rejected.reason == "centroid_threshold"


def test_sface_match_lazily_binds_non_conflicting_arcface_to_same_profile(tmp_path):
    root = tmp_path / "profiles"
    _write_legacy_index(root)
    service = ProfileService(_dual_config(root))

    result = service.handle_identity(
        {
            "session_id": "camera:1",
            "sequence": 1,
            "primary_present": True,
            "embeddings": {
                SFACE_PIPELINE: [1.0, 0.0],
                ARCFACE_PIPELINE: [0.0, 1.0],
            },
            "face_area_ratio": 0.05,
            "monotonic_at": 0.0,
            "captured_at": 1000.0,
        }
    )

    assert result["status"] == "recognized"
    assert result["display_label"] == "known04"
    assert set(result) == PUBLIC_RESULT_KEYS
    assert service.user_id == "user_keep_me"
    assert service.library.users["user_keep_me"]["embeddings_by_pipeline"][
        ARCFACE_PIPELINE
    ] == [[0.0, 1.0]]


def test_conflicting_arcface_is_not_bound_to_sface_identity(tmp_path):
    service = ProfileService(_dual_config(tmp_path / "profiles"))
    sface_user = service.library.enroll_embeddings(
        {SFACE_PIPELINE: [1.0, 0.0]}, None, 1.0
    )
    arcface_user = service.library.enroll_embeddings(
        {SFACE_PIPELINE: [0.0, 1.0], ARCFACE_PIPELINE: [1.0, 0.0]},
        None,
        2.0,
    )
    assert sface_user and arcface_user

    service.handle_identity(
        {
            "session_id": "camera:1",
            "sequence": 1,
            "primary_present": True,
            "embeddings": {
                SFACE_PIPELINE: [1.0, 0.0],
                ARCFACE_PIPELINE: [1.0, 0.0],
            },
            "face_area_ratio": 0.05,
            "monotonic_at": 0.0,
            "captured_at": 1000.0,
        }
    )

    assert service.user_id == sface_user
    grouped = service.library.users[sface_user]["embeddings_by_pipeline"]
    assert ARCFACE_PIPELINE not in grouped


def test_unknown_user_requires_30_seconds_m2_quality_and_both_embeddings(tmp_path):
    service = ProfileService(_dual_config(tmp_path / "profiles"))
    identity = {
        "session_id": "camera:9",
        "sequence": 1,
        "primary_present": True,
        "embeddings": {
            SFACE_PIPELINE: [1.0, 0.0],
            ARCFACE_PIPELINE: [0.0, 1.0],
        },
        "face_area_ratio": 0.05,
        "monotonic_at": 0.0,
        "captured_at": 1000.0,
    }
    assert service.handle_identity(identity)["status"] == "unknown"
    enrolled = service.handle_relationship(
        {
            "session_id": "camera:9",
            "sequence": 1,
            "M": "M2",
            "fired_stimuli": [],
            "monotonic_at": 30.0,
            "captured_at": 1030.0,
        }
    )

    assert enrolled["status"] == "recognized"
    assert enrolled["enrollment"] == "enrolled"
    record = next(iter(service.library.users.values()))
    assert set(record["embeddings_by_pipeline"]) == {
        SFACE_PIPELINE,
        ARCFACE_PIPELINE,
    }


def test_async_single_worker_drops_results_from_old_generation():
    started = threading.Event()
    release = threading.Event()

    class BlockingExtractor:
        def extract(self, image, eye_points=None):
            del eye_points
            if int(image[0, 0, 0]) == 1:
                started.set()
                assert release.wait(timeout=2.0)
            return [float(image[0, 0, 0]), 0.0]

    worker = AsyncFaceReidentifier(
        {},
        sface_extractor=BlockingExtractor(),
        arcface_extractor=BlockingExtractor(),
    )
    try:
        worker.submit(np.ones((1, 1, 1), dtype=np.uint8), generation=1)
        assert started.wait(timeout=1.0)
        worker.submit(np.full((1, 1, 1), 2, dtype=np.uint8), generation=2)
        release.set()

        result = None
        deadline = time.monotonic() + 2.0
        while result is None and time.monotonic() < deadline:
            result = worker.poll(2)
            time.sleep(0.01)
        assert result is not None
        assert result.generation == 2
        assert result.embeddings == {
            SFACE_PIPELINE: [2.0, 0.0],
            ARCFACE_PIPELINE: [2.0, 0.0],
        }
        assert worker.poll(1) is None
    finally:
        worker.close()


def test_same_generation_retry_is_coalesced_without_starving_slow_inference():
    started = threading.Event()
    release = threading.Event()

    class SlowExtractor:
        def __init__(self):
            self.calls = 0

        def extract(self, image, eye_points=None):
            del image, eye_points
            self.calls += 1
            if self.calls == 1:
                started.set()
                assert release.wait(timeout=2.0)
            return [1.0, 0.0]

    sface = SlowExtractor()
    arcface = SlowExtractor()
    worker = AsyncFaceReidentifier(
        {}, sface_extractor=sface, arcface_extractor=arcface
    )
    try:
        first_id = worker.submit(np.ones((1, 1, 1)), generation=7)
        assert started.wait(timeout=1.0)
        retry_id = worker.submit(np.ones((1, 1, 1)), generation=7)
        assert retry_id == first_id
        release.set()

        result = None
        deadline = time.monotonic() + 2.0
        while result is None and time.monotonic() < deadline:
            result = worker.poll(7)
            time.sleep(0.01)
        assert result is not None
        assert sface.calls == 1
        assert arcface.calls == 1
    finally:
        worker.close()


def test_one_pipeline_failure_does_not_discard_the_other_embedding():
    class BrokenSFace:
        def extract(self, image, eye_points=None):
            del image, eye_points
            raise RuntimeError("sface unavailable")

    class WorkingArcFace:
        def extract(self, image, eye_points=None):
            del image, eye_points
            return [0.0, 1.0]

    worker = AsyncFaceReidentifier(
        {}, sface_extractor=BrokenSFace(), arcface_extractor=WorkingArcFace()
    )
    try:
        worker.submit(np.ones((1, 1, 1)), generation=1)
        result = None
        deadline = time.monotonic() + 2.0
        while result is None and time.monotonic() < deadline:
            result = worker.poll(1)
            time.sleep(0.01)
        assert result is not None
        assert result.embeddings == {ARCFACE_PIPELINE: [0.0, 1.0]}
        assert result.error is not None and result.error.startswith("sface:")
    finally:
        worker.close()


def test_buffalo_l_pads_tight_crop_and_rejects_non_finite_vector():
    received = []

    class FakeApplication:
        def get(self, image):
            received.append(image.shape)
            return [
                SimpleNamespace(
                    bbox=[80.0, 30.0, 300.0, 160.0],
                    det_score=0.99,
                    normed_embedding=[0.0, float("nan")],
                )
            ]

    extractor = LocalBuffaloLExtractor.__new__(LocalBuffaloLExtractor)
    extractor._application = FakeApplication()
    result = extractor.extract(np.zeros((100, 200, 3), dtype=np.uint8))

    assert received == [(190, 380, 3)]
    assert result is None


def test_missing_buffalo_l_files_fail_without_download_attempt(tmp_path):
    with pytest.raises(FileNotFoundError, match="automatic downloads are disabled"):
        LocalBuffaloLExtractor(tmp_path / "buffalo_l")


def test_camera_publishes_one_pipeline_grouped_private_message():
    adapter = OpenCVCameraAdapter.__new__(OpenCVCameraAdapter)
    adapter.camera_epoch = "camera"
    adapter.tracker = type("Tracker", (), {"identity_version": 3})()
    adapter.identity_queue = Queue(maxsize=1)
    adapter.identity_sequence = 0
    adapter.last_identity_publish_at = float("-inf")
    adapter.last_identity_session_id = None
    adapter.last_identity_primary_present = None
    adapter.identity_heartbeat_seconds = 0.5

    adapter._publish_identity_observation(
        primary_present=True,
        face_area_ratio=0.05,
        embeddings={
            SFACE_PIPELINE: np.array([1.0, 0.0]),
            ARCFACE_PIPELINE: np.array([0.0, 1.0]),
        },
        face_jpeg=None,
        monotonic_at=1.0,
        captured_at=2.0,
    )
    message = adapter.identity_queue.get_nowait()
    assert set(message["embeddings"]) == {SFACE_PIPELINE, ARCFACE_PIPELINE}
    assert "embedding" not in message
