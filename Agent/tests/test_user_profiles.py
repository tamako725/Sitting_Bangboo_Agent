from __future__ import annotations

import json
import os
from pathlib import Path
from queue import Queue
import stat
import threading

from bangboo_agent.profile_service import (
    PUBLIC_RESULT_KEYS,
    ProfileService,
    profile_worker,
)
from bangboo_agent.user_library import (
    FRIENDLINESS_BASELINE,
    FRIENDLINESS_EVENT_CEILINGS,
    UserLibrary,
)


def _config(path: Path, **overrides) -> dict:
    values = {
        "path": str(path),
        "enabled": True,
        "friendliness_enabled": True,
        "max_users": 20,
        "match_threshold": 0.2,
        "embeddings_per_user": 5,
        "store_photos": False,
        "enrollment_min_primary_seconds": 30.0,
        "min_face_area_ratio": 0.02,
        "max_interaction_gap_seconds": 400.0,
    }
    values.update(overrides)
    return {"user_library": values}


def _assert_private(path: Path, expected: int) -> None:
    assert stat.S_IMODE(path.stat().st_mode) & 0o077 == 0
    assert stat.S_IMODE(path.stat().st_mode) & expected == expected


def test_disabled_library_performs_zero_io(tmp_path):
    root = tmp_path / "private-profiles"
    library = UserLibrary(root, enabled=False)
    assert library.match([1.0, 0.0]) == (None, None)
    assert library.enroll([1.0, 0.0], b"face", 1.0) is None
    assert not root.exists()


def test_matching_lru_atomic_persistence_and_permissions(tmp_path):
    root = tmp_path / "profiles"
    library = UserLibrary(
        root, enabled=True, max_size=2, match_threshold=0.1, store_photos=True
    )
    first = library.enroll([1.0, 0.0], b"first-jpeg", 1.0)
    second = library.enroll([0.0, 1.0], b"second-jpeg", 2.0)
    assert first and second
    assert library.match([0.999, 0.001])[0] == first

    library.apply_relationship(
        first, event_keys=[], interaction_dt=0.0, interacted_at=10.0
    )
    third = library.enroll([-1.0, 0.0], b"third-jpeg", 3.0)
    assert third
    assert first in library.users
    assert second not in library.users
    assert len(library.users) == 2

    index = root / "index.json"
    _assert_private(root, 0o700)
    _assert_private(index, 0o600)
    assert not list(root.glob("*.tmp"))
    payload = json.loads(index.read_text(encoding="utf-8"))
    assert payload["revision"] == library.revision

    reloaded = UserLibrary(
        root, enabled=True, max_size=2, match_threshold=0.1, store_photos=True
    )
    assert reloaded.match([1.0, 0.0])[0] == first


def test_profile_registration_requires_continuous_30_seconds_and_m2(tmp_path):
    service = ProfileService(_config(tmp_path / "profiles"))
    first = service.handle_identity({
        "session_id": "camera-a:7",
        "sequence": 1,
        "primary_present": True,
        "embedding": [1.0, 0.0],
        "face_jpeg": b"private-face",
        "face_area_ratio": 0.05,
        "monotonic_at": 0.0,
        "captured_at": 1000.0,
    })
    assert first["status"] == "unknown"
    assert service.library.users == {}

    service.handle_relationship({
        "session_id": "camera-a:7",
        "sequence": 1,
        "M": "M2",
        "fired_stimuli": [],
        "monotonic_at": 10.0,
        "captured_at": 1010.0,
    })
    too_early = service.handle_relationship({
        "session_id": "camera-a:7",
        "sequence": 2,
        "M": "M1",
        "fired_stimuli": [],
        "monotonic_at": 29.9,
        "captured_at": 1029.9,
    })
    assert too_early["status"] != "recognized"

    enrolled = service.handle_relationship({
        "session_id": "camera-a:7",
        "sequence": 3,
        "M": "M1",
        "fired_stimuli": [],
        "monotonic_at": 30.0,
        "captured_at": 1030.0,
    })
    assert enrolled["status"] == "recognized"
    assert enrolled["display_label"] == "known01"
    assert enrolled["enrollment"] == "enrolled"
    assert len(service.library.users) == 1


def test_friendliness_familiarity_sequence_dedup_and_sanitized_output(tmp_path):
    service = ProfileService(_config(tmp_path / "profiles"))
    service.handle_identity({
        "session_id": "session-1",
        "sequence": 1,
        "primary_present": True,
        "embedding": [1.0, 0.0],
        "face_area_ratio": 0.05,
        "monotonic_at": 0.0,
        "captured_at": 1000.0,
    })
    service.handle_relationship({
        "session_id": "session-1",
        "sequence": 1,
        "M": "M2",
        "fired_stimuli": [],
        "monotonic_at": 30.0,
        "captured_at": 1030.0,
    })
    assert service.user_id is not None

    positive = service.handle_relationship({
        "session_id": "session-1",
        "sequence": 2,
        "M": "M1",
        "fired_stimuli": ["gesture:thumbs_up"],
        "monotonic_at": 31.0,
        "captured_at": 1031.0,
    })
    expected = FRIENDLINESS_BASELINE + 0.30 * 0.35
    assert positive["friendliness"]["score"] == round(expected, 4)
    revision = positive["profile_revision"]

    duplicate = service.handle_relationship({
        "session_id": "session-1",
        "sequence": 2,
        "M": "M1",
        "fired_stimuli": ["gesture:thumbs_up"],
        "monotonic_at": 32.0,
        "captured_at": 1032.0,
    })
    assert duplicate["friendliness"]["score"] == round(expected, 4)
    assert duplicate["profile_revision"] == revision

    familiar = service.handle_relationship({
        "session_id": "session-1",
        "sequence": 3,
        "M": "M4",
        "fired_stimuli": [],
        "monotonic_at": 331.0,
        "captured_at": 1331.0,
    })
    assert familiar["familiarity"]["coefficient"] == 1.1
    assert set(familiar) == PUBLIC_RESULT_KEYS
    serialized = json.dumps(familiar, ensure_ascii=False)
    for private_key in ("embedding", "photo", "user_id", "photo_name"):
        assert private_key not in serialized


def _seed_low_friendliness(library: UserLibrary, user_id: str) -> dict:
    record = library.users[user_id]
    record["friendliness_categories"] = {
        "intent:teasing": -1.5,
        "gesture:thumbs_down": -0.5,
    }
    record["friendliness_score"] = 1.0
    return record


def test_each_positive_event_rapidly_recovers_low_friendliness(tmp_path):
    library = UserLibrary(tmp_path / "profiles", enabled=True)
    user_id = library.enroll([1.0, 0.0], None, 1.0)
    assert user_id is not None
    record = _seed_low_friendliness(library, user_id)

    scores = []
    for _ in range(3):
        assert library.apply_friendliness_event(user_id, "gesture:thumbs_up")
        scores.append(round(record["friendliness_score"], 6))

    assert scores == [2.305, 2.85325, 3.089612]
    assert round(record["friendliness_categories"]["intent:teasing"], 6) == -0.096
    assert (
        round(record["friendliness_categories"]["gesture:thumbs_down"], 6)
        == -0.032
    )

    negative_categories = {
        key: value
        for key, value in record["friendliness_categories"].items()
        if value < 0.0
    }
    assert library.apply_friendliness_event(user_id, "gesture:thumbs_up")
    assert {
        key: value
        for key, value in record["friendliness_categories"].items()
        if value < 0.0
    } == negative_categories
    assert round(record["friendliness_score"], 6) == 3.118448


def test_every_positive_ceiling_recovers_sixty_percent_of_negative_history(
    tmp_path,
):
    library = UserLibrary(tmp_path / "profiles", enabled=True)
    user_id = library.enroll([1.0, 0.0], None, 1.0)
    assert user_id is not None
    record = library.users[user_id]

    positive_events = {
        key: ceiling
        for key, ceiling in FRIENDLINESS_EVENT_CEILINGS.items()
        if ceiling > 0.0
    }
    assert positive_events
    for event_key, ceiling in positive_events.items():
        _seed_low_friendliness(library, user_id)
        assert library.apply_friendliness_event(user_id, event_key)
        categories = record["friendliness_categories"]
        assert round(categories["intent:teasing"], 6) == -0.6
        assert round(categories["gesture:thumbs_down"], 6) == -0.2
        assert round(categories[event_key], 6) == round(ceiling * 0.35, 6)


def test_relationship_tick_applies_recovery_once_per_positive_event(tmp_path):
    library = UserLibrary(tmp_path / "profiles", enabled=True)
    user_id = library.enroll([1.0, 0.0], None, 1.0)
    assert user_id is not None
    record = _seed_low_friendliness(library, user_id)

    assert library.apply_relationship(
        user_id,
        event_keys=["gesture:thumbs_up", "intent:greeting"],
        interaction_dt=0.0,
        interacted_at=2.0,
    )

    categories = record["friendliness_categories"]
    assert round(categories["intent:teasing"], 6) == -0.24
    assert round(categories["gesture:thumbs_down"], 6) == -0.08
    assert round(record["friendliness_score"], 6) == 2.8375


def test_relationship_tick_stops_recovery_as_soon_as_score_crosses_baseline(
    tmp_path,
):
    library = UserLibrary(tmp_path / "profiles", enabled=True)
    user_id = library.enroll([1.0, 0.0], None, 1.0)
    assert user_id is not None
    record = library.users[user_id]
    record["friendliness_categories"] = {"gesture:thumbs_down": -0.2}
    record["friendliness_score"] = 2.8

    assert library.apply_relationship(
        user_id,
        event_keys=["intent:praise", "gesture:love_you"],
        interaction_dt=0.0,
        interacted_at=2.0,
    )

    categories = record["friendliness_categories"]
    assert round(categories["gesture:thumbs_down"], 6) == -0.08
    assert round(record["friendliness_score"], 6) == 3.27


def test_profile_worker_disabled_is_zero_io_and_emits_only_public_fields(tmp_path):
    root = tmp_path / "disabled"
    identity_queue = Queue()
    relationship_queue = Queue()
    result_queue = Queue(maxsize=1)
    stop_event = threading.Event()
    worker = threading.Thread(
        target=profile_worker,
        args=(
            _config(root, enabled=False),
            identity_queue,
            relationship_queue,
            result_queue,
            stop_event,
        ),
        daemon=True,
    )
    worker.start()
    identity_queue.put({
        "session_id": "private-session",
        "primary_present": True,
        "embedding": [1.0, 0.0],
        "face_jpeg": b"must-not-be-written",
        "face_area_ratio": 0.1,
    })
    result = result_queue.get(timeout=2.0)
    stop_event.set()
    worker.join(timeout=2.0)

    assert result["status"] == "disabled"
    assert set(result) == PUBLIC_RESULT_KEYS
    assert not root.exists()


def test_late_relationship_from_old_session_cannot_reveal_current_profile(tmp_path):
    service = ProfileService(_config(tmp_path / "profiles"))
    service.handle_identity({
        "session_id": "current",
        "sequence": 1,
        "primary_present": True,
        "embedding": [1.0, 0.0],
        "face_area_ratio": 0.05,
        "monotonic_at": 0.0,
        "captured_at": 1000.0,
    })
    service.handle_relationship({
        "session_id": "current", "sequence": 1, "M": "M2",
        "fired_stimuli": [], "monotonic_at": 30.0, "captured_at": 1030.0,
    })
    assert service._result()["display_label"] == "known01"

    late = service.handle_relationship({
        "session_id": "old", "sequence": 99, "M": "M2",
        "fired_stimuli": ["gesture:thumbs_up"],
        "monotonic_at": 31.0, "captured_at": 1031.0,
    })
    assert late["session_id"] == "old"
    assert late["display_label"] is None
    assert late["friendliness"]["score"] == FRIENDLINESS_BASELINE


def test_10hz_heartbeat_batches_disk_revisions_without_losing_interaction_time(
    tmp_path,
):
    root = tmp_path / "profiles"
    service = ProfileService(
        _config(root, relationship_flush_interval_seconds=1.0)
    )
    service.handle_identity({
        "session_id": "session-1",
        "sequence": 1,
        "primary_present": True,
        "embedding": [1.0, 0.0],
        "face_area_ratio": 0.05,
        "monotonic_at": 0.0,
        "captured_at": 1000.0,
    })
    service.handle_relationship({
        "session_id": "session-1",
        "sequence": 1,
        "M": "M2",
        "fired_stimuli": [],
        "monotonic_at": 30.0,
        "captured_at": 1030.0,
    })
    baseline_revision = service.library.revision

    for sequence in range(2, 12):
        elapsed = (sequence - 1) / 10.0
        service.handle_relationship({
            "session_id": "session-1",
            "sequence": sequence,
            "M": "M1",
            "fired_stimuli": [],
            "monotonic_at": 30.0 + elapsed,
            "captured_at": 1030.0 + elapsed,
        })

    assert service.library.revision <= baseline_revision + 1
    service.handle_identity({
        "session_id": "session-1",
        "sequence": 2,
        "primary_present": False,
        "monotonic_at": 31.1,
        "captured_at": 1031.1,
    })

    reloaded = UserLibrary(
        root, enabled=True, max_size=20, match_threshold=0.2
    )
    user = next(iter(reloaded.users.values()))
    assert user["cumulative_interaction_seconds"] == 1.0


def test_event_persists_immediately_and_session_end_flushes_pending_time(tmp_path):
    root = tmp_path / "profiles"
    service = ProfileService(
        _config(root, relationship_flush_interval_seconds=60.0)
    )
    service.handle_identity({
        "session_id": "session-1",
        "sequence": 1,
        "primary_present": True,
        "embedding": [1.0, 0.0],
        "face_area_ratio": 0.05,
        "monotonic_at": 0.0,
        "captured_at": 1000.0,
    })
    service.handle_relationship({
        "session_id": "session-1",
        "sequence": 1,
        "M": "M2",
        "fired_stimuli": [],
        "monotonic_at": 30.0,
        "captured_at": 1030.0,
    })
    baseline_revision = service.library.revision

    service.handle_relationship({
        "session_id": "session-1",
        "sequence": 2,
        "M": "M1",
        "fired_stimuli": [],
        "monotonic_at": 30.1,
        "captured_at": 1030.1,
    })
    assert service.library.revision == baseline_revision

    service.handle_relationship({
        "session_id": "session-1",
        "sequence": 3,
        "M": "M1",
        "fired_stimuli": ["intent:praise"],
        "monotonic_at": 30.2,
        "captured_at": 1030.2,
    })
    assert service.library.revision == baseline_revision + 1
    after_event = UserLibrary(
        root, enabled=True, max_size=20, match_threshold=0.2
    )
    event_user = next(iter(after_event.users.values()))
    assert round(event_user["cumulative_interaction_seconds"], 6) == 0.2
    assert event_user["friendliness_score"] == 3.175

    service.handle_relationship({
        "session_id": "session-1",
        "sequence": 4,
        "M": "M1",
        "fired_stimuli": [],
        "monotonic_at": 30.3,
        "captured_at": 1030.3,
    })
    assert service.library.revision == baseline_revision + 1
    service.handle_identity({
        "session_id": "session-1",
        "sequence": 2,
        "primary_present": False,
        "monotonic_at": 30.4,
        "captured_at": 1030.4,
    })
    assert service.library.revision == baseline_revision + 2

    after_session = UserLibrary(
        root, enabled=True, max_size=20, match_threshold=0.2
    )
    session_user = next(iter(after_session.users.values()))
    assert round(session_user["cumulative_interaction_seconds"], 6) == 0.3
