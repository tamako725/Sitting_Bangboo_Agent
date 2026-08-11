from __future__ import annotations

from queue import Empty, Full
import time
from typing import Any, Mapping

from .face_reid import ARCFACE_PIPELINE, SFACE_PIPELINE
from .user_library import UserLibrary


PUBLIC_RESULT_KEYS = {
    "status",
    "display_label",
    "friendliness",
    "familiarity",
    "enrollment",
    "profile_revision",
    "session_id",
}


def _profile_config(config: Mapping[str, Any]) -> dict[str, Any]:
    section = dict(config.get("user_library", config))
    if section.get("path") is None:
        section["path"] = config.get("paths", {}).get("user_library")
    return section


class ProfileService:
    """State machine behind the profile worker.

    Camera messages contain private biometric observations.  Relationship
    messages contain decision events.  Only sanitized profile summaries leave
    this class.
    """

    def __init__(self, config: Mapping[str, Any]):
        self.config = _profile_config(config)
        self.library = UserLibrary.from_config(self.config)
        self.enrollment_seconds = float(
            self.config.get("enrollment_min_primary_seconds", 30.0)
        )
        self.min_face_area_ratio = float(
            self.config.get("min_face_area_ratio", 0.02)
        )
        self.max_interaction_gap = float(
            self.config.get("max_interaction_gap_seconds", 2.0)
        )
        self.relationship_flush_interval = max(
            0.0,
            float(self.config.get("relationship_flush_interval_seconds", 1.0)),
        )
        self.sface_pipeline = str(
            self.config.get("sface_pipeline", SFACE_PIPELINE)
        )
        self.arcface_pipeline = str(
            self.config.get("arcface_pipeline", ARCFACE_PIPELINE)
        )
        self.dual_migration = (
            str(self.config.get("recognition_mode", "legacy")).lower()
            == "dual_migration"
        )

        self.session_id: str | None = None
        self.primary_present = False
        self.session_started_at: float | None = None
        self.reached_m2 = False
        self.enrollment_decided = False
        self.user_id: str | None = None
        self.latest_embeddings: dict[str, list[float]] = {}
        self.latest_face_jpeg: bytes | None = None
        self.latest_face_area_ratio = 0.0
        self.last_identity_sequence: int | None = None
        self.last_relationship_sequence: int | None = None
        self.last_relationship_at: float | None = None
        self.last_relationship_flush_at: float | None = None
        self.enrollment_status = "disabled" if not self.library.enabled else "no_primary"

    def _start_session(self, session_id: str, now: float) -> None:
        self.session_id = session_id
        self.primary_present = True
        self.session_started_at = now
        self.reached_m2 = False
        self.enrollment_decided = False
        self.user_id = None
        self.latest_embeddings = {}
        self.latest_face_jpeg = None
        self.latest_face_area_ratio = 0.0
        self.last_identity_sequence = None
        self.last_relationship_sequence = None
        self.last_relationship_at = None
        self.last_relationship_flush_at = None
        self.enrollment_status = "waiting_duration"

    def _clear_primary(self, session_id: str | None) -> None:
        self.session_id = session_id
        self.primary_present = False
        self.session_started_at = None
        self.reached_m2 = False
        self.enrollment_decided = False
        self.user_id = None
        self.latest_embeddings = {}
        self.latest_face_jpeg = None
        self.latest_face_area_ratio = 0.0
        self.last_identity_sequence = None
        self.last_relationship_sequence = None
        self.last_relationship_at = None
        self.last_relationship_flush_at = None
        self.enrollment_status = "no_primary"

    def flush(self) -> bool:
        """Persist any relationship ticks deferred by heartbeat batching."""
        return self.library.flush()

    def _result(self, *, status: str | None = None) -> dict[str, Any]:
        if not self.library.enabled:
            status = "disabled"
            enrollment = "disabled"
        else:
            status = status or (
                "recognized"
                if self.user_id is not None
                else ("pending" if self.primary_present else "unknown")
            )
            enrollment = self.enrollment_status
        return self.library.sanitized_profile(
            self.user_id,
            status=status,
            enrollment=enrollment,
            session_id=self.session_id,
        )

    def _attempt_enrollment(self, now: float, wall_now: float) -> None:
        if (
            not self.library.enabled
            or not self.primary_present
            or self.user_id is not None
            or self.enrollment_decided
            or self.session_started_at is None
        ):
            return
        if now - self.session_started_at < self.enrollment_seconds:
            self.enrollment_status = "waiting_duration"
            return
        if not self.reached_m2:
            self.enrollment_status = "waiting_interaction"
            return
        if (
            not self.latest_embeddings
            or self.latest_face_area_ratio < self.min_face_area_ratio
        ):
            self.enrollment_status = "waiting_quality"
            return

        if self.dual_migration and not {
            self.sface_pipeline,
            self.arcface_pipeline,
        }.issubset(self.latest_embeddings):
            self.enrollment_status = "waiting_quality"
            return

        matched_user_id = self._recognize_embeddings(self.latest_embeddings)
        if matched_user_id is None:
            matched_user_id = self.library.enroll_embeddings(
                self.latest_embeddings, self.latest_face_jpeg, wall_now
            )
        self.enrollment_decided = True
        self.user_id = matched_user_id
        self.enrollment_status = "enrolled" if matched_user_id else "failed"

    def _message_embeddings(self, message: Mapping[str, Any]) -> dict[str, list[float]]:
        grouped = message.get("embeddings")
        normalized: dict[str, list[float]] = {}
        if grouped is not None:
            if not isinstance(grouped, Mapping):
                raise ValueError("embeddings must be grouped by pipeline")
            for pipeline, value in grouped.items():
                if not isinstance(pipeline, str) or not pipeline or value is None:
                    continue
                vector = [float(item) for item in value]
                if not vector:
                    raise ValueError("embedding cannot be empty")
                normalized[pipeline] = vector

        # Schema-v1 camera messages remain readable during rolling upgrades.
        legacy = message.get("embedding")
        if legacy is not None and self.sface_pipeline not in normalized:
            vector = [float(item) for item in legacy]
            if not vector:
                raise ValueError("embedding cannot be empty")
            normalized[self.sface_pipeline] = vector
        return normalized

    def _arcface_binding_is_safe(self, result, selected_user_id: str) -> bool:
        if result.accepted:
            return result.user_id == selected_user_id
        if result.user_id is None:
            return True
        # A close rejected candidate (for example centroid or margin failure) is
        # ambiguous.  Never attach that ArcFace vector to a SFace identity.
        nearest_threshold, _, _ = self.library.match_parameters(
            self.arcface_pipeline
        )
        return (
            result.nearest_distance is not None
            and result.nearest_distance > nearest_threshold
        )

    def _recognize_embeddings(
        self, embeddings: Mapping[str, list[float]]
    ) -> str | None:
        results = {
            pipeline: self.library.match_structured(vector, pipeline=pipeline)
            for pipeline, vector in embeddings.items()
        }
        sface = results.get(self.sface_pipeline)
        arcface = results.get(self.arcface_pipeline)

        selected_user_id = self.user_id
        if selected_user_id is None:
            if sface is not None and sface.accepted:
                # Legacy SFace identity is authoritative during lazy migration.
                selected_user_id = sface.user_id
            elif arcface is not None and arcface.accepted:
                selected_user_id = arcface.user_id
        if selected_user_id is None:
            return None

        if (
            sface is not None
            and sface.accepted
            and sface.user_id == selected_user_id
        ):
            self.library.add_embedding_sample(
                selected_user_id,
                embeddings[self.sface_pipeline],
                pipeline=self.sface_pipeline,
            )

        if arcface is not None:
            selected_from_sface = (
                sface is not None
                and sface.accepted
                and sface.user_id == selected_user_id
            )
            already_matches = arcface.accepted and arcface.user_id == selected_user_id
            if already_matches or (
                selected_from_sface
                and self._arcface_binding_is_safe(arcface, selected_user_id)
            ):
                self.library.add_embedding_sample(
                    selected_user_id,
                    embeddings[self.arcface_pipeline],
                    pipeline=self.arcface_pipeline,
                )
        return selected_user_id

    def handle_identity(self, message: Mapping[str, Any]) -> dict[str, Any]:
        session_id = str(message.get("session_id") or "")
        if not session_id:
            raise ValueError("identity message requires session_id")
        primary_present = bool(message.get("primary_present", False))
        now = float(message.get("monotonic_at", time.monotonic()))
        wall_now = float(message.get("captured_at", time.time()))

        if not self.library.enabled:
            self.session_id = session_id
            return self._result()
        if not primary_present:
            self.flush()
            self._clear_primary(session_id)
            return self._result()
        if session_id != self.session_id or not self.primary_present:
            self.flush()
            self._start_session(session_id, now)

        sequence_value = message.get("sequence")
        if sequence_value is not None:
            sequence = int(sequence_value)
            if self.last_identity_sequence is not None and sequence <= self.last_identity_sequence:
                return self._result()
            self.last_identity_sequence = sequence

        embeddings = self._message_embeddings(message)
        if embeddings:
            self.latest_embeddings = embeddings
            face_jpeg = message.get("face_jpeg")
            self.latest_face_jpeg = bytes(face_jpeg) if face_jpeg is not None else None
            self.latest_face_area_ratio = float(message.get("face_area_ratio", 0.0))

            matched_user_id = self._recognize_embeddings(embeddings)
            if matched_user_id is not None:
                self.user_id = matched_user_id
                if self.last_relationship_flush_at is None:
                    self.last_relationship_flush_at = now
                self.enrollment_decided = True
                self.enrollment_status = "recognized"

        had_user = self.user_id is not None
        self._attempt_enrollment(now, wall_now)
        if not had_user and self.user_id is not None:
            self.last_relationship_flush_at = now
        status = "recognized" if self.user_id is not None else (
            "unknown" if embeddings else "pending"
        )
        return self._result(status=status)

    def handle_relationship(self, message: Mapping[str, Any]) -> dict[str, Any]:
        session_id = str(message.get("session_id") or "")
        if not session_id:
            raise ValueError("relationship message requires session_id")
        sequence = int(message["sequence"])
        now = float(message.get("monotonic_at", time.monotonic()))
        wall_now = float(message.get("captured_at", time.time()))

        if session_id != self.session_id or not self.primary_present:
            return self.library.sanitized_profile(
                None,
                status="unknown" if self.library.enabled else "disabled",
                enrollment="no_primary" if self.library.enabled else "disabled",
                session_id=session_id,
            )
        if (
            self.last_relationship_sequence is not None
            and sequence <= self.last_relationship_sequence
        ):
            return self._result()
        self.last_relationship_sequence = sequence

        if message.get("M") == "M2":
            self.reached_m2 = True

        if self.user_id is not None:
            interaction_dt = 0.0
            if self.last_relationship_at is not None:
                candidate_dt = now - self.last_relationship_at
                if 0.0 < candidate_dt <= self.max_interaction_gap:
                    interaction_dt = candidate_dt
            fired = message.get("fired_stimuli", [])
            if not isinstance(fired, list):
                raise ValueError("fired_stimuli must be a list")
            self.library.apply_relationship(
                self.user_id,
                event_keys=(str(value) for value in fired),
                interaction_dt=interaction_dt,
                interacted_at=wall_now,
                persist=bool(fired),
            )
            if fired:
                self.last_relationship_flush_at = now
            elif self.last_relationship_flush_at is None:
                self.last_relationship_flush_at = now
            elif (
                now - self.last_relationship_flush_at
                >= self.relationship_flush_interval
            ):
                self.flush()
                self.last_relationship_flush_at = now
        self.last_relationship_at = now

        had_user = self.user_id is not None
        self._attempt_enrollment(now, wall_now)
        if not had_user and self.user_id is not None:
            self.last_relationship_flush_at = now
        return self._result()


def _put_latest(queue, value: dict[str, Any]) -> None:
    try:
        queue.put_nowait(value)
        return
    except Full:
        pass
    try:
        queue.get_nowait()
    except Empty:
        pass
    try:
        queue.put_nowait(value)
    except Full:
        pass


def profile_worker(config, identity_queue, relationship_queue, result_queue, stop_event) -> None:
    """Own the profile store and serialize every persistent mutation."""
    service = ProfileService(config)
    while not stop_event.is_set():
        progressed = False
        while True:
            try:
                identity = identity_queue.get_nowait()
            except Empty:
                break
            progressed = True
            try:
                result = service.handle_identity(identity)
            except (KeyError, TypeError, ValueError) as error:
                service.session_id = str(identity.get("session_id") or "") or service.session_id
                result = service._result(status="error")
            _put_latest(result_queue, result)

        while True:
            try:
                relationship = relationship_queue.get_nowait()
            except Empty:
                break
            progressed = True
            try:
                result = service.handle_relationship(relationship)
            except (KeyError, TypeError, ValueError):
                result = service._result(status="error")
            _put_latest(result_queue, result)

        if not progressed:
            stop_event.wait(0.02)
    service.flush()
