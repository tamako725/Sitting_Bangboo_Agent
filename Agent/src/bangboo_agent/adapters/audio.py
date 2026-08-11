from __future__ import annotations

import math
import os
import select
import subprocess
import time

import numpy as np

from ..asr import (
    AsyncParaformerASR,
    StreamingUtteranceBuffer,
    _install_torchaudio_compat,
)
from ..ipc import put_latest
from .remote_audio_sender import RemoteAudioSender


def neutral_state(status: str = "disabled", error: str | None = None, counters: dict | None = None) -> dict:
    return {
        "state": {
            "speech_detected": False, "speech_directed_to_robot": False,
            "asr_text": "", "speech_emotion": "unknown", "keyword": None,
            "beat_detected": False, "semantic_intent": "none",
            "semantic_intent_confidence": 0.0, "rms": 0.0,
            "asr_status": "disabled", "asr_error": None,
            "asr_latency_seconds": None, "asr_audio_seconds": None,
        },
        "event_counters": counters or {
            "loud_noise": 0, "keyword_just_detected": 0,
            "command_stop_just_detected": 0, "environmental_play_just_detected": 0,
        },
        "meta": {"line": "C", "status": status, "error": error,
                 "captured_at": time.time(), "monotonic_at": time.monotonic()},
    }


class VadEnergyGate:
    """Compatibility utility retained for diagnostics and existing tests."""

    def __init__(self, *, enabled: bool = True, min_rms: float = 0.006,
                 max_rms: float = 0.015, noise_multiplier: float = 2.0,
                 hangover_seconds: float = 0.35):
        self.enabled = bool(enabled)
        self.min_rms = max(0.0, float(min_rms))
        self.max_rms = max(self.min_rms, float(max_rms))
        self.noise_multiplier = max(1.0, float(noise_multiplier))
        self.hangover_seconds = max(0.0, float(hangover_seconds))
        self.noise_rms = self.min_rms / self.noise_multiplier
        self.active_until = 0.0

    @property
    def threshold(self) -> float:
        return min(
            self.max_rms,
            max(self.min_rms, self.noise_rms * self.noise_multiplier),
        )

    def should_run(self, rms: float, now: float, speaking: bool = False) -> bool:
        if not self.enabled or speaking:
            return True
        rms = max(0.0, float(rms))
        if rms >= self.threshold:
            self.active_until = now + self.hangover_seconds
            return True
        self.noise_rms = 0.995 * self.noise_rms + 0.005 * rms
        return now < self.active_until


class AdaptiveAudioFeatures:
    def __init__(self, sample_rate: int, chunk_ms: int = 20,
                 calibration_seconds: float = 1.0, clipping_ratio_limit: float = 0.05):
        self.sample_rate = sample_rate
        self.noise_rms = 180.0
        self.speech_until = 0.0
        self.last_peak = 0.0
        self.last_loud = False
        self.calibration_chunks = max(1, round(calibration_seconds * 1000.0 / chunk_ms))
        self.calibration_rms: list[float] = []
        self.clipping_ratio_limit = clipping_ratio_limit
        self.counters = {
            "loud_noise": 0, "keyword_just_detected": 0,
            "command_stop_just_detected": 0, "environmental_play_just_detected": 0,
        }

    def update(self, pcm: bytes) -> dict:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        if not len(samples):
            return neutral_state("ok", counters=self.counters.copy())
        dc_offset = float(samples.mean())
        centered = samples - dc_offset
        rms = float(np.sqrt(np.mean(centered * centered) + 1e-9))
        clipping_ratio = float((np.abs(samples) >= 32000).mean())
        now = time.monotonic()
        if clipping_ratio > self.clipping_ratio_limit:
            self.last_loud = False
            value = neutral_state(
                "degraded", f"input clipping ratio {clipping_ratio:.3f} exceeds "
                f"{self.clipping_ratio_limit:.3f}", self.counters.copy()
            )
            value["state"].update({"rms": round(rms, 2), "dc_offset": round(dc_offset, 2),
                                   "clipping_ratio": round(clipping_ratio, 4),
                                   "noise_floor_rms": round(self.noise_rms, 2)})
            return value
        if len(self.calibration_rms) < self.calibration_chunks:
            self.calibration_rms.append(rms)
            self.noise_rms = max(40.0, float(np.median(self.calibration_rms)))
            value = neutral_state("calibrating", counters=self.counters.copy())
            value["state"].update({"rms": round(rms, 2), "dc_offset": round(dc_offset, 2),
                                   "clipping_ratio": round(clipping_ratio, 4),
                                   "noise_floor_rms": round(self.noise_rms, 2),
                                   "calibration_progress": round(len(self.calibration_rms) /
                                                                 self.calibration_chunks, 3)})
            return value
        speech_threshold = max(320.0, self.noise_rms * 2.8)
        active = rms >= speech_threshold
        if active:
            self.speech_until = now + 0.30
        else:
            self.noise_rms = 0.995 * self.noise_rms + 0.005 * min(rms, speech_threshold)
        speech = active or now < self.speech_until
        loud = rms >= max(2600.0, self.noise_rms * 7.0)
        if loud and not self.last_loud:
            self.counters["loud_noise"] += 1
        self.last_loud = loud
        beat = active and rms > self.last_peak * 1.7 and now - getattr(self, "beat_at", 0.0) > 0.22
        if beat:
            self.beat_at = now
            self.counters["environmental_play_just_detected"] += 1
        self.last_peak = max(rms, self.last_peak * 0.86)
        value = neutral_state("ok", counters=self.counters.copy())
        value["state"].update({
            "speech_detected": speech, "beat_detected": beat,
            "rms": round(rms, 2), "noise_floor_rms": round(self.noise_rms, 2),
            "dc_offset": round(dc_offset, 2), "clipping_ratio": round(clipping_ratio, 4),
        })
        value["meta"]["captured_at"] = time.time()
        value["meta"]["monotonic_at"] = now
        return value


def _start_arecord(config: dict) -> subprocess.Popen:
    frame_bytes = 512 * 2
    command = ["arecord", "-q", "-D", str(config["device"]), "-t", "raw",
               "-f", "S16_LE", "-c", "1", "-r", str(config["sample_rate"]),
               "--period-size", str(frame_bytes // 2)]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               bufsize=0, start_new_session=True)
    if process.stdout is None:
        raise RuntimeError("arecord stdout is unavailable")
    os.set_blocking(process.stdout.fileno(), False)
    return process


def _legacy_state(status: str, error: str | None, counters: dict, continuous: dict,
                  *, rms: float = 0.0, vad_probability: float = 0.0,
                  clipping_ratio: float = 0.0, asr_info: dict | None = None) -> dict:
    state = dict(continuous)
    state.update({
        "rms": round(rms * 32768.0, 2),
        "rms_normalized": round(rms, 6),
        "vad_probability": round(vad_probability, 4),
        "clipping_ratio": round(clipping_ratio, 4),
        "recognizer": "silero_paraformer_seaco_bge",
    })
    if asr_info is not None:
        state.update({
            "asr_status": asr_info["status"],
            "asr_error": asr_info["error"],
            "asr_dropped_utterances": asr_info["dropped"],
        })
    return {
        "state": state,
        "event_counters": dict(counters),
        "meta": {
            "line": "C", "status": status, "error": error,
            "captured_at": time.time(), "monotonic_at": time.monotonic(),
            "recognizer": "legacy_full",
        },
    }


def _apply_asr_results(
    continuous: dict,
    counters: dict,
    results: list[dict],
    now: float,
    last_result_at: float | None,
) -> float | None:
    """Apply partial display text and final one-shot semantics separately."""
    for result in results:
        if not result["final"]:
            continuous["asr_text"] = result["text"]
            continue
        last_result_at = now
        continuous.update({
            "asr_text": result["text"],
            "speech_emotion": result["emotion"],
            "keyword": result["keyword"],
            "semantic_intent": result["intent"],
            "semantic_intent_confidence": result["intent_confidence"],
            "speech_directed_to_robot": "unknown",
            "asr_latency_seconds": result["latency_seconds"],
            "asr_audio_seconds": result["audio_seconds"],
        })
        if result["keyword"] != "none":
            counters["keyword_just_detected"] += 1
        if result["intent"] == "command_stop":
            counters["command_stop_just_detected"] += 1
        if result["intent"] == "environmental_play":
            counters["environmental_play_just_detected"] += 1
    return last_result_at


def audio_worker(config: dict, output_queue, stop_event, remote_config: dict | None = None) -> None:
    if not config["enabled"]:
        put_latest(output_queue, neutral_state())
        stop_event.wait()
        return
    if config["backend"] != "arecord":
        raise ValueError(f"unsupported audio backend: {config['backend']}")

    _install_torchaudio_compat()
    from .. import legacy_audio as legacy
    import torch
    from silero_vad import load_silero_vad

    if int(config["sample_rate"]) != legacy.SAMPLE_RATE:
        raise ValueError(f"legacy C line requires {legacy.SAMPLE_RATE} Hz input")

    torch.set_num_threads(max(1, int(config.get("vad_threads", 1))))
    vad_model = load_silero_vad()
    endpoint = legacy.SpeechEndpointDetector()
    loud_detector = legacy.LoudNoiseDetector()
    beat_detector = legacy.BeatDetector()
    recognizer = (
        AsyncParaformerASR(config) if config.get("asr_enabled", True) else None
    )
    remote_sender = RemoteAudioSender(remote_config or {})
    try:
        remote_sender.start()
    except Exception as error:
        print(
            f"Remote audio output unavailable: {type(error).__name__}: {error}",
            flush=True,
        )

    def publish(value: dict) -> None:
        put_latest(output_queue, value)
        remote_sender.submit(value)

    utterance_buffer = StreamingUtteranceBuffer(
        legacy.SAMPLE_RATE,
        legacy.FRAME_SIZE,
        int(config.get("asr_pre_roll_ms", 500)),
    )
    active_utterance_id: int | None = None

    counters = {
        "loud_noise": 0,
        "keyword_just_detected": 0,
        "command_stop_just_detected": 0,
        "environmental_play_just_detected": 0,
    }
    continuous = {
        "speech_detected": False,
        "speech_directed_to_robot": "unknown",
        "asr_text": "",
        "speech_emotion": "unknown",
        "keyword": "none",
        "beat_detected": False,
        "semantic_intent": "unknown",
        "semantic_intent_confidence": 0.0,
        "asr_status": "loading" if recognizer is not None else "disabled",
        "asr_error": None,
        "asr_latency_seconds": None,
        "asr_audio_seconds": None,
    }
    last_result_at: float | None = None
    frame_bytes = legacy.FRAME_SIZE * 2
    publish_period = 1.0 / float(config["publish_fps"])
    stale_seconds = float(config.get("asr_result_ttl_seconds", 5.0))
    delay = float(config["reconnect_min_seconds"])

    try:
        while not stop_event.is_set():
            process = None
            try:
                process = _start_arecord(config)
                delay = float(config["reconnect_min_seconds"])
                pending = bytearray()
                next_publish = 0.0
                while not stop_event.is_set():
                    if process.poll() is not None:
                        detail = process.stderr.read().decode(errors="replace").strip() if process.stderr else ""
                        raise RuntimeError(f"arecord exited {process.returncode}: {detail}")
                    readable, _, _ = select.select([process.stdout], [], [], 0.2)
                    if not readable:
                        continue
                    block = os.read(process.stdout.fileno(), max(frame_bytes, 4096))
                    if not block:
                        continue
                    pending.extend(block)
                    while len(pending) >= frame_bytes:
                        pcm = bytes(pending[:frame_bytes])
                        del pending[:frame_bytes]
                        now = time.monotonic()
                        raw = np.frombuffer(pcm, dtype="<i2")
                        clipping_ratio = float((np.abs(raw.astype(np.int32)) >= 32000).mean())
                        frame = raw.astype(np.float32) / 32768.0

                        if clipping_ratio > float(config["clipping_ratio_limit"]):
                            endpoint = legacy.SpeechEndpointDetector()
                            utterance_buffer.reset(clear_pre_roll=True)
                            active_utterance_id = None
                            continuous["speech_detected"] = False
                            continuous["beat_detected"] = False
                            info = recognizer.info() if recognizer is not None else {
                                "status": "disabled", "error": None, "dropped": 0,
                            }
                            publish(_legacy_state(
                                "degraded",
                                f"input clipping ratio {clipping_ratio:.3f} exceeds "
                                f"{float(config['clipping_ratio_limit']):.3f}",
                                counters, continuous, clipping_ratio=clipping_ratio,
                                asr_info=info,
                            ))
                            continue

                        is_loud, loud_debug = loud_detector.update(frame, now)
                        if is_loud:
                            counters["loud_noise"] += 1
                        rms = float(loud_debug["rms"])
                        beat = bool(beat_detector.update(frame, now))
                        continuous["beat_detected"] = beat

                        with torch.inference_mode():
                            speech_probability = float(
                                vad_model(torch.from_numpy(frame), legacy.SAMPLE_RATE).item()
                            )
                        is_speech_raw = speech_probability >= legacy.VAD_THRESHOLD
                        event = endpoint.update(
                            frame,
                            is_speech_raw and rms >= legacy.NEAR_FIELD_MIN_RMS,
                            is_speech_raw,
                        )
                        continuous["speech_detected"] = event in {
                            "speech_start", "speech_continue"
                        }

                        transition = utterance_buffer.update(frame, event)
                        if recognizer is not None and transition is not None:
                            transition_kind, transition_audio = transition
                            if transition_kind == "start":
                                active_utterance_id = recognizer.start(transition_audio)
                                last_result_at = None
                                continuous.update({
                                    "asr_text": "",
                                    "speech_emotion": "unknown",
                                    "keyword": "none",
                                    "semantic_intent": "unknown",
                                    "semantic_intent_confidence": 0.0,
                                    "asr_latency_seconds": None,
                                    "asr_audio_seconds": None,
                                })
                            elif (
                                transition_kind == "feed"
                                and active_utterance_id is not None
                            ):
                                recognizer.feed(active_utterance_id, transition_audio)
                            elif (
                                transition_kind == "final"
                                and active_utterance_id is not None
                            ):
                                recognizer.finish(
                                    active_utterance_id, transition_audio
                                )
                                active_utterance_id = None

                        if event in {"speech_end", "speech_end_forced"}:
                            continuous["speech_detected"] = False

                        if recognizer is not None:
                            last_result_at = _apply_asr_results(
                                continuous,
                                counters,
                                recognizer.poll_all(),
                                now,
                                last_result_at,
                            )

                            info = recognizer.info()
                            continuous["asr_status"] = info["status"]
                            continuous["asr_error"] = info["error"]
                            if last_result_at is not None:
                                age = now - last_result_at
                                continuous["asr_result_age_seconds"] = round(age, 3)
                                if age > stale_seconds:
                                    continuous.update({
                                        "asr_text": "",
                                        "speech_emotion": "unknown",
                                        "keyword": "none",
                                        "semantic_intent": "unknown",
                                        "semantic_intent_confidence": 0.0,
                                    })
                                    last_result_at = None
                        else:
                            info = {"status": "disabled", "error": None, "dropped": 0}

                        if now >= next_publish or is_loud:
                            publish(_legacy_state(
                                "ok", None, counters, continuous, rms=rms,
                                vad_probability=speech_probability,
                                clipping_ratio=clipping_ratio, asr_info=info,
                            ))
                            next_publish = now + publish_period
            except Exception as error:
                endpoint = legacy.SpeechEndpointDetector()
                utterance_buffer.reset(clear_pre_roll=True)
                active_utterance_id = None
                continuous["speech_detected"] = False
                info = recognizer.info() if recognizer is not None else {
                    "status": "disabled", "error": None, "dropped": 0,
                }
                publish(_legacy_state(
                    "reconnecting", f"{type(error).__name__}: {error}",
                    counters, continuous, asr_info=info,
                ))
                stop_event.wait(delay)
                delay = min(float(config["reconnect_max_seconds"]), delay * 2.0)
            finally:
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        process.kill()
    finally:
        remote_sender.close()
        if recognizer is not None:
            recognizer.close()
