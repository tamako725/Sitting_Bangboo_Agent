#!/usr/bin/env python3
"""Capture a laptop microphone and publish Bangboo C-line states over HTTP."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time
import uuid

import numpy as np


AGENT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_ROOT / "src"))


class LatestSender:
    def __init__(self, endpoint: str, token: str, timeout: float):
        self.endpoint = endpoint
        self.token = token
        self.timeout = timeout
        self.pending: queue.Queue[dict | None] = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="remote-audio-http", daemon=True)
        self.last_error: str | None = None

    def start(self) -> None:
        self.thread.start()

    def submit(self, payload: dict) -> None:
        try:
            self.pending.put_nowait(payload)
            return
        except queue.Full:
            pass
        try:
            self.pending.get_nowait()
        except queue.Empty:
            pass
        try:
            self.pending.put_nowait(payload)
        except queue.Full:
            pass

    def close(self) -> None:
        self.stop_event.set()
        try:
            self.pending.put_nowait(None)
        except queue.Full:
            pass
        self.thread.join(timeout=3.0)

    def _run(self) -> None:
        import requests

        session = requests.Session()
        current = None
        retry_at = 0.0
        while not self.stop_event.is_set():
            try:
                newer = self.pending.get(timeout=0.1 if current is None else 0.0)
                if newer is None:
                    return
                current = newer
            except queue.Empty:
                pass
            if current is None or time.monotonic() < retry_at:
                time.sleep(0.02)
                continue
            try:
                response = session.post(
                    self.endpoint, json=current,
                    headers={"Authorization": f"Bearer {self.token}"},
                    timeout=(self.timeout, self.timeout),
                )
                response.raise_for_status()
                self.last_error = None
                current = None
            except Exception as error:  # The audio loop must survive Ethernet reconnects.
                message = f"{type(error).__name__}: {error}"
                if message != self.last_error:
                    print(f"[remote-audio] send failed: {message}", file=sys.stderr, flush=True)
                    self.last_error = message
                retry_at = time.monotonic() + 0.5
        session.close()


def parse_device(value: str):
    try:
        return int(value)
    except ValueError:
        return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=os.environ.get(
        "BANGBOO_AUDIO_ENDPOINT",
        "http://192.168.50.2:8879/api/v1/perception/audio",
    ))
    parser.add_argument("--token", default=os.environ.get("BANGBOO_AUDIO_TOKEN"))
    parser.add_argument("--device", default=os.environ.get("BANGBOO_MIC_DEVICE"))
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--source", default="orin")
    parser.add_argument("--session-id", default=uuid.uuid4().hex)
    parser.add_argument("--publish-fps", type=float, default=10.0)
    parser.add_argument("--http-timeout", type=float, default=2.0)
    parser.add_argument("--asr-device", default="cpu")
    parser.add_argument("--asr-threads", type=int, default=4)
    parser.add_argument("--sensevoice-model", type=Path,
                        default=AGENT_ROOT / "models" / "SenseVoiceSmall")
    parser.add_argument("--intent-model", type=Path,
                        default=AGENT_ROOT / "models" / "bge-small-zh-v1.5")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    import sounddevice as sd

    if args.list_devices:
        print(sd.query_devices())
        return 0
    if not args.token:
        raise SystemExit("set BANGBOO_AUDIO_TOKEN or pass --token")
    if args.publish_fps <= 0:
        raise SystemExit("--publish-fps must be positive")

    from bangboo_agent.asr import AsyncSenseVoice, _install_torchaudio_compat
    from bangboo_agent import legacy_audio as legacy
    import torch
    from silero_vad import load_silero_vad

    for model, marker in ((args.sensevoice_model, "model.pt"),
                          (args.intent_model, "config.json")):
        if not (model / marker).is_file():
            raise SystemExit(f"model is incomplete: {model}")

    _install_torchaudio_compat()
    torch.set_num_threads(1)
    vad_model = load_silero_vad()
    endpoint = legacy.SpeechEndpointDetector()
    loud_detector = legacy.LoudNoiseDetector()
    beat_detector = legacy.BeatDetector()
    recognizer = AsyncSenseVoice({
        "asr_model": str(args.sensevoice_model.resolve()),
        "intent_model": str(args.intent_model.resolve()),
        "asr_device": args.asr_device,
        "asr_threads": args.asr_threads,
        "asr_language": "auto",
        "sample_rate": legacy.SAMPLE_RATE,
    })
    sender = LatestSender(args.endpoint, args.token, args.http_timeout)
    sender.start()

    frames: queue.Queue[bytes] = queue.Queue(maxsize=64)
    stopping = threading.Event()

    def request_stop(*_unused) -> None:
        stopping.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def callback(indata, frame_count, _time_info, status) -> None:
        if status:
            print(f"[remote-audio] microphone: {status}", file=sys.stderr, flush=True)
        if frame_count != legacy.FRAME_SIZE:
            return
        block = bytes(indata)
        try:
            frames.put_nowait(block)
        except queue.Full:
            try:
                frames.get_nowait()
                frames.put_nowait(block)
            except queue.Empty:
                pass

    counters = {
        "loud_noise": 0, "keyword_just_detected": 0,
        "command_stop_just_detected": 0, "environmental_play_just_detected": 0,
    }
    state = {
        "speech_detected": False, "speech_directed_to_robot": "unknown",
        "asr_text": "", "speech_emotion": "unknown", "keyword": "none",
        "beat_detected": False, "semantic_intent": "unknown",
        "semantic_intent_confidence": 0.0, "asr_status": "loading",
        "asr_error": None, "asr_latency_seconds": None, "asr_audio_seconds": None,
        "recognizer": "remote_silero_sensevoice_bge",
    }
    sequence = 0
    next_publish = 0.0
    last_result_at = None
    result_ttl = 5.0
    minimum_samples = round(0.35 * legacy.SAMPLE_RATE)
    device = parse_device(args.device) if args.device else None

    print(f"[remote-audio] endpoint={args.endpoint}")
    print(f"[remote-audio] session={args.session_id} device={device or 'default'}")
    try:
        with sd.RawInputStream(
            samplerate=legacy.SAMPLE_RATE, blocksize=legacy.FRAME_SIZE,
            device=device, channels=1, dtype="int16", callback=callback,
        ):
            while not stopping.is_set():
                try:
                    pcm = frames.get(timeout=0.1)
                except queue.Empty:
                    continue
                now = time.monotonic()
                raw = np.frombuffer(pcm, dtype="<i2")
                clipping_ratio = float((np.abs(raw.astype(np.int32)) >= 32000).mean())
                frame = raw.astype(np.float32) / 32768.0
                loud, debug = loud_detector.update(frame, now)
                if loud:
                    counters["loud_noise"] += 1
                beat = bool(beat_detector.update(frame, now))
                state["beat_detected"] = beat
                with torch.inference_mode():
                    probability = float(vad_model(torch.from_numpy(frame), legacy.SAMPLE_RATE).item())
                speech = probability >= legacy.VAD_THRESHOLD
                event = endpoint.update(
                    frame, speech and debug["rms"] >= legacy.NEAR_FIELD_MIN_RMS, speech)
                state["speech_detected"] = event in {"speech_start", "speech_continue"}
                if event in {"speech_end", "speech_end_forced"}:
                    audio = endpoint.get_buffered_audio()
                    if len(audio) >= minimum_samples:
                        recognizer.submit(audio)

                result = recognizer.poll()
                if result is not None:
                    last_result_at = now
                    state.update({
                        "asr_text": result["text"], "speech_emotion": result["emotion"],
                        "keyword": result["keyword"], "semantic_intent": result["intent"],
                        "semantic_intent_confidence": result["intent_confidence"],
                        "asr_latency_seconds": result["latency_seconds"],
                        "asr_audio_seconds": result["audio_seconds"],
                    })
                    if result["keyword"] != "none":
                        counters["keyword_just_detected"] += 1
                    if result["intent"] == "command_stop":
                        counters["command_stop_just_detected"] += 1
                    if result["intent"] == "environmental_play":
                        counters["environmental_play_just_detected"] += 1
                    next_publish = 0.0
                info = recognizer.info()
                state["asr_status"], state["asr_error"] = info["status"], info["error"]
                if last_result_at is not None and now - last_result_at > result_ttl:
                    state.update({
                        "asr_text": "", "speech_emotion": "unknown", "keyword": "none",
                        "semantic_intent": "unknown", "semantic_intent_confidence": 0.0,
                    })
                    last_result_at = None
                state.update({
                    "rms": round(debug["rms"] * 32768.0, 2),
                    "rms_normalized": round(debug["rms"], 6),
                    "vad_probability": round(probability, 4),
                    "clipping_ratio": round(clipping_ratio, 4),
                    "asr_dropped_utterances": info["dropped"],
                })
                if now >= next_publish:
                    sequence += 1
                    sender.submit({
                        "source": args.source, "session_id": args.session_id,
                        "sequence": sequence, "captured_at": time.time(),
                        "monotonic_at": now,
                        "state": dict(state), "event_counters": dict(counters),
                    })
                    next_publish = now + 1.0 / args.publish_fps
    finally:
        recognizer.close()
        sender.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
