from __future__ import annotations

import asyncio
import time

import numpy as np

from .adapters.audio import StreamingUtteranceBuffer
from .asr import AsyncParaformerASR
from .experience import ExperienceEngine


class WebAudioBridge:
    """One-client Windows PCM bridge using the production VAD/ASR classes."""

    def __init__(self, config: dict, experience: ExperienceEngine):
        self.config = config
        self.experience = experience
        self.recognizer = AsyncParaformerASR(config)
        self._client_lock = asyncio.Lock()

    def close(self) -> None:
        self.recognizer.close()

    async def session(self, ws) -> None:
        if self._client_lock.locked():
            await ws.send_json({"type": "guide", "level": "error", "text": "已有一个麦克风客户端连接"})
            await ws.close()
            return
        async with self._client_lock:
            await self._run_session(ws)

    async def _run_session(self, ws) -> None:
        from . import legacy_audio as legacy
        import torch
        from silero_vad import load_silero_vad

        vad_model = load_silero_vad()
        endpoint = legacy.SpeechEndpointDetector()
        utterance = StreamingUtteranceBuffer(
            legacy.SAMPLE_RATE, legacy.FRAME_SIZE,
            int(self.config.get("asr_pre_roll_ms", 200)),
        )
        frame_size = legacy.FRAME_SIZE
        pending = np.empty(0, np.float32)
        active_id = None
        latest_text = ""
        latest_intent = "unknown"
        latest_confidence = 0.0
        latest_keyword = "none"
        last_meter = 0.0
        sequence = 0
        await ws.send_json({
            "type": "ready", "text": "音频链路已连接，请开始说话。",
            "sample_rate": legacy.SAMPLE_RATE, "format": "float32le",
        })

        async for message in ws:
            if message.type.name == "BINARY" and message.data:
                block = np.frombuffer(message.data, dtype="<f4")
                if not np.isfinite(block).all():
                    continue
                pending = np.concatenate((pending, block))
            elif message.type.name == "TEXT":
                continue
            else:
                break

            while len(pending) >= frame_size:
                frame, pending = pending[:frame_size].copy(), pending[frame_size:]
                now = time.monotonic()
                rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
                with torch.inference_mode():
                    probability = float(vad_model(torch.from_numpy(frame), legacy.SAMPLE_RATE).item())
                raw_speech = probability >= legacy.VAD_THRESHOLD
                event = endpoint.update(
                    frame,
                    raw_speech and rms >= legacy.NEAR_FIELD_MIN_RMS,
                    raw_speech,
                )
                transition = utterance.update(frame, event)
                if transition is not None:
                    kind, audio = transition
                    if kind == "start":
                        active_id = self.recognizer.start(audio)
                        latest_text = ""
                        await ws.send_json({"type": "guide", "level": "listening", "text": "检测到声音，正在聆听。"})
                    elif kind == "feed" and active_id is not None:
                        self.recognizer.feed(active_id, audio)
                    elif kind == "final" and active_id is not None:
                        self.recognizer.finish(active_id, audio)
                        active_id = None
                        await ws.send_json({"type": "guide", "level": "recognizing", "text": "正在生成 SeACo 终稿。"})

                for result in self.recognizer.poll_all():
                    latest_text = result["text"]
                    if result["final"]:
                        latest_intent = result["intent"]
                        latest_confidence = result["intent_confidence"]
                        latest_keyword = result["keyword"]
                        await ws.send_json({"type": "result", **result})
                    else:
                        await ws.send_json({"type": "partial", "text": latest_text})

                if now - last_meter >= 0.12:
                    last_meter = now
                    await ws.send_json({
                        "type": "meter", "phase": (
                            "speaking" if event in {"speech_start", "speech_continue"}
                            else self.recognizer.info()["status"]
                        ),
                        "rms": round(rms, 6), "vad": round(probability, 4),
                        "asr_status": self.recognizer.info()["status"],
                    })

                sequence += 1
                snapshot = self._snapshot(
                    sequence, event in {"speech_start", "speech_continue"},
                    latest_text, latest_intent, latest_confidence, latest_keyword,
                )
                decision = self.experience.update(snapshot, now)
                if transition is not None or latest_text:
                    await ws.send_json({"type": "agent_state", "result": decision})

    @staticmethod
    def _snapshot(sequence: int, speaking: bool, text: str, intent: str,
                  confidence: float, keyword: str) -> dict:
        return {
            "sequence": sequence, "monotonic_at": time.monotonic(),
            "lines": {
                "B": {"stale": False, "data": {}},
                "C": {"stale": False, "data": {"state": {
                    "speech_detected": speaking, "asr_text": text,
                    "semantic_intent": intent,
                    "semantic_intent_confidence": confidence,
                    "keyword": keyword,
                }}},
                "D": {"stale": False, "data": {}},
            },
        }
