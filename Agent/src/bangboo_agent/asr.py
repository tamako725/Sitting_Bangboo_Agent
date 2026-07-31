from __future__ import annotations

from collections import deque
import queue
import re
import sys
import threading
import time
import types
from pathlib import Path

try:
    import coverage
    if not hasattr(coverage, "types") or not hasattr(coverage.types, "Tracer"):
        sys.modules["coverage"] = None
except ImportError:
    pass

import numpy as np


def _install_torchaudio_compat() -> None:
    """Provide the tiny torchaudio surface used by FunASR's audio loader."""
    try:
        import torchaudio  # noqa: F401
        return
    except (ImportError, OSError):
        pass

    import torch

    module = types.ModuleType("torchaudio")
    transforms = types.ModuleType("torchaudio.transforms")
    functional = types.ModuleType("torchaudio.functional")
    compliance = types.ModuleType("torchaudio.compliance")
    kaldi = types.ModuleType("torchaudio.compliance.kaldi")

    def resample(waveform, original_freq: int, new_freq: int):
        if int(original_freq) == int(new_freq):
            return waveform
        one_dimensional = waveform.ndim == 1
        value = waveform.reshape(1, 1, -1) if one_dimensional else waveform.unsqueeze(0)
        target = max(1, round(value.shape[-1] * float(new_freq) / float(original_freq)))
        value = torch.nn.functional.interpolate(
            value, size=target, mode="linear", align_corners=False)
        value = value.squeeze(0)
        return value.squeeze(0) if one_dimensional else value

    class Resample:
        def __init__(self, original_freq: int, new_freq: int, **_kwargs):
            self.original_freq = original_freq
            self.new_freq = new_freq

        def __call__(self, waveform):
            return resample(waveform, self.original_freq, self.new_freq)

    def load(source, **_kwargs):
        import soundfile as sound_file

        samples, sample_rate = sound_file.read(source, dtype="float32", always_2d=True)
        return torch.from_numpy(samples.T.copy()), sample_rate

    functional.resample = resample
    transforms.Resample = Resample
    compliance.kaldi = kaldi
    module.load = load
    module.transforms = transforms
    module.functional = functional
    module.compliance = compliance
    module.__version__ = "agent-compat"
    sys.modules.update({
        "torchaudio": module,
        "torchaudio.transforms": transforms,
        "torchaudio.functional": functional,
        "torchaudio.compliance": compliance,
        "torchaudio.compliance.kaldi": kaldi,
    })

    from ._vendor import kaldi as kaldi_impl

    compliance.kaldi = kaldi_impl
    sys.modules["torchaudio.compliance.kaldi"] = kaldi_impl


EMOTION_TAGS = {
    "HAPPY": "happy", "SAD": "sad", "ANGRY": "angry",
    "NEUTRAL": "neutral", "FEARFUL": "fear", "FEAR": "fear",
    "DISGUSTED": "disgust", "DISGUST": "disgust",
    "SURPRISED": "surprise", "SURPRISE": "surprise",
}
KEYWORDS = {
    "stop": ("停止", "停下", "别动", "不要动", "暂停", "安静"),
    "bangboo": ("邦布", "邦邦", "帮布"),
    "hello": ("你好", "您好", "嗨", "哈喽"),
    "goodbye": ("再见", "拜拜", "晚安"),
}


def extract_emotion(raw_text: str) -> str:
    for tag in re.findall(r"<\|([^|]+)\|>", raw_text or ""):
        if tag.upper() in EMOTION_TAGS:
            return EMOTION_TAGS[tag.upper()]
    return "unknown"


def detect_keyword(text: str) -> str | None:
    compact = re.sub(r"\s+", "", text or "").lower()
    for name, variants in KEYWORDS.items():
        if any(value.lower() in compact for value in variants):
            return name
    return None


def classify_intent(text: str, keyword: str | None = None) -> tuple[str, float]:
    compact = re.sub(r"\s+", "", text or "")
    if not compact:
        return "none", 0.0
    if keyword == "stop":
        return "command_stop", 0.99
    if keyword == "hello" or any(word in compact for word in ("早上好", "下午好", "晚上好")):
        return "greeting", 0.95
    if keyword == "goodbye":
        return "goodbye", 0.95
    if any(word in compact for word in ("真棒", "厉害", "可爱", "做得好", "喜欢你")):
        return "praise", 0.90
    if any(word in compact for word in ("难过", "伤心", "陪陪我", "安慰我")):
        return "comfort_seeking", 0.90
    if any(word in compact for word in ("过来", "坐下", "抬头", "低头", "看这里", "转过来")):
        return "command", 0.90
    if compact.endswith(("吗", "呢", "？", "?")) or any(
            word in compact for word in ("什么", "为什么", "怎么", "哪里", "几时", "多少")):
        return "question", 0.85
    return "none", 0.0


class UtteranceSegmenter:
    """Turns the existing low-cost VAD state into bounded ASR utterances."""

    def __init__(self, sample_rate: int, chunk_ms: int, pre_roll_ms: int,
                 min_seconds: float, max_seconds: float):
        self.sample_rate = int(sample_rate)
        self.min_samples = max(1, int(self.sample_rate * min_seconds))
        self.max_samples = max(self.min_samples, int(self.sample_rate * max_seconds))
        self.pre_roll = deque(maxlen=max(0, round(pre_roll_ms / chunk_ms)))
        self.chunks: list[np.ndarray] = []
        self.in_speech = False
        self.sample_count = 0

    def reset(self) -> None:
        self.chunks.clear()
        self.in_speech = False
        self.sample_count = 0

    def update(self, pcm: bytes, speech: bool, usable: bool = True) -> np.ndarray | None:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if not usable:
            self.reset()
            self.pre_roll.clear()
            return None

        result = None
        if speech and not self.in_speech:
            self.in_speech = True
            self.chunks = [chunk.copy() for chunk in self.pre_roll]
            self.sample_count = sum(len(chunk) for chunk in self.chunks)
        if self.in_speech:
            self.chunks.append(samples.copy())
            self.sample_count += len(samples)
            if not speech or self.sample_count >= self.max_samples:
                utterance = np.concatenate(self.chunks) if self.chunks else np.empty(0, np.float32)
                self.reset()
                if len(utterance) >= self.min_samples:
                    result = np.ascontiguousarray(utterance, dtype=np.float32)
        self.pre_roll.append(samples.copy())
        return result


class AsyncSenseVoice:
    """Loads and runs SenseVoice on one background thread; capture never waits."""

    def __init__(self, config: dict):
        self.config = config
        self.input_queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=1)
        self.result_queue: queue.Queue[dict] = queue.Queue(maxsize=2)
        self.lock = threading.Lock()
        self.status = "loading"
        self.error: str | None = None
        self.dropped = 0
        self.thread = threading.Thread(target=self._run, name="sensevoice-asr", daemon=True)
        self.thread.start()

    def _status(self, value: str, error: str | None = None) -> None:
        with self.lock:
            self.status, self.error = value, error

    def info(self) -> dict:
        with self.lock:
            return {"status": self.status, "error": self.error, "dropped": self.dropped}

    def submit(self, audio: np.ndarray) -> None:
        try:
            self.input_queue.put_nowait(audio)
        except queue.Full:
            try:
                self.input_queue.get_nowait()
            except queue.Empty:
                pass
            with self.lock:
                self.dropped += 1
            try:
                self.input_queue.put_nowait(audio)
            except queue.Full:
                pass

    def poll(self) -> dict | None:
        latest = None
        while True:
            try:
                latest = self.result_queue.get_nowait()
            except queue.Empty:
                return latest

    def _run(self) -> None:
        tensorrt_recognizer = None
        try:
            model_path = Path(self.config["asr_model"])
            if not (model_path / "model.pt").is_file():
                raise FileNotFoundError(f"SenseVoice model is incomplete: {model_path}")
            model = None
            if self.config.get("asr_tensorrt_enabled", False):
                try:
                    from .adapters.tensorrt_sensevoice import TensorRTSenseVoice
                    tensorrt_recognizer = TensorRTSenseVoice(
                        self.config["asr_tensorrt_engine"], model_path
                    )
                    print(
                        "SenseVoice backend=tensorrt "
                        f"engine={self.config['asr_tensorrt_engine']} "
                        "frontend=cuFFT device=Orin",
                        flush=True,
                    )
                except Exception as error:
                    tensorrt_recognizer = None
                    print(
                        "SenseVoice TensorRT unavailable; falling back to CPU: "
                        f"{type(error).__name__}: {error}",
                        flush=True,
                    )
            import torch
            _install_torchaudio_compat()
            from funasr.utils.postprocess_utils import rich_transcription_postprocess

            torch.set_num_threads(max(1, int(self.config.get("asr_threads", 4))))
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
            if tensorrt_recognizer is None:
                import funasr.models.sense_voice.model  # noqa: F401
                from funasr import AutoModel
                model = AutoModel(
                    model=str(model_path),
                    device=self.config.get("asr_fallback_device", "cpu"),
                    disable_update=True,
                    disable_log=True,
                    disable_pbar=True,
                )
            from sentence_transformers import SentenceTransformer
            from .legacy_audio import (IntentClassifier, detect_keyword as legacy_detect_keyword,
                                       extract_emotion_from_raw_text as legacy_extract_emotion)
            intent_path = Path(self.config["intent_model"])
            if not (intent_path / "config.json").is_file():
                raise FileNotFoundError(f"BGE intent model is incomplete: {intent_path}")
            intent_model = SentenceTransformer(str(intent_path))
            intent_classifier = IntentClassifier(intent_model)
            self._status("ready")
        except Exception as error:
            self._status("error", f"{type(error).__name__}: {error}")
            return

        while True:
            audio = self.input_queue.get()
            if audio is None:
                if tensorrt_recognizer is not None:
                    tensorrt_recognizer.close()
                return
            started = time.monotonic()
            self._status("recognizing")
            try:
                if tensorrt_recognizer is not None:
                    raw_text = tensorrt_recognizer.transcribe(
                        audio,
                        language=self.config.get("asr_language", "auto"),
                        use_itn=True,
                    )
                else:
                    result = model.generate(
                        input=audio,
                        cache={},
                        language=self.config.get("asr_language", "auto"),
                        use_itn=True,
                    )
                    raw_text = result[0].get("text", "") if result else ""
                text = rich_transcription_postprocess(raw_text).strip()
                keyword = legacy_detect_keyword(text)
                intent, confidence = intent_classifier.classify(text)
                value = {
                    "text": text, "emotion": legacy_extract_emotion(raw_text), "keyword": keyword,
                    "intent": intent, "intent_confidence": confidence,
                    "latency_seconds": round(time.monotonic() - started, 3),
                    "audio_seconds": round(len(audio) / float(self.config.get("sample_rate", 16000)), 3),
                    "completed_at": time.monotonic(), "error": None,
                }
                self._status("ready")
            except Exception as error:
                value = {
                    "text": "", "emotion": "unknown", "keyword": "none",
                    "intent": "unknown", "intent_confidence": 0.0,
                    "latency_seconds": round(time.monotonic() - started, 3),
                    "audio_seconds": round(len(audio) / float(self.config.get("sample_rate", 16000)), 3),
                    "completed_at": time.monotonic(),
                    "error": f"{type(error).__name__}: {error}",
                }
                self._status("ready", value["error"])
            try:
                self.result_queue.put_nowait(value)
            except queue.Full:
                try:
                    self.result_queue.get_nowait()
                    self.result_queue.put_nowait(value)
                except queue.Empty:
                    pass

    def close(self) -> None:
        try:
            self.input_queue.put_nowait(None)
        except queue.Full:
            try:
                self.input_queue.get_nowait()
                self.input_queue.put_nowait(None)
            except queue.Empty:
                pass
        self.thread.join(timeout=30.0)
