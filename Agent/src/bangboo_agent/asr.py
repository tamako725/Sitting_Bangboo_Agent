from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import gc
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


def _align_floating_module_inputs(model, dtype):
    """Cast floating inputs to the dtype of reduced-precision SeACo modules."""
    import torch

    def cast(value):
        if torch.is_tensor(value) and value.is_floating_point():
            return value.to(dtype=dtype)
        if isinstance(value, tuple) and hasattr(value, "_fields"):
            return type(value)(*(cast(item) for item in value))
        if isinstance(value, tuple):
            return tuple(cast(item) for item in value)
        if isinstance(value, list):
            return [cast(item) for item in value]
        if isinstance(value, dict):
            return {key: cast(item) for key, item in value.items()}
        return value

    def hook(_module, args, kwargs):
        return cast(args), cast(kwargs)

    handles = []
    for module in model.modules():
        state = (*module.parameters(recurse=False), *module.buffers(recurse=False))
        if any(tensor.is_floating_point() for tensor in state):
            handles.append(module.register_forward_pre_hook(hook, with_kwargs=True))
    return handles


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

BANGBOO_FORMS = (
    "邦布", "帮布", "帮部", "帮步", "邦不", "邦部", "邦步", "棒布", "梆布", "浜部",
)
EES_FORMS = (
    "伊埃斯", "伊艾斯", "伊爱斯", "依艾斯", "依爱斯", "衣艾斯", "衣爱斯",
    "伊艾丝", "伊爱丝", "依艾丝", "一艾斯", "一爱斯", "一艾丝", "一爱丝",
    "一爱死", "一艾死", "一爱思", "一艾思", "一爱司", "一艾司",
)
EES_ASCII_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])E\s*[.·]?\s*S(?![A-Za-z0-9])", re.IGNORECASE
)


def normalize_keywords(text: str) -> tuple[str, str]:
    """Conservatively normalize the two robot names after ASR.

    Short/common fragments are intentionally excluded.  In particular this
    must not rewrite 帮助、帆布, 帮不帮, YES, TEST, or ESM.
    """
    value = str(text or "").strip()
    if not value:
        return "", "none"

    keyword = "none"
    for form in BANGBOO_FORMS:
        if form in value:
            value = value.replace(form, "邦布")
            keyword = "邦布"
    if "帮不" in value and "帮不帮" not in value:
        value = value.replace("帮不", "邦布")
        keyword = "邦布"

    for form in EES_FORMS:
        if form in value:
            value = value.replace(form, "伊埃斯")
            if keyword == "none":
                keyword = "伊埃斯"
    value, replacements = EES_ASCII_TOKEN.subn("伊埃斯", value)
    if replacements:
        keyword = "伊埃斯"
    return value, keyword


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


@dataclass(frozen=True)
class _ASRCommand:
    kind: str
    utterance_id: int
    audio: np.ndarray


class StreamingUtteranceBuffer:
    """Build one utterance while retaining real audio before VAD confirmation."""

    def __init__(self, sample_rate: int, frame_samples: int, pre_roll_ms: int):
        frames = max(
            1,
            int(np.ceil(float(pre_roll_ms) * float(sample_rate) / (1000 * frame_samples))),
        )
        self._pre_roll: deque[np.ndarray] = deque(maxlen=frames)
        self._chunks: list[np.ndarray] = []
        self.active = False

    def reset(self, *, clear_pre_roll: bool = False) -> None:
        self._chunks = []
        self.active = False
        if clear_pre_roll:
            self._pre_roll.clear()

    def update(self, frame: np.ndarray, event: str) -> tuple[str, np.ndarray] | None:
        samples = np.ascontiguousarray(frame, dtype=np.float32)
        self._pre_roll.append(samples.copy())
        if event == "speech_start":
            prefix = np.concatenate(tuple(self._pre_roll)).astype(np.float32, copy=False)
            self._chunks = [prefix]
            self.active = True
            return "start", np.ascontiguousarray(prefix)
        if not self.active:
            return None
        if event in {"speech_continue", "speech_end", "speech_end_forced"}:
            self._chunks.append(samples.copy())
        if event in {"speech_end", "speech_end_forced"}:
            utterance = np.concatenate(self._chunks).astype(np.float32, copy=False)
            self.reset()
            return "final", np.ascontiguousarray(utterance)
        if event == "speech_continue":
            return "feed", samples
        return None


class AsyncParaformerASR:
    """Online partials plus one SeACo final pass on a background thread."""

    def __init__(
        self,
        config: dict,
        *,
        model_factory=None,
        intent_factory=None,
        intent_classifier_factory=None,
    ):
        self.config = config
        self.input_queue: queue.Queue[_ASRCommand | None] = queue.Queue(maxsize=1024)
        self.result_queue: queue.Queue[dict] = queue.Queue(maxsize=64)
        self.lock = threading.Lock()
        self.status = "loading"
        self.error: str | None = None
        self.dropped = 0
        legacy_device = str(config.get("asr_device", "cpu"))
        self.online_device = str(config.get("asr_online_device", legacy_device))
        self.hotword_requested_device = str(
            config.get("asr_hotword_device", legacy_device)
        )
        self.hotword_device = self.hotword_requested_device
        self.hotword_fallback_device = str(
            config.get("asr_hotword_fallback_device", "cpu")
        )
        self.hotword_precision = str(
            config.get("asr_hotword_precision", "fp32")
        ).lower()
        self.intent_device = str(config.get("intent_device", legacy_device))
        self.device_fallback_reason: str | None = None
        self._next_utterance_id = 0
        self._final_submitted: set[int] = set()
        self._model_factory = model_factory
        self._intent_factory = intent_factory
        self._intent_classifier_factory = intent_classifier_factory
        self.thread = threading.Thread(
            target=self._run, name="paraformer-asr", daemon=True
        )
        self.thread.start()

    def _status(self, value: str, error: str | None = None) -> None:
        with self.lock:
            self.status, self.error = value, error

    def info(self) -> dict:
        with self.lock:
            return {
                "status": self.status,
                "error": self.error,
                "dropped": self.dropped,
                "online_device": self.online_device,
                "hotword_requested_device": self.hotword_requested_device,
                "hotword_device": self.hotword_device,
                "hotword_precision": self.hotword_precision,
                "intent_device": self.intent_device,
                "device_fallback_reason": self.device_fallback_reason,
            }

    def _set_hotword_device(
        self, device: str, fallback_reason: str | None = None
    ) -> None:
        with self.lock:
            self.hotword_device = device
            self.device_fallback_reason = fallback_reason

    def _enqueue(self, command: _ASRCommand, *, final: bool = False) -> bool:
        try:
            self.input_queue.put_nowait(command)
            return True
        except queue.Full:
            with self.lock:
                self.dropped += 1
                if final:
                    self.error = "ASR command queue full; final utterance dropped"
            return False

    def start(self, audio: np.ndarray) -> int:
        with self.lock:
            self._next_utterance_id += 1
            utterance_id = self._next_utterance_id
        self._enqueue(
            _ASRCommand("start", utterance_id, np.ascontiguousarray(audio, dtype=np.float32))
        )
        return utterance_id

    def feed(self, utterance_id: int, audio: np.ndarray) -> bool:
        return self._enqueue(
            _ASRCommand(
                "feed", int(utterance_id), np.ascontiguousarray(audio, dtype=np.float32)
            )
        )

    def finish(self, utterance_id: int, audio: np.ndarray) -> bool:
        utterance_id = int(utterance_id)
        with self.lock:
            if utterance_id in self._final_submitted:
                return False
            self._final_submitted.add(utterance_id)
        enqueued = self._enqueue(
            _ASRCommand(
                "final", utterance_id, np.ascontiguousarray(audio, dtype=np.float32)
            ),
            final=True,
        )
        if not enqueued:
            with self.lock:
                self._final_submitted.discard(utterance_id)
        return enqueued

    def poll_all(self) -> list[dict]:
        values = []
        while True:
            try:
                values.append(self.result_queue.get_nowait())
            except queue.Empty:
                return values

    @staticmethod
    def _model_text(result) -> str:
        raw = result[0].get("text", "") if result else ""
        return str(raw or "").replace(" ", "").strip()

    def _put_result(self, value: dict) -> None:
        try:
            self.result_queue.put_nowait(value)
        except queue.Full:
            try:
                self.result_queue.get_nowait()
                self.result_queue.put_nowait(value)
            except (queue.Empty, queue.Full):
                pass

    def _run(self) -> None:
        try:
            online_path = Path(self.config["asr_online_model"])
            hotword_path = Path(self.config["asr_hotword_model"])
            intent_path = Path(self.config["intent_model"])
            for label, model_path in (
                ("online Paraformer", online_path),
                ("SeACo hotword Paraformer", hotword_path),
            ):
                required = ("model.pt", "config.yaml", "configuration.json")
                missing = [name for name in required if not (model_path / name).is_file()]
                if missing:
                    raise FileNotFoundError(
                        f"local {label} model is incomplete at {model_path}; "
                        "automatic downloads are disabled; missing: " + ", ".join(missing)
                    )
            if not (intent_path / "config.json").is_file():
                raise FileNotFoundError(
                    f"local BGE intent model is incomplete at {intent_path}; "
                    "automatic downloads are disabled"
                )

            import torch
            _install_torchaudio_compat()

            torch.set_num_threads(max(1, int(self.config.get("asr_threads", 4))))
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
            for label, device in (
                ("online Paraformer", self.online_device),
                ("BGE intent", self.intent_device),
            ):
                if device.startswith("cuda") and not torch.cuda.is_available():
                    raise RuntimeError(
                        f"configured {label} device {device!r} is unavailable"
                    )
            if self.hotword_precision not in {"fp32", "bf16"}:
                raise ValueError("asr_hotword_precision must be fp32 or bf16")
            if self.hotword_precision == "bf16":
                if not self.hotword_device.startswith("cuda"):
                    raise ValueError("SeACo BF16 requires asr_hotword_device=cuda")
                if not self.hotword_fallback_device.startswith("cuda"):
                    raise ValueError(
                        "SeACo BF16 cannot use a CPU fallback; configure the "
                        "fallback device as cuda"
                    )
                if not torch.cuda.is_available():
                    raise RuntimeError("SeACo BF16 requires an available CUDA device")
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError("the configured CUDA device does not support BF16")
            if (
                self.hotword_device.startswith("cuda")
                and not torch.cuda.is_available()
            ):
                if self.hotword_fallback_device == self.hotword_device:
                    raise RuntimeError(
                        f"configured SeACo device {self.hotword_device!r} is unavailable"
                    )
                self._set_hotword_device(
                    self.hotword_fallback_device,
                    f"CUDA unavailable; fell back from "
                    f"{self.hotword_requested_device} to "
                    f"{self.hotword_fallback_device}",
                )
            if self._model_factory is None:
                from funasr import AutoModel

                model_factory = AutoModel
            else:
                model_factory = self._model_factory
            common = {
                "disable_update": True,
                "disable_log": True,
                "disable_pbar": True,
            }
            hotword_common = {
                **common,
                "bf16": self.hotword_precision == "bf16",
            }
            online_model = model_factory(
                model=str(online_path), device=self.online_device, **common
            )
            try:
                hotword_model = model_factory(
                    model=str(hotword_path),
                    device=self.hotword_device,
                    **hotword_common,
                )
            except Exception as error:
                if self.hotword_device == self.hotword_fallback_device:
                    raise
                failed_device = self.hotword_device
                hotword_model = model_factory(
                    model=str(hotword_path),
                    device=self.hotword_fallback_device,
                    **hotword_common,
                )
                self._set_hotword_device(
                    self.hotword_fallback_device,
                    f"{type(error).__name__} while loading {failed_device}; "
                    f"fell back to {self.hotword_fallback_device}",
                )
            hotword_precision_handles = []
            if self.hotword_precision == "bf16":
                hotword_precision_handles = _align_floating_module_inputs(
                    hotword_model.model, torch.bfloat16
                )

            if self._intent_factory is None:
                from sentence_transformers import SentenceTransformer

                intent_model = SentenceTransformer(
                    str(intent_path),
                    device=self.intent_device,
                    local_files_only=True,
                )
            else:
                intent_model = self._intent_factory(
                    str(intent_path), device=self.intent_device
                )
            if self._intent_classifier_factory is None:
                from .legacy_audio import IntentClassifier

                intent_classifier = IntentClassifier(intent_model)
            else:
                intent_classifier = self._intent_classifier_factory(intent_model)
            self._status("ready")
        except Exception as error:
            self._status("error", f"{type(error).__name__}: {error}")
            return

        sample_rate = float(self.config.get("sample_rate", 16000))
        stream_chunk_samples = max(
            1, int(self.config.get("asr_stream_chunk_samples", 9600))
        )
        hotwords = str(self.config.get("asr_hotwords", "邦布 伊埃斯"))
        language = str(self.config.get("asr_language", "zh"))
        current_id: int | None = None
        stream_cache: dict = {}
        stream_buffer = np.empty(0, dtype=np.float32)
        partial_text = ""

        def feed_online(audio: np.ndarray) -> None:
            nonlocal stream_buffer, partial_text
            if audio.size:
                stream_buffer = np.concatenate((stream_buffer, audio))
            while len(stream_buffer) >= stream_chunk_samples:
                chunk = stream_buffer[:stream_chunk_samples].copy()
                stream_buffer = stream_buffer[stream_chunk_samples:]
                result = online_model.generate(
                    input=chunk,
                    cache=stream_cache,
                    is_final=False,
                    chunk_size=[0, 10, 5],
                    encoder_chunk_look_back=4,
                    decoder_chunk_look_back=1,
                    language=language,
                )
                piece = self._model_text(result)
                if piece:
                    partial_text += piece
                    normalized, _ = normalize_keywords(partial_text)
                    self._put_result({
                        "utterance_id": current_id,
                        "final": False,
                        "text": normalized,
                        "emotion": "unknown",
                        "keyword": "none",
                        "intent": "unknown",
                        "intent_confidence": 0.0,
                        "latency_seconds": None,
                        "audio_seconds": None,
                        "completed_at": time.monotonic(),
                        "error": None,
                    })

        while True:
            command = self.input_queue.get()
            if command is None:
                return
            if command.kind == "start":
                current_id = command.utterance_id
                stream_cache = {}
                stream_buffer = np.empty(0, dtype=np.float32)
                partial_text = ""
                self._status("streaming")
                try:
                    feed_online(command.audio)
                except Exception as error:
                    self._status("streaming", f"online: {type(error).__name__}: {error}")
                continue
            if command.utterance_id != current_id:
                continue
            if command.kind == "feed":
                try:
                    feed_online(command.audio)
                except Exception as error:
                    self._status("streaming", f"online: {type(error).__name__}: {error}")
                continue
            if command.kind != "final":
                continue

            started = time.monotonic()
            self._status("recognizing")
            try:
                generate_args = {
                    "input": command.audio,
                    "cache": {},
                    "language": language,
                    "use_itn": True,
                    "hotword": hotwords,
                }
                try:
                    result = hotword_model.generate(**generate_args)
                except Exception as gpu_error:
                    if self.hotword_device == self.hotword_fallback_device:
                        raise
                    failed_device = self.hotword_device
                    hotword_model = None
                    gc.collect()
                    if failed_device.startswith("cuda"):
                        torch.cuda.empty_cache()
                    hotword_model = model_factory(
                        model=str(hotword_path),
                        device=self.hotword_fallback_device,
                        **hotword_common,
                    )
                    result = hotword_model.generate(**generate_args)
                    self._set_hotword_device(
                        self.hotword_fallback_device,
                        f"{type(gpu_error).__name__} during inference on "
                        f"{failed_device}; fell back to "
                        f"{self.hotword_fallback_device}",
                    )
                text, keyword = normalize_keywords(self._model_text(result))
                intent, confidence = intent_classifier.classify(text)
                value = {
                    "utterance_id": command.utterance_id,
                    "final": True,
                    "text": text, "emotion": "unknown", "keyword": keyword,
                    "intent": intent, "intent_confidence": confidence,
                    "latency_seconds": round(time.monotonic() - started, 3),
                    "audio_seconds": round(len(command.audio) / sample_rate, 3),
                    "completed_at": time.monotonic(), "error": None,
                }
                self._status("ready")
            except Exception as error:
                value = {
                    "utterance_id": command.utterance_id,
                    "final": True,
                    "text": "", "emotion": "unknown", "keyword": "none",
                    "intent": "unknown", "intent_confidence": 0.0,
                    "latency_seconds": round(time.monotonic() - started, 3),
                    "audio_seconds": round(len(command.audio) / sample_rate, 3),
                    "completed_at": time.monotonic(),
                    "error": f"{type(error).__name__}: {error}",
                }
                self._status("ready", value["error"])
            self._put_result(value)
            current_id = None
            with self.lock:
                self._final_submitted.discard(command.utterance_id)

    def close(self) -> None:
        try:
            self.input_queue.put_nowait(None)
        except queue.Full:
            try:
                self.input_queue.get_nowait()
                self.input_queue.put_nowait(None)
            except queue.Empty:
                pass
        self.thread.join(timeout=2.0)


class AsyncSenseVoiceASR:
    """Run the complete local SenseVoice model behind the current C-line API."""

    def __init__(self, config: dict):
        self.config = config
        self.input_queue: queue.Queue[tuple[int, np.ndarray] | None] = queue.Queue(maxsize=1)
        self.result_queue: queue.Queue[dict] = queue.Queue(maxsize=2)
        self.lock = threading.Lock()
        self.status = "loading"
        self.error: str | None = None
        self.dropped = 0
        self._next_utterance_id = 0
        self.thread = threading.Thread(
            target=self._run, name="sensevoice-asr", daemon=True
        )
        self.thread.start()

    def _status(self, value: str, error: str | None = None) -> None:
        with self.lock:
            self.status, self.error = value, error

    def info(self) -> dict:
        with self.lock:
            return {"status": self.status, "error": self.error, "dropped": self.dropped}

    def start(self, _audio: np.ndarray) -> int:
        with self.lock:
            self._next_utterance_id += 1
            return self._next_utterance_id

    def feed(self, _utterance_id: int, _audio: np.ndarray) -> bool:
        return True

    def finish(self, utterance_id: int, audio: np.ndarray) -> bool:
        item = (int(utterance_id), np.ascontiguousarray(audio, dtype=np.float32))
        try:
            self.input_queue.put_nowait(item)
            return True
        except queue.Full:
            try:
                self.input_queue.get_nowait()
            except queue.Empty:
                pass
            with self.lock:
                self.dropped += 1
            try:
                self.input_queue.put_nowait(item)
                return True
            except queue.Full:
                return False

    def poll_all(self) -> list[dict]:
        values = []
        while True:
            try:
                values.append(self.result_queue.get_nowait())
            except queue.Empty:
                return values

    def _put_result(self, value: dict) -> None:
        try:
            self.result_queue.put_nowait(value)
        except queue.Full:
            try:
                self.result_queue.get_nowait()
                self.result_queue.put_nowait(value)
            except (queue.Empty, queue.Full):
                pass

    def _run(self) -> None:
        tensorrt_recognizer = None
        try:
            model_path = Path(self.config["asr_model"])
            model_file = model_path / "model.pt"
            if not model_file.is_file() or model_file.stat().st_size < 1_000_000:
                raise FileNotFoundError(f"SenseVoice model is incomplete: {model_path}")
            model = None
            if self.config.get("asr_tensorrt_enabled", False):
                try:
                    from .adapters.tensorrt_sensevoice import TensorRTSenseVoice
                    tensorrt_recognizer = TensorRTSenseVoice(
                        self.config["asr_tensorrt_engine"], model_path
                    )
                    print(
                        "SenseVoice backend=tensorrt frontend=cuFFT device=Orin",
                        flush=True,
                    )
                except Exception as error:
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
            from .legacy_audio import IntentClassifier

            intent_path = Path(self.config["intent_model"])
            if not (intent_path / "config.json").is_file():
                raise FileNotFoundError(f"BGE intent model is incomplete: {intent_path}")
            intent_model = SentenceTransformer(
                str(intent_path), device="cpu", local_files_only=True
            )
            intent_classifier = IntentClassifier(intent_model)
            self._status("ready")
        except Exception as error:
            self._status("error", f"{type(error).__name__}: {error}")
            return

        while True:
            item = self.input_queue.get()
            if item is None:
                if tensorrt_recognizer is not None:
                    tensorrt_recognizer.close()
                return
            utterance_id, audio = item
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
                text, keyword = normalize_keywords(text)
                if keyword == "none":
                    keyword = detect_keyword(text) or "none"
                intent, confidence = intent_classifier.classify(text)
                value = {
                    "utterance_id": utterance_id,
                    "final": True,
                    "text": text,
                    "emotion": extract_emotion(raw_text),
                    "keyword": keyword,
                    "intent": intent,
                    "intent_confidence": confidence,
                    "latency_seconds": round(time.monotonic() - started, 3),
                    "audio_seconds": round(
                        len(audio) / float(self.config.get("sample_rate", 16000)), 3
                    ),
                    "completed_at": time.monotonic(),
                    "error": None,
                }
                self._status("ready")
            except Exception as error:
                value = {
                    "utterance_id": utterance_id,
                    "final": True,
                    "text": "",
                    "emotion": "unknown",
                    "keyword": "none",
                    "intent": "unknown",
                    "intent_confidence": 0.0,
                    "latency_seconds": round(time.monotonic() - started, 3),
                    "audio_seconds": round(
                        len(audio) / float(self.config.get("sample_rate", 16000)), 3
                    ),
                    "completed_at": time.monotonic(),
                    "error": f"{type(error).__name__}: {error}",
                }
                self._status("ready", value["error"])
            self._put_result(value)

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


# Compatibility import retained for callers using the former class name.
AsyncSenseVoice = AsyncSenseVoiceASR
