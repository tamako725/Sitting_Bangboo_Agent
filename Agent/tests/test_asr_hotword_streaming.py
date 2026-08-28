from __future__ import annotations

import time

import numpy as np

from bangboo_agent.adapters.audio import _apply_asr_results
from bangboo_agent.asr import (
    AsyncParaformerASR,
    StreamingUtteranceBuffer,
    normalize_keywords,
)


def _model_tree(tmp_path):
    online = tmp_path / "online"
    hotword = tmp_path / "hotword"
    intent = tmp_path / "intent"
    for path in (online, hotword):
        path.mkdir()
        for name in ("model.pt", "config.yaml", "configuration.json"):
            (path / name).write_bytes(b"test")
    intent.mkdir()
    (intent / "config.json").write_text("{}", encoding="utf-8")
    return online, hotword, intent


def _wait_until(predicate, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    return None


def test_keyword_normalization_is_conservative():
    assert normalize_keywords("帮布你好") == ("邦布你好", "邦布")
    assert normalize_keywords("请问 E S 在吗") == ("请问 伊埃斯 在吗", "伊埃斯")
    assert normalize_keywords("一爱思过来") == ("伊埃斯过来", "伊埃斯")
    for ordinary in ("帮不帮", "帮助", "帆布", "YES", "TEST", "ESM"):
        assert normalize_keywords(ordinary) == (ordinary, "none")


def test_stream_buffer_includes_500ms_before_confirmed_start():
    buffer = StreamingUtteranceBuffer(16000, 512, 500)
    for index in range(15):
        assert buffer.update(np.full(512, index, np.float32), "silence") is None

    kind, prefix = buffer.update(np.full(512, 15, np.float32), "speech_start")
    assert kind == "start"
    assert len(prefix) == 16 * 512
    assert prefix[0] == 0.0
    assert prefix[-1] == 15.0

    assert buffer.update(np.full(512, 16, np.float32), "speech_continue")[0] == "feed"
    kind, final = buffer.update(np.full(512, 17, np.float32), "speech_end")
    assert kind == "final"
    assert len(final) == 18 * 512
    assert final[-1] == 17.0


def test_partial_text_cannot_raise_events_or_replace_final_semantics():
    continuous = {
        "asr_text": "old",
        "speech_emotion": "unknown",
        "keyword": "none",
        "semantic_intent": "unknown",
        "semantic_intent_confidence": 0.0,
        "speech_directed_to_robot": "unknown",
        "asr_latency_seconds": None,
        "asr_audio_seconds": None,
    }
    counters = {
        "keyword_just_detected": 0,
        "command_stop_just_detected": 0,
        "environmental_play_just_detected": 0,
    }
    partial = {
        "final": False,
        "text": "邦布停下",
        "emotion": "unknown",
        "keyword": "邦布",
        "intent": "command_stop",
        "intent_confidence": 1.0,
        "latency_seconds": None,
        "audio_seconds": None,
    }

    assert _apply_asr_results(continuous, counters, [partial], 1.0, None) is None
    assert continuous["asr_text"] == "邦布停下"
    assert continuous["keyword"] == "none"
    assert continuous["semantic_intent"] == "unknown"
    assert all(value == 0 for value in counters.values())


def test_online_partial_and_seaco_final_are_local_async_and_final_runs_once(tmp_path):
    online_path, hotword_path, intent_path = _model_tree(tmp_path)
    calls = {"online": [], "hotword": []}

    class FakeModel:
        def __init__(self, role):
            self.role = role

        def generate(self, **kwargs):
            calls[self.role].append(kwargs)
            if self.role == "online":
                return [{"text": "帮布"}]
            return [{"text": "请问 E S 在吗"}]

    loaded_devices = {}

    def model_factory(*, model, **kwargs):
        assert kwargs["disable_update"] is True
        role = "online" if model == str(online_path) else "hotword"
        loaded_devices[role] = kwargs["device"]
        return FakeModel(role)

    class FakeIntentModel:
        def encode(self, texts, normalize_embeddings=True):
            assert normalize_embeddings is True
            return np.tile(np.array([[1.0, 0.0]], np.float32), (len(texts), 1))

    class FakeIntentClassifier:
        def classify(self, text):
            return ("greeting", 0.9) if text else ("unknown", 0.0)

    recognizer = AsyncParaformerASR(
        {
            "asr_online_model": str(online_path),
            "asr_hotword_model": str(hotword_path),
            "intent_model": str(intent_path),
            "asr_device": "cpu",
            "asr_online_device": "cpu",
            "asr_hotword_device": "cpu:hotword-test",
            "intent_device": "cpu:intent-test",
            "asr_hotwords": "邦布 伊埃斯",
            "asr_language": "zh",
            "asr_stream_chunk_samples": 4,
            "sample_rate": 16,
        },
        model_factory=model_factory,
        intent_factory=lambda *_args, **_kwargs: FakeIntentModel(),
        intent_classifier_factory=lambda _model: FakeIntentClassifier(),
    )
    try:
        assert _wait_until(lambda: recognizer.info()["status"] == "ready")
        utterance_id = recognizer.start(np.ones(4, np.float32))
        assert recognizer.finish(utterance_id, np.ones(16, np.float32))
        recognizer.finish(utterance_id, np.ones(16, np.float32))

        collected = []

        def final_arrived():
            collected.extend(recognizer.poll_all())
            return any(value["final"] for value in collected)

        assert _wait_until(final_arrived)
        partial = next(value for value in collected if not value["final"])
        final = next(value for value in collected if value["final"])
        assert partial["text"] == "邦布"
        assert partial["keyword"] == "none"
        assert partial["intent"] == "unknown"
        assert final["text"] == "请问伊埃斯在吗"
        assert final["keyword"] == "伊埃斯"
        assert final["emotion"] == "unknown"
        assert len(calls["hotword"]) == 1
        assert calls["hotword"][0]["hotword"] == "邦布 伊埃斯"
        assert calls["online"][0]["is_final"] is False
        assert loaded_devices == {
            "online": "cpu",
            "hotword": "cpu:hotword-test",
        }
        info = recognizer.info()
        assert info["online_device"] == "cpu"
        assert info["hotword_device"] == "cpu:hotword-test"
        assert info["intent_device"] == "cpu:intent-test"
    finally:
        recognizer.close()


def test_missing_local_asr_model_reports_error_without_calling_factory(tmp_path):
    called = []
    recognizer = AsyncParaformerASR(
        {
            "asr_online_model": str(tmp_path / "missing-online"),
            "asr_hotword_model": str(tmp_path / "missing-hotword"),
            "intent_model": str(tmp_path / "missing-intent"),
            "asr_device": "cpu",
        },
        model_factory=lambda **kwargs: called.append(kwargs),
    )
    try:
        assert _wait_until(lambda: recognizer.info()["status"] == "error")
        assert "automatic downloads are disabled" in recognizer.info()["error"]
        assert called == []
    finally:
        recognizer.close()


def test_seaco_load_failure_falls_back_to_cpu(tmp_path, monkeypatch):
    online_path, hotword_path, intent_path = _model_tree(tmp_path)
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    loaded = []

    class FakeModel:
        def generate(self, **_kwargs):
            return [{"text": "邦布"}]

    def model_factory(*, model, device, **_kwargs):
        loaded.append((model, device))
        if model == str(hotword_path) and device == "cuda:0":
            raise RuntimeError("test GPU load failure")
        return FakeModel()

    recognizer = AsyncParaformerASR(
        {
            "asr_online_model": str(online_path),
            "asr_hotword_model": str(hotword_path),
            "intent_model": str(intent_path),
            "asr_online_device": "cpu",
            "asr_hotword_device": "cuda:0",
            "asr_hotword_fallback_device": "cpu",
            "intent_device": "cpu",
        },
        model_factory=model_factory,
        intent_factory=lambda *_args, **_kwargs: object(),
        intent_classifier_factory=lambda _model: object(),
    )
    try:
        assert _wait_until(lambda: recognizer.info()["status"] == "ready")
        info = recognizer.info()
        assert info["hotword_requested_device"] == "cuda:0"
        assert info["hotword_device"] == "cpu"
        assert "test GPU load failure" not in info["device_fallback_reason"]
        assert "RuntimeError" in info["device_fallback_reason"]
        assert (str(hotword_path), "cuda:0") in loaded
        assert (str(hotword_path), "cpu") in loaded
    finally:
        recognizer.close()


def test_bf16_seaco_is_loaded_on_cuda_without_cpu_fallback(tmp_path, monkeypatch):
    online_path, hotword_path, intent_path = _model_tree(tmp_path)
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    loaded = []

    class FakeModel:
        def __init__(self):
            self.model = torch.nn.Sequential(torch.nn.Linear(1, 1))

        def generate(self, **_kwargs):
            return [{"text": "邦布"}]

    def model_factory(*, model, device, **kwargs):
        loaded.append((model, device, kwargs.get("bf16")))
        return FakeModel()

    recognizer = AsyncParaformerASR(
        {
            "asr_online_model": str(online_path),
            "asr_hotword_model": str(hotword_path),
            "intent_model": str(intent_path),
            "asr_online_device": "cpu",
            "asr_hotword_device": "cuda:0",
            "asr_hotword_fallback_device": "cuda:0",
            "asr_hotword_precision": "bf16",
            "intent_device": "cpu",
        },
        model_factory=model_factory,
        intent_factory=lambda *_args, **_kwargs: object(),
        intent_classifier_factory=lambda _model: object(),
    )
    try:
        assert _wait_until(lambda: recognizer.info()["status"] == "ready")
        assert (str(hotword_path), "cuda:0", True) in loaded
        info = recognizer.info()
        assert info["hotword_device"] == "cuda:0"
        assert info["hotword_precision"] == "bf16"
        assert info["device_fallback_reason"] is None
    finally:
        recognizer.close()


def test_bf16_seaco_rejects_cpu_fallback(tmp_path, monkeypatch):
    online_path, hotword_path, intent_path = _model_tree(tmp_path)
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    recognizer = AsyncParaformerASR(
        {
            "asr_online_model": str(online_path),
            "asr_hotword_model": str(hotword_path),
            "intent_model": str(intent_path),
            "asr_online_device": "cpu",
            "asr_hotword_device": "cuda:0",
            "asr_hotword_fallback_device": "cpu",
            "asr_hotword_precision": "bf16",
            "intent_device": "cpu",
        },
        model_factory=lambda **_kwargs: object(),
    )
    try:
        assert _wait_until(lambda: recognizer.info()["status"] == "error")
        assert "cannot use a CPU fallback" in recognizer.info()["error"]
    finally:
        recognizer.close()


def test_seaco_inference_failure_retries_once_on_cpu(tmp_path, monkeypatch):
    online_path, hotword_path, intent_path = _model_tree(tmp_path)
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    calls = []

    class FakeModel:
        def __init__(self, role, device):
            self.role = role
            self.device = device

        def generate(self, **_kwargs):
            calls.append((self.role, self.device))
            if self.role == "hotword" and self.device == "cuda:0":
                raise RuntimeError("test GPU inference failure")
            return [{"text": "邦布停下"}]

    def model_factory(*, model, device, **_kwargs):
        role = "online" if model == str(online_path) else "hotword"
        return FakeModel(role, device)

    class FakeIntentClassifier:
        def classify(self, _text):
            return "command_stop", 0.95

    recognizer = AsyncParaformerASR(
        {
            "asr_online_model": str(online_path),
            "asr_hotword_model": str(hotword_path),
            "intent_model": str(intent_path),
            "asr_online_device": "cpu",
            "asr_hotword_device": "cuda:0",
            "asr_hotword_fallback_device": "cpu",
            "intent_device": "cpu",
            "asr_stream_chunk_samples": 4,
            "sample_rate": 16,
        },
        model_factory=model_factory,
        intent_factory=lambda *_args, **_kwargs: object(),
        intent_classifier_factory=lambda _model: FakeIntentClassifier(),
    )
    try:
        assert _wait_until(lambda: recognizer.info()["status"] == "ready")
        utterance_id = recognizer.start(np.ones(4, np.float32))
        assert recognizer.finish(utterance_id, np.ones(16, np.float32))
        results = []

        def final_arrived():
            results.extend(recognizer.poll_all())
            return any(value["final"] for value in results)

        assert _wait_until(final_arrived)
        final = next(value for value in results if value["final"])
        assert final["text"] == "邦布停下"
        assert final["intent"] == "command_stop"
        assert calls.count(("hotword", "cuda:0")) == 1
        assert calls.count(("hotword", "cpu")) == 1
        info = recognizer.info()
        assert info["hotword_device"] == "cpu"
        assert "during inference on cuda:0" in info["device_fallback_reason"]
    finally:
        recognizer.close()
