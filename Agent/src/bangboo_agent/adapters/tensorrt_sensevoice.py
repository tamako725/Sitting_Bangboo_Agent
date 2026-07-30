"""TensorRT runtime for the exported SenseVoiceSmall encoder/CTC model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pycuda.driver as cuda
import tensorrt as trt


_LANGUAGE_IDS = {
    "auto": 0, "zh": 3, "en": 4, "yue": 7, "ja": 11, "ko": 12,
    "nospeech": 13,
}


class TensorRTSenseVoice:
    """Run FunASR-compatible features through a dynamic TensorRT engine."""

    def __init__(self, engine_path: str | Path, model_dir: str | Path):
        engine_path = Path(engine_path)
        model_dir = Path(model_dir)
        if not engine_path.is_file():
            raise FileNotFoundError(engine_path)
        for filename in ("am.mvn", "chn_jpn_yue_eng_ko_spectok.bpe.model"):
            if not (model_dir / filename).is_file():
                raise FileNotFoundError(model_dir / filename)

        from ..asr import _install_torchaudio_compat
        _install_torchaudio_compat()
        from funasr.frontends.wav_frontend import WavFrontend
        from funasr.tokenizer.sentencepiece_tokenizer import SentencepiecesTokenizer

        self.frontend = WavFrontend(
            cmvn_file=str(model_dir / "am.mvn"), fs=16000, window="hamming",
            n_mels=80, frame_length=25, frame_shift=10, lfr_m=7, lfr_n=6,
            dither=1.0,
        )
        self.tokenizer = SentencepiecesTokenizer(
            str(model_dir / "chn_jpn_yue_eng_ko_spectok.bpe.model")
        )

        cuda.init()
        if cuda.Device.count() < 1:
            raise RuntimeError("SenseVoice TensorRT requested but no CUDA device is visible")
        self.cuda_context = cuda.Device(0).make_context()
        self.stream = cuda.Stream()
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.allocations: dict[str, tuple[object, object, tuple[int, ...], np.dtype]] = {}

        names = {self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)}
        expected = {
            "speech", "speech_lengths", "language", "textnorm",
            "ctc_logits", "encoder_out_lens",
        }
        if names != expected:
            raise RuntimeError(f"unexpected SenseVoice TensorRT tensors: {sorted(names)}")

    @staticmethod
    def _dtype(value) -> np.dtype:
        return np.dtype(trt.nptype(value))

    def _ensure_allocation(self, name: str, shape: tuple[int, ...]):
        dtype = self._dtype(self.engine.get_tensor_dtype(name))
        current = self.allocations.get(name)
        if current is not None and current[2] == shape and current[3] == dtype:
            return current
        host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
        device = cuda.mem_alloc(host.nbytes)
        result = (host, device, shape, dtype)
        self.allocations[name] = result
        self.context.set_tensor_address(name, int(device))
        return result

    def transcribe_features(
        self, features: np.ndarray, *, language: str = "auto", use_itn: bool = True
    ) -> str:
        value = np.ascontiguousarray(features, dtype=np.float32)
        if value.ndim != 2 or value.shape[1] != 560:
            raise ValueError(f"expected SenseVoice features [time,560], got {value.shape}")
        original_length = int(value.shape[0])
        if original_length < 8:
            value = np.pad(value, ((0, 8 - original_length), (0, 0)))
        if value.shape[0] > 192:
            raise ValueError(
                f"SenseVoice feature length {value.shape[0]} exceeds TensorRT maximum 192"
            )

        inputs = {
            "speech": value[None, :, :],
            "speech_lengths": np.asarray([original_length], dtype=np.int32),
            "language": np.asarray([_LANGUAGE_IDS.get(language, 0)], dtype=np.int32),
            "textnorm": np.asarray([14 if use_itn else 15], dtype=np.int32),
        }
        for name, tensor in inputs.items():
            if not self.context.set_input_shape(name, tuple(tensor.shape)):
                raise RuntimeError(f"failed to set TensorRT input shape {name}={tensor.shape}")

        for name, tensor in inputs.items():
            host, device, _, dtype = self._ensure_allocation(name, tuple(tensor.shape))
            np.copyto(host, np.asarray(tensor, dtype=dtype).ravel())
            cuda.memcpy_htod_async(device, host, self.stream)

        output_names = ("ctc_logits", "encoder_out_lens")
        for name in output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            if any(dimension < 0 for dimension in shape):
                raise RuntimeError(f"unresolved TensorRT output shape {name}={shape}")
            self._ensure_allocation(name, shape)

        if not self.context.execute_async_v3(stream_handle=self.stream.handle):
            raise RuntimeError("SenseVoice TensorRT execution failed")
        for name in output_names:
            host, device, _, _ = self.allocations[name]
            cuda.memcpy_dtoh_async(host, device, self.stream)
        self.stream.synchronize()

        logits_host, _, logits_shape, _ = self.allocations["ctc_logits"]
        lengths_host, _, _, _ = self.allocations["encoder_out_lens"]
        logits = logits_host.reshape(logits_shape)
        output_length = min(int(lengths_host[0]), logits.shape[1])
        token_ids = np.argmax(logits[0, :output_length], axis=-1)
        if token_ids.size:
            token_ids = token_ids[np.r_[True, token_ids[1:] != token_ids[:-1]]]
        token_ids = token_ids[token_ids != 0].astype(np.int32).tolist()
        return self.tokenizer.decode(token_ids)

    def transcribe(
        self, audio: np.ndarray, *, language: str = "auto", use_itn: bool = True
    ) -> str:
        import torch

        samples = np.ascontiguousarray(audio, dtype=np.float32)
        waveform = torch.from_numpy(samples)[None, :]
        lengths = torch.tensor([samples.size], dtype=torch.int64)
        with torch.no_grad():
            features, feature_lengths = self.frontend(waveform, lengths)
        length = int(feature_lengths[0])
        return self.transcribe_features(
            features[0, :length].cpu().numpy(), language=language, use_itn=use_itn
        )

    def close(self) -> None:
        context = getattr(self, "cuda_context", None)
        if context is not None:
            try:
                context.pop()
            finally:
                self.cuda_context = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
