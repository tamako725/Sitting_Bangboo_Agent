"""CUDA/cuFFT implementation of the SenseVoice Kaldi FBank frontend."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path

import numpy as np
import pycuda.driver as cuda
from pycuda.compiler import SourceModule


_SOURCE = r"""
extern "C" __global__ void frame_hamming(
    const float *audio, int samples, float *frames, int frame_count)
{
    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    int frame = blockIdx.y;
    if (frame >= frame_count || sample >= 512) return;
    if (sample >= 400) {
        frames[frame * 512 + sample] = 0.f;
        return;
    }
    int start = frame * 160;
    float mean = 0.f;
    for (int index = 0; index < 400; ++index)
        mean += audio[start + index] * 32768.f;
    mean /= 400.f;
    float current = audio[start + sample] * 32768.f - mean;
    float previous = sample == 0
        ? current
        : audio[start + sample - 1] * 32768.f - mean;
    float emphasized = current - 0.97f * previous;
    float window = 0.54f - 0.46f * cosf(6.283185307179586f * sample / 399.f);
    frames[frame * 512 + sample] = emphasized * window;
}

extern "C" __global__ void mel_lfr_cmvn(
    const float2 *spectrum, const float *mel_weights, int frame_count,
    const float *means, const float *vars, float *features, int lfr_count)
{
    int dimension = blockIdx.x * blockDim.x + threadIdx.x;
    int output_frame = blockIdx.y;
    if (output_frame >= lfr_count || dimension >= 560) return;
    int splice = dimension / 80;
    int mel = dimension - splice * 80;
    int source_frame = output_frame * 6 + splice - 3;
    source_frame = max(0, min(frame_count - 1, source_frame));
    float energy = 0.f;
    const float2 *bins = spectrum + source_frame * 257;
    const float *weights = mel_weights + mel * 257;
    for (int bin = 0; bin < 257; ++bin) {
        float real = bins[bin].x;
        float imag = bins[bin].y;
        energy += (real * real + imag * imag) * weights[bin];
    }
    float value = logf(fmaxf(energy, 1.1920928955078125e-7f));
    features[output_frame * 560 + dimension] =
        (value + means[dimension]) * vars[dimension];
}
"""


class CudaSenseVoiceFrontend:
    FRAME_SIZE = 400
    FRAME_SHIFT = 160
    FFT_SIZE = 512
    FFT_BINS = 257
    MEL_BINS = 80
    LFR_M = 7
    LFR_N = 6

    def __init__(self, cmvn_path: str | Path, stream: cuda.Stream):
        module = SourceModule(
            _SOURCE,
            nvcc="/usr/local/cuda-13.2/bin/nvcc",
            no_extern_c=True,
        )
        self._frame_kernel = module.get_function("frame_hamming")
        self._feature_kernel = module.get_function("mel_lfr_cmvn")
        self.stream = stream
        self._audio_device = None
        self._frames_device = None
        self._spectrum_device = None
        self._features_device = None
        self._capacity_samples = 0
        self._capacity_frames = 0
        self._capacity_lfr = 0
        self._plan = ctypes.c_int(0)
        self._plan_frames = 0

        from .._vendor.kaldi import get_mel_banks

        weights, _ = get_mel_banks(
            self.MEL_BINS,
            self.FFT_SIZE,
            16000.0,
            20.0,
            0.0,
            100.0,
            -500.0,
            1.0,
        )
        mel = np.pad(weights.numpy().astype(np.float32), ((0, 0), (0, 1)))
        self._mel_device = cuda.mem_alloc(mel.nbytes)
        cuda.memcpy_htod(self._mel_device, mel)

        means, variables = self._load_cmvn(cmvn_path)
        self._means_device = cuda.mem_alloc(means.nbytes)
        self._vars_device = cuda.mem_alloc(variables.nbytes)
        cuda.memcpy_htod(self._means_device, means)
        cuda.memcpy_htod(self._vars_device, variables)

        self._cufft = ctypes.CDLL("libcufft.so")
        self._cufft.cufftPlanMany.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._cufft.cufftPlanMany.restype = ctypes.c_int
        self._cufft.cufftExecR2C.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._cufft.cufftExecR2C.restype = ctypes.c_int
        self._cufft.cufftDestroy.argtypes = [ctypes.c_int]
        self._cufft.cufftDestroy.restype = ctypes.c_int
        self._cufft.cufftSetStream.argtypes = [ctypes.c_int, ctypes.c_void_p]
        self._cufft.cufftSetStream.restype = ctypes.c_int

    @staticmethod
    def _load_cmvn(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        means = variables = None
        for index, line in enumerate(lines[:-1]):
            fields = line.split()
            if not fields:
                continue
            values = lines[index + 1].split()
            if fields[0] == "<AddShift>" and values[:1] == ["<LearnRateCoef>"]:
                means = np.asarray(values[3:-1], dtype=np.float32)
            elif fields[0] == "<Rescale>" and values[:1] == ["<LearnRateCoef>"]:
                variables = np.asarray(values[3:-1], dtype=np.float32)
        if means is None or variables is None or means.size < 560 or variables.size < 560:
            raise ValueError(f"invalid SenseVoice CMVN file: {path}")
        return np.ascontiguousarray(means[:560]), np.ascontiguousarray(variables[:560])

    @staticmethod
    def _check(code: int, operation: str) -> None:
        if code != 0:
            raise RuntimeError(f"{operation} failed with cuFFT status {code}")

    def _ensure_plan(self, frame_count: int) -> None:
        if self._plan_frames == frame_count:
            return
        if self._plan.value:
            self._check(self._cufft.cufftDestroy(self._plan), "cufftDestroy")
        size = (ctypes.c_int * 1)(self.FFT_SIZE)
        plan = ctypes.c_int()
        self._check(
            self._cufft.cufftPlanMany(
                ctypes.byref(plan),
                ctypes.c_int(1),
                size,
                None,
                ctypes.c_int(1),
                ctypes.c_int(self.FFT_SIZE),
                None,
                ctypes.c_int(1),
                ctypes.c_int(self.FFT_BINS),
                ctypes.c_int(0x2A),  # CUFFT_R2C
                ctypes.c_int(frame_count),
            ),
            "cufftPlanMany",
        )
        self._check(
            self._cufft.cufftSetStream(
                plan, ctypes.c_void_p(int(self.stream.handle))
            ),
            "cufftSetStream",
        )
        self._plan = plan
        self._plan_frames = frame_count

    def _ensure_capacity(self, samples: int, frames: int, lfr: int) -> None:
        if samples > self._capacity_samples:
            self._audio_device = cuda.mem_alloc(samples * 4)
            self._capacity_samples = samples
        if frames > self._capacity_frames:
            self._frames_device = cuda.mem_alloc(frames * self.FFT_SIZE * 4)
            self._spectrum_device = cuda.mem_alloc(frames * self.FFT_BINS * 8)
            self._capacity_frames = frames
        if lfr > self._capacity_lfr:
            self._features_device = cuda.mem_alloc(lfr * 560 * 4)
            self._capacity_lfr = lfr

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        samples = np.ascontiguousarray(audio, dtype=np.float32)
        if samples.ndim != 1 or samples.size < self.FRAME_SIZE:
            raise ValueError("SenseVoice audio must contain at least 400 samples")
        frame_count = 1 + (samples.size - self.FRAME_SIZE) // self.FRAME_SHIFT
        lfr_count = int(math.ceil(frame_count / self.LFR_N))
        self._ensure_capacity(samples.size, frame_count, lfr_count)
        self._ensure_plan(frame_count)
        cuda.memcpy_htod_async(self._audio_device, samples, self.stream)
        self._frame_kernel(
            self._audio_device,
            np.int32(samples.size),
            self._frames_device,
            np.int32(frame_count),
            block=(256, 1, 1),
            grid=(2, frame_count, 1),
            stream=self.stream,
        )
        self._check(
            self._cufft.cufftExecR2C(
                self._plan,
                ctypes.c_void_p(int(self._frames_device)),
                ctypes.c_void_p(int(self._spectrum_device)),
            ),
            "cufftExecR2C",
        )
        self._feature_kernel(
            self._spectrum_device,
            self._mel_device,
            np.int32(frame_count),
            self._means_device,
            self._vars_device,
            self._features_device,
            np.int32(lfr_count),
            block=(128, 1, 1),
            grid=(5, lfr_count, 1),
            stream=self.stream,
        )
        result = np.empty((lfr_count, 560), dtype=np.float32)
        cuda.memcpy_dtoh_async(result, self._features_device, self.stream)
        self.stream.synchronize()
        return result

    def close(self) -> None:
        self.stream.synchronize()
        if self._plan.value:
            self._check(self._cufft.cufftDestroy(self._plan), "cufftDestroy")
            self._plan = ctypes.c_int(0)
        self._audio_device = self._frames_device = None
        self._spectrum_device = self._features_device = None
        self._mel_device = self._means_device = self._vars_device = None
        self._frame_kernel = self._feature_kernel = None
