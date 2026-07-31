"""Small CUDA image kernels used directly in front of TensorRT engines.

The camera still arrives as a host BGR/RGB array, but it is uploaded once per
consumer and resize, letterbox, colour order, normalization and affine ROI
sampling happen on the GPU.  Kernels write directly into TensorRT input
allocations, avoiding an intermediate CPU float tensor.
"""

from __future__ import annotations

import numpy as np
import pycuda.driver as cuda
from pycuda.compiler import SourceModule


_SOURCE = r"""
extern "C" __global__ void letterbox_u8_f32(
    const unsigned char *src, int src_w, int src_h, int src_stride,
    float *dst, int dst_w, int dst_h, int resized_w, int resized_h,
    int pad_x, int pad_y, float fill, float scale, float bias,
    int swap_rb, int chw)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;
    bool inside = x >= pad_x && x < pad_x + resized_w
               && y >= pad_y && y < pad_y + resized_h;
    float value[3] = {fill, fill, fill};
    if (inside) {
        float sx = ((x - pad_x + 0.5f) * src_w / resized_w) - 0.5f;
        float sy = ((y - pad_y + 0.5f) * src_h / resized_h) - 0.5f;
        int x0 = max(0, min(src_w - 1, (int)floorf(sx)));
        int y0 = max(0, min(src_h - 1, (int)floorf(sy)));
        int x1 = min(src_w - 1, x0 + 1);
        int y1 = min(src_h - 1, y0 + 1);
        float ax = fmaxf(0.f, fminf(1.f, sx - floorf(sx)));
        float ay = fmaxf(0.f, fminf(1.f, sy - floorf(sy)));
        for (int c = 0; c < 3; ++c) {
            float p00 = src[y0 * src_stride + x0 * 3 + c];
            float p01 = src[y0 * src_stride + x1 * 3 + c];
            float p10 = src[y1 * src_stride + x0 * 3 + c];
            float p11 = src[y1 * src_stride + x1 * 3 + c];
            value[c] = (p00 + (p01 - p00) * ax) * (1.f - ay)
                     + (p10 + (p11 - p10) * ax) * ay;
        }
    }
    int pixel = y * dst_w + x;
    for (int out_c = 0; out_c < 3; ++out_c) {
        int src_c = swap_rb ? 2 - out_c : out_c;
        int index = chw ? out_c * dst_w * dst_h + pixel : pixel * 3 + out_c;
        dst[index] = value[src_c] * scale + bias;
    }
}

extern "C" __global__ void affine_u8_f32(
    const unsigned char *src, int src_w, int src_h, int src_stride,
    float *dst, int dst_w, int dst_h,
    float m00, float m01, float m02, float m10, float m11, float m12,
    float scale, float bias)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;
    float sx = m00 * x + m01 * y + m02;
    float sy = m10 * x + m11 * y + m12;
    sx = fmaxf(0.f, fminf((float)(src_w - 1), sx));
    sy = fmaxf(0.f, fminf((float)(src_h - 1), sy));
    int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
    int x1 = min(src_w - 1, x0 + 1), y1 = min(src_h - 1, y0 + 1);
    float ax = sx - x0, ay = sy - y0;
    int pixel = (y * dst_w + x) * 3;
    for (int c = 0; c < 3; ++c) {
        float p00 = src[y0 * src_stride + x0 * 3 + c];
        float p01 = src[y0 * src_stride + x1 * 3 + c];
        float p10 = src[y1 * src_stride + x0 * 3 + c];
        float p11 = src[y1 * src_stride + x1 * 3 + c];
        float value = (p00 + (p01 - p00) * ax) * (1.f - ay)
                    + (p10 + (p11 - p10) * ax) * ay;
        dst[pixel + c] = value * scale + bias;
    }
}

extern "C" __global__ void resize_norm_u8_chw(
    const unsigned char *src, int src_w, int src_h, int src_stride,
    float *dst, int dst_w, int dst_h,
    float scale0, float scale1, float scale2,
    float bias0, float bias1, float bias2)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;
    float sx = ((x + 0.5f) * src_w / dst_w) - 0.5f;
    float sy = ((y + 0.5f) * src_h / dst_h) - 0.5f;
    int x0 = max(0, min(src_w - 1, (int)floorf(sx)));
    int y0 = max(0, min(src_h - 1, (int)floorf(sy)));
    int x1 = min(src_w - 1, x0 + 1);
    int y1 = min(src_h - 1, y0 + 1);
    float ax = fmaxf(0.f, fminf(1.f, sx - floorf(sx)));
    float ay = fmaxf(0.f, fminf(1.f, sy - floorf(sy)));
    const float scales[3] = {scale0, scale1, scale2};
    const float biases[3] = {bias0, bias1, bias2};
    int pixel = y * dst_w + x;
    for (int c = 0; c < 3; ++c) {
        float p00 = src[y0 * src_stride + x0 * 3 + c];
        float p01 = src[y0 * src_stride + x1 * 3 + c];
        float p10 = src[y1 * src_stride + x0 * 3 + c];
        float p11 = src[y1 * src_stride + x1 * 3 + c];
        float value = (p00 + (p01 - p00) * ax) * (1.f - ay)
                    + (p10 + (p11 - p10) * ax) * ay;
        dst[c * dst_w * dst_h + pixel] = value * scales[c] + biases[c];
    }
}

extern "C" __global__ void argmax_gather(
    const float *logits, const float *regressors, int count, int dimensions,
    int *best_index, float *best_score, float *best_values)
{
    __shared__ float shared_scores[256];
    __shared__ int shared_indices[256];
    int thread = threadIdx.x;
    float local_score = -3.402823466e+38F;
    int local_index = 0;
    for (int index = thread; index < count; index += blockDim.x) {
        float score = logits[index];
        if (score > local_score) {
            local_score = score;
            local_index = index;
        }
    }
    shared_scores[thread] = local_score;
    shared_indices[thread] = local_index;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (thread < offset && shared_scores[thread + offset] > shared_scores[thread]) {
            shared_scores[thread] = shared_scores[thread + offset];
            shared_indices[thread] = shared_indices[thread + offset];
        }
        __syncthreads();
    }
    if (thread == 0) {
        int index = shared_indices[0];
        *best_index = index;
        float clipped = fmaxf(-80.f, fminf(80.f, shared_scores[0]));
        *best_score = 1.f / (1.f + expf(-clipped));
        for (int value = 0; value < dimensions; ++value)
            best_values[value] = regressors[index * dimensions + value];
    }
}
"""


class CudaImagePreprocessor:
    def __init__(self, stream: cuda.Stream):
        self.stream = stream
        module = SourceModule(
            _SOURCE,
            nvcc="/usr/local/cuda-13.2/bin/nvcc",
            no_extern_c=True,
        )
        self._letterbox = module.get_function("letterbox_u8_f32")
        self._affine = module.get_function("affine_u8_f32")
        self._resize_norm = module.get_function("resize_norm_u8_chw")
        self._argmax_gather = module.get_function("argmax_gather")
        self._source_device = None
        self._source_bytes = 0

    def _upload(self, image: np.ndarray) -> tuple[int, int, int]:
        value = np.ascontiguousarray(image, dtype=np.uint8)
        if value.ndim != 3 or value.shape[2] != 3:
            raise ValueError(f"expected uint8 HWC3 image, got {value.shape}")
        if value.nbytes > self._source_bytes:
            self._source_device = cuda.mem_alloc(value.nbytes)
            self._source_bytes = value.nbytes
        cuda.memcpy_htod_async(self._source_device, value, self.stream)
        height, width = value.shape[:2]
        return width, height, int(value.strides[0])

    @staticmethod
    def _launch_shape(width: int, height: int):
        block = (16, 16, 1)
        grid = ((width + 15) // 16, (height + 15) // 16, 1)
        return block, grid

    def letterbox(
        self,
        image: np.ndarray,
        destination,
        *,
        width: int,
        height: int,
        fill: float,
        value_scale: float,
        value_bias: float,
        swap_rb: bool = False,
        chw: bool = False,
    ) -> tuple[float, int, int]:
        src_w, src_h, src_stride = self._upload(image)
        ratio = min(width / src_w, height / src_h)
        resized_w = max(1, round(src_w * ratio))
        resized_h = max(1, round(src_h * ratio))
        pad_x = (width - resized_w) // 2
        pad_y = (height - resized_h) // 2
        block, grid = self._launch_shape(width, height)
        self._letterbox(
            self._source_device,
            np.int32(src_w), np.int32(src_h), np.int32(src_stride),
            destination,
            np.int32(width), np.int32(height),
            np.int32(resized_w), np.int32(resized_h),
            np.int32(pad_x), np.int32(pad_y),
            np.float32(fill), np.float32(value_scale), np.float32(value_bias),
            np.int32(bool(swap_rb)), np.int32(bool(chw)),
            block=block, grid=grid, stream=self.stream,
        )
        return ratio, pad_x, pad_y

    def affine(
        self,
        image: np.ndarray,
        destination,
        *,
        width: int,
        height: int,
        inverse_matrix: np.ndarray,
        value_scale: float,
        value_bias: float = 0.0,
    ) -> None:
        src_w, src_h, src_stride = self._upload(image)
        matrix = np.asarray(inverse_matrix, dtype=np.float32).reshape(2, 3)
        block, grid = self._launch_shape(width, height)
        self._affine(
            self._source_device,
            np.int32(src_w), np.int32(src_h), np.int32(src_stride),
            destination,
            np.int32(width), np.int32(height),
            *(np.float32(value) for value in matrix.ravel()),
            np.float32(value_scale), np.float32(value_bias),
            block=block, grid=grid, stream=self.stream,
        )

    def resize_normalize_chw(
        self,
        image: np.ndarray,
        destination,
        *,
        width: int,
        height: int,
        means: tuple[float, float, float],
        stds: tuple[float, float, float],
    ) -> None:
        """Resize BGR/RGB without channel swapping and normalize per channel."""
        src_w, src_h, src_stride = self._upload(image)
        scales = tuple(1.0 / (255.0 * value) for value in stds)
        biases = tuple(-mean / std for mean, std in zip(means, stds))
        block, grid = self._launch_shape(width, height)
        self._resize_norm(
            self._source_device,
            np.int32(src_w), np.int32(src_h), np.int32(src_stride),
            destination,
            np.int32(width), np.int32(height),
            *(np.float32(value) for value in (*scales, *biases)),
            block=block, grid=grid, stream=self.stream,
        )

    def argmax_gather(
        self,
        logits_device,
        regressors_device,
        *,
        count: int,
        dimensions: int,
    ) -> tuple[int, float, np.ndarray]:
        if not hasattr(self, "_argmax_index_device"):
            self._argmax_index_host = cuda.pagelocked_empty(1, np.int32)
            self._argmax_score_host = cuda.pagelocked_empty(1, np.float32)
            self._argmax_values_host = cuda.pagelocked_empty(32, np.float32)
            self._argmax_index_device = cuda.mem_alloc(4)
            self._argmax_score_device = cuda.mem_alloc(4)
            self._argmax_values_device = cuda.mem_alloc(32 * 4)
        if not 0 < dimensions <= 32:
            raise ValueError(f"unsupported gather dimensions: {dimensions}")
        self._argmax_gather(
            logits_device,
            regressors_device,
            np.int32(count),
            np.int32(dimensions),
            self._argmax_index_device,
            self._argmax_score_device,
            self._argmax_values_device,
            block=(256, 1, 1),
            grid=(1, 1, 1),
            stream=self.stream,
        )
        cuda.memcpy_dtoh_async(
            self._argmax_index_host, self._argmax_index_device, self.stream
        )
        cuda.memcpy_dtoh_async(
            self._argmax_score_host, self._argmax_score_device, self.stream
        )
        cuda.memcpy_dtoh_async(
            self._argmax_values_host, self._argmax_values_device, self.stream
        )
        self.stream.synchronize()
        return (
            int(self._argmax_index_host[0]),
            float(self._argmax_score_host[0]),
            self._argmax_values_host[:dimensions].copy(),
        )

    def close(self) -> None:
        self._source_device = None
        self._source_bytes = 0
        for name in (
            "_argmax_index_device",
            "_argmax_score_device",
            "_argmax_values_device",
        ):
            if hasattr(self, name):
                setattr(self, name, None)
        self._letterbox = None
        self._affine = None
        self._resize_norm = None
        self._argmax_gather = None
