#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
set -u

# Project-local ffmpeg and CUDA libraries avoid relying on system package layout.
FFMPEG_ROOT="$ROOT/.local/ffmpeg/usr"
if [[ -x "$FFMPEG_ROOT/bin/ffmpeg" ]]; then
    export PATH="$FFMPEG_ROOT/bin:$PATH"
    export LD_LIBRARY_PATH="$FFMPEG_ROOT/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if [[ -f "$ROOT/.local/cuda/nvvm/libdevice/libdevice.10.bc" && "${XLA_FLAGS:-}" != *"--xla_gpu_cuda_data_dir="* ]]; then
    export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_cuda_data_dir=$ROOT/.local/cuda"
fi

SITE_PACKAGES="$ROOT/.venv/lib/python3.12/site-packages"
for CUDA_LIB in "$SITE_PACKAGES"/nvidia/*/lib "$SITE_PACKAGES"/cusparselt/lib; do
    [[ -d "$CUDA_LIB" ]] || continue
    export LD_LIBRARY_PATH="$CUDA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done

# JetPack provides TensorRT in the system dist-packages directory. Keep it
# visible inside the isolated Agent environment while project modules retain
# priority over system packages.
JETPACK_PYTHON="/usr/lib/python3.12/dist-packages"
export PYTHONPATH="$ROOT/src:$JETPACK_PYTHON${PYTHONPATH:+:$PYTHONPATH}"
exec "$ROOT/.venv/bin/python" "$ROOT/run_agent.py" --config "$ROOT/config/agent.toml" run "$@"
