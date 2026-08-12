#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

AUDIO_ENV_FILE="${BANGBOO_AUDIO_ENV_FILE:-${XDG_CONFIG_HOME:-$HOME/.config}/bangboo/audio.env}"
if [[ -f "$AUDIO_ENV_FILE" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$AUDIO_ENV_FILE"
    set +a
fi

VISION_ENV_FILE="${BANGBOO_ENV_FILE:-${XDG_CONFIG_HOME:-$HOME/.config}/bangboo-agent/vision.env}"
if [[ -f "$VISION_ENV_FILE" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$VISION_ENV_FILE"
    set +a
fi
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

export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$ROOT/.venv/bin/python" "$ROOT/run_agent.py" --config "$ROOT/config/agent.toml" run "$@"
