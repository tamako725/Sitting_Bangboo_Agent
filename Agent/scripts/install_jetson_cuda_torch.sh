#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
UV="$ROOT/../.tools/uv-bootstrap/bin/uv"
PYTHON="$ROOT/.venv/bin/python"
TORCH_WHEEL="https://download.pytorch.org/whl/cu132/torch-2.13.0%2Bcu132-cp312-cp312-manylinux_2_28_aarch64.whl"
PYTORCH_INDEX="https://download.pytorch.org/whl/cu132"

if [[ "$(uname -m)" != "aarch64" ]]; then
    echo "This installer is only for the Jetson aarch64 deployment." >&2
    exit 2
fi
if [[ ! -x "$UV" || ! -x "$PYTHON" ]]; then
    echo "Agent uv bootstrap or virtual environment is missing." >&2
    exit 2
fi
if systemctl --user is-active --quiet bangboo-audio.service; then
    echo "Stop bangboo-audio.service before replacing its PyTorch runtime." >&2
    exit 2
fi

if ! "$PYTHON" -c \
    'import torch; raise SystemExit(0 if torch.__version__ == "2.13.0+cu132" else 1)'; then
    "$UV" pip uninstall --python "$PYTHON" torch || true
    "$UV" pip install --python "$PYTHON" --no-deps "$TORCH_WHEEL"
fi

# JetPack supplies CUDA, cuDNN, cuBLAS, cuFFT and the remaining core libraries.
# The upstream aarch64 torch wheel additionally links these three libraries,
# which are not part of the base JetPack 7.2 installation.
"$UV" pip install --python "$PYTHON" --no-deps \
    --index-url "$PYTORCH_INDEX" \
    'nvidia-cusparselt-cu13==0.8.1' \
    'nvidia-nccl-cu13==2.29.7' \
    'nvidia-nvshmem-cu13==3.4.5'

"$PYTHON" - <<'PY'
import torch

assert torch.__version__ == "2.13.0+cu132", torch.__version__
assert torch.version.cuda == "13.2", torch.version.cuda
assert torch.cuda.is_available(), "CUDA is not available to PyTorch"
value = torch.arange(1024, device="cuda", dtype=torch.float32).sum().item()
assert value == 523776.0, value
print(
    f"CUDA PyTorch ready: torch={torch.__version__} "
    f"device={torch.cuda.get_device_name(0)}"
)
PY
