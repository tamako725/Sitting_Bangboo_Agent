#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/home/mytheo/project/IsaacLab}"
ISAACSIM_ROOT="${ISAACSIM_ROOT:-/home/mytheo/isaacsim}"
ISAACLAB_PYTHON="${ISAACLAB_PYTHON:-/home/mytheo/miniconda3/envs/env_isaaclab/bin/python}"
source /opt/ros/jazzy/setup.bash
source "$ISAACSIM_ROOT/setup_conda_env.sh"
export PYTHONPATH="$ISAACSIM_ROOT/exts/isaacsim.ros2.bridge/jazzy/rclpy:$PYTHONPATH"
set -u
[[ -x "$ISAACLAB_PYTHON" ]] || { echo "IsaacLab Python not found: $ISAACLAB_PYTHON" >&2; exit 1; }
exec "$ISAACLAB_PYTHON" "$ROOT/isaac/closed_chain_ros_bridge.py" "$@"
