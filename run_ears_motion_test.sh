#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"

exec python3 "$ROOT/test_ears_motion.py"
