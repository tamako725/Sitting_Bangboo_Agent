#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

# Do not inherit an unrelated ROS overlay from the desktop session.
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
# ROS-generated setup scripts legitimately probe optional variables before
# defining them and are not compatible with nounset during sourcing.
set +u
source /opt/ros/jazzy/setup.bash
source "$PROJECT_ROOT/ROS/install/setup.bash"
set -u

exec "$PROJECT_ROOT/ROS/install/bangboo_body/lib/bangboo_body/raspi_audio_node" --ros-args \
  --params-file "$PROJECT_ROOT/ROS/install/bangboo_body/share/bangboo_body/config/raspi_audio.yaml"
