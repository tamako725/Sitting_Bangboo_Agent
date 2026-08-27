#!/usr/bin/env bash
# Copyright 2026 zero
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
set -eo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"
set -u

COLLECTOR="$ROOT/ROS/install/bangboo_body/lib/bangboo_body/hardware_metrics_collector.py"
if [[ ! -x "$COLLECTOR" ]]; then
  echo "采集器尚未构建，请先在ROS目录执行colcon build。" >&2
  exit 1
fi
exec "$COLLECTOR" "$@"
