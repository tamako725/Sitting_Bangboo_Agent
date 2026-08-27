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

usage() {
  cat <<'EOF'
用法：
  ./collect_body_motor_data.sh static [采集器参数]
  ./collect_body_motor_data.sh sine [采集器参数]
  ./collect_body_motor_data.sh agent-full-load [采集器参数]

默认严格采集60秒。采集器只订阅，不会使能、失能或控制电机。

示例：
  ./collect_body_motor_data.sh static --notes '三轴使能，不发布新目标'
  ./collect_body_motor_data.sh sine --notes 'pitch; 0.1/0.2/0.5/1.0Hz'
  ./collect_body_motor_data.sh agent-full-load --notes '视觉+Agent+动作全开'
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

CONDITION="$1"
shift
case "$CONDITION" in
  static|sine|agent-full-load) ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    echo "未知工况：$CONDITION" >&2
    usage >&2
    exit 2
    ;;
esac

unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"
set -u

COLLECTOR="$ROOT/ROS/install/bangboo_body/lib/bangboo_body/body_motor_data_collector.py"
if [[ ! -x "$COLLECTOR" ]]; then
  echo "机身数据采集器尚未构建，请先执行：" >&2
  echo "  cd $ROOT/ROS && colcon build --packages-select bangboo_body" >&2
  exit 1
fi

export BANGBOO_PROJECT_ROOT="$ROOT"
cd "$ROOT"
exec "$COLLECTOR" --condition "$CONDITION" --duration 60 "$@"
