#!/usr/bin/env bash
# Collect aligned production ear targets and feedback with one write at shutdown.
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "用法：$0 [秒数，默认60] [--notes 备注]"
  echo "示例：$0 60 --notes '全量Agent自然动作；观察右Pitch抽动'"
  exit 0
fi
DURATION="60"
if [[ $# -gt 0 && "$1" != -* ]]; then
  DURATION="$1"
  shift
fi
if ! [[ "$DURATION" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "采集秒数必须是数字。用法：$0 [秒数，默认60] [--notes 备注]" >&2
  exit 2
fi

TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
OUTPUT_DIR="$ROOT/runtime/logs/ear-motion-$TIMESTAMP"
mkdir -p "$OUTPUT_DIR"
ln -sfn "${OUTPUT_DIR##*/}" "$ROOT/runtime/logs/ear-motion-latest"

set +u
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"
set -u

ps -eLo pid,tid,psr,comm,cls,rtprio,args >"$OUTPUT_DIR/thread-priorities.txt"
cp "$ROOT/Agent/config/agent.toml" "$OUTPUT_DIR/agent.toml"
cp "$ROOT/ROS/src/bangboo_body/config/ear_servo_control.yaml" \
  "$OUTPUT_DIR/ear_servo_control.yaml"

echo "真机耳朵运动采集：${DURATION}秒"
echo "要求：./start_all.sh hardware 已启动，四轴已使能且Agent正在产生动作。"
echo "采集期间只写内存；结束或Ctrl+C后一次性写入：$OUTPUT_DIR"

python3 "$ROOT/ROS/src/bangboo_body/scripts/ear_motion_data_collector.py" \
  "$@" --duration "$DURATION" --output-dir "$OUTPUT_DIR"

echo "完成：$OUTPUT_DIR"
echo "逐样本目标/实际/误差：$OUTPUT_DIR/samples.csv"
echo "四轴统计：$OUTPUT_DIR/summary.json"
echo "可读报告：$OUTPUT_DIR/report.md"
