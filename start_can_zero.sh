#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$ROOT/runtime/pids/can-zero.pid"
LOG_FILE="$ROOT/runtime/logs/can-zero.log"

source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"
set -u
mkdir -p "$ROOT/runtime/pids" "$ROOT/runtime/logs"

if [[ -f "$ROOT/runtime/pids/launcher.pid" ]] &&
  kill -0 "$(cat "$ROOT/runtime/pids/launcher.pid")" 2>/dev/null; then
  echo "完整 Bangboo 项目正在运行，拒绝重复控制 CAN 电机。" >&2
  exit 1
fi
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "CAN 零位保持已在运行。请先执行 ./stop_can_zero.sh" >&2
  exit 1
fi
if ! ip link show can0 2>/dev/null | grep -q "state UP"; then
  echo "can0 未处于 UP，拒绝启动。" >&2
  exit 1
fi

nohup setsid ros2 launch bangboo_body can_zero_hold.launch.py >"$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"
sleep 3
if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "CAN 零位保持启动失败，请查看 $LOG_FILE" >&2
  exit 1
fi
if ! grep -q "body target reset to yaw=0 roll=0 pitch=0" "$LOG_FILE"; then
  echo "CAN 节点已启动，但未确认进入零位保持；请停止并查看 $LOG_FILE" >&2
  exit 1
fi

echo "CAN 三轴零位保持已启动。"
echo "未启动 Agent、仿真、相机、ESP32 或耳朵。"
echo "日志：$LOG_FILE"
echo "关闭：./stop_can_zero.sh"
