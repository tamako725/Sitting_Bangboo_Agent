#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$ROOT/runtime/pids/ears-test.pid"
LOG_FILE="$ROOT/runtime/logs/ears-test.log"

source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"
set -u
mkdir -p "$ROOT/runtime/pids" "$ROOT/runtime/logs"

if pgrep -f '/ear_servo_control_node' >/dev/null 2>&1; then
  echo "检测到耳朵舵机节点正在运行，拒绝启动重复实例。" >&2
  echo "请先执行 ./stop_ears_test.sh 并确认 pgrep -af ear_servo_control_node 无输出。" >&2
  exit 1
fi
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "耳朵独立测试 launch 已在运行。请先执行 ./stop_ears_test.sh" >&2
  exit 1
fi

echo "三舵机诊断模式：ID0/right_roll 已由 launch 禁用，节点不会读写 ID0。"
echo "必须先断开舵机电源再拔 ID0；启动节点本身不会自动回中。"
echo "节点只监听 /ear_servo/test_target，不会接收 Agent 的 /ear_servo/target。"
echo "启动成功后，向 /ear_servo/test_command 发布 'startup_home 3.0' 执行三轴回中。"

nohup setsid ros2 launch bangboo_body ear_servo_control.launch.py >"$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"
sleep 1
if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "耳朵测试节点启动失败，请查看 $LOG_FILE" >&2
  exit 1
fi
echo "耳朵独立测试节点已启动（尚未回中）。日志：$LOG_FILE"
echo "停止命令：./stop_ears_test.sh"
