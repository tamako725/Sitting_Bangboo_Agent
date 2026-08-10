#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$ROOT/runtime/pids/can-zero.pid"

source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"
set -u

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  pid="$(cat "$PID_FILE")"
  timeout 4 ros2 topic pub --once /body_control/test_command \
    std_msgs/msg/String "{data: 'stop'}" >/dev/null 2>&1 || true

  # Stop the node that can automatically re-enable recovered motors before
  # sending the final per-axis disable commands.
  body_pids="$(pgrep -g "$pid" -f '/body_control_node' || true)"
  if [[ -n "$body_pids" ]]; then
    kill -TERM $body_pids 2>/dev/null || true
    sleep 0.5
  fi

  for axis in yaw roll pitch; do
    timeout 4 ros2 topic pub --once "/dm_motor/$axis/command" \
      std_msgs/msg/String "{data: 'disable'}" >/dev/null 2>&1 || true
  done
  sleep 0.5

  # start_can_zero.sh creates a dedicated session; terminate the whole process
  # group so no ROS child node can be orphaned.
  kill -TERM -- "-$pid" 2>/dev/null || true
  for attempt in {1..100}; do
    kill -0 -- "-$pid" 2>/dev/null || break
    sleep 0.1
  done
  kill -KILL -- "-$pid" 2>/dev/null || true
  rm -f "$PID_FILE"
else
  rm -f "$PID_FILE"
fi

echo "CAN 三轴已发送 stop/disable，零位保持节点已停止。"
