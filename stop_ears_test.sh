#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$ROOT/runtime/pids/ears-test.pid"

source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"
set -u

# Ask every live instance to write zero current and torque-off before termination.
for attempt in 1 2 3; do
  timeout 4 ros2 topic pub --once /ear_servo/test_command \
    std_msgs/msg/String "{data: off}" >/dev/null 2>&1 || true
  sleep 0.2
done

if [[ -f "$PID_FILE" ]]; then
  pid="$(cat "$PID_FILE")"
  # New launchers are session leaders; fall back to the individual PID for old ones.
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  for attempt in {1..100}; do
    if ! kill -0 -- "-$pid" 2>/dev/null && ! kill -0 "$pid" 2>/dev/null; then
      break
    fi
    sleep 0.1
  done
  if kill -0 -- "-$pid" 2>/dev/null || kill -0 "$pid" 2>/dev/null; then
    echo "警告：耳朵节点未正常退出；已先发送三次失能，再结束残留进程。" >&2
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  fi
fi

# Clean up instances orphaned by older launch scripts after torque-off was sent.
pkill -TERM -f "/ear_servo_control_node" 2>/dev/null || true
pkill -TERM -f "ros2 launch bangboo_body ear_servo_control.launch.py" 2>/dev/null || true
# The full hardware launcher has no ears-test PID file. Its ear node writes the
# buffered latency CSV during destruction, so give it enough time to finish on
# slower SD storage before stop_all proceeds to its final force-cleanup stage.
for attempt in {1..300}; do
  if ! pgrep -f "/ear_servo_control_node" >/dev/null 2>&1; then
    break
  fi
  sleep 0.1
done
if pgrep -f "/ear_servo_control_node" >/dev/null 2>&1; then
  echo "警告：等待耳朵节点写出时延CSV超过30秒；后续清理可能强制结束该节点。" >&2
fi
rm -f "$PID_FILE"

echo "耳朵测试节点已发送零电流/失能并停止。"
