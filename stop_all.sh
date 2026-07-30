#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"
set -u
PID_DIR="$ROOT/runtime/pids"
# Disable both the formal hardware ear topic and any isolated test instance first.
if timeout 1 ros2 topic info /ear_servo/command >/dev/null 2>&1; then
  for attempt in 1 2 3; do
    timeout 3 ros2 topic pub --once /ear_servo/command \
      std_msgs/msg/String "{data: 'off'}" >/dev/null 2>&1 || true
  done
fi
"$ROOT/stop_ears_test.sh" || true
"$ROOT/stop_can_zero.sh" || true
for name in simulation agent ros launcher; do
  file="$PID_DIR/$name.pid"; [[ -f "$file" ]] || continue
  kill -TERM "$(cat "$file")" 2>/dev/null || true
done
for attempt in {1..30}; do
  alive=0
  for file in "$PID_DIR"/*.pid; do
    [[ -f "$file" ]] || continue
    kill -0 "$(cat "$file")" 2>/dev/null && alive=1
  done
  [[ "$alive" == 0 ]] && break; sleep 0.1
done
for file in "$PID_DIR"/*.pid; do
  [[ -f "$file" ]] || continue
  kill -KILL "$(cat "$file")" 2>/dev/null || true
done
find "$PID_DIR" -maxdepth 1 -type f -name '*.pid' -delete 2>/dev/null || true
echo "Bangboo ROS、Agent 和网页仿真已关闭。can0 保持现有系统配置。"
