#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"
set -u
PID_DIR="$ROOT/runtime/pids"

stop_project_audio_players() {
  local signal="${1:-TERM}"
  local pid command
  while read -r pid; do
    [[ -n "$pid" && -r "/proc/$pid/cmdline" ]] || continue
    command="$(tr '\0' ' ' < "/proc/$pid/cmdline")"
    [[ "$command" == *"gst-play-1.0"* && "$command" == *"$ROOT/动作集/"* ]] || continue
    kill -"$signal" "$pid" 2>/dev/null || true
  done < <(pgrep -x gst-play-1.0 2>/dev/null || true)
}

# Clear the simulator's pending/current action audio before stopping processes.
if timeout 1 ros2 topic info /esp32/speaker_command >/dev/null 2>&1; then
  for attempt in 1 2 3; do
    timeout 3 ros2 topic pub --once /esp32/speaker_command \
      std_msgs/msg/String "{data: 'stop'}" >/dev/null 2>&1 || true
  done
fi
stop_project_audio_players TERM
# Disable both the formal hardware ear topic and any isolated test instance first.
if timeout 1 ros2 topic info /ear_servo/command >/dev/null 2>&1; then
  for attempt in 1 2 3; do
    timeout 3 ros2 topic pub --once /ear_servo/command \
      std_msgs/msg/String "{data: 'off'}" >/dev/null 2>&1 || true
  done
fi
"$ROOT/stop_ears_test.sh" || true
"$ROOT/stop_can_zero.sh" || true
for name in expression_browser simulation agent ros launcher; do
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
stop_project_audio_players KILL
find "$PID_DIR" -maxdepth 1 -type f -name '*.pid' -delete 2>/dev/null || true
echo "Bangboo ROS、Agent、Firefox 表情页、网页仿真和动作音频已关闭。can0 保持现有系统配置。"
