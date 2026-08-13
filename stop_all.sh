#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"
set -u
PID_DIR="$ROOT/runtime/pids"

# Disable and stop the legacy Restart=always user service as well as
# PID-tracked launcher children, keeping this script as the single shutdown
# entry point and preventing the Agent from returning at the next login. Use
# a bounded wait because the old supervisor may restart children on SIGTERM.
if systemctl --user is-enabled --quiet bangboo-agent.service 2>/dev/null; then
  systemctl --user disable bangboo-agent.service
fi
if systemctl --user is-active --quiet bangboo-agent.service 2>/dev/null; then
  systemctl --user stop --no-block bangboo-agent.service || true
  for attempt in {1..50}; do
    systemctl --user is-active --quiet bangboo-agent.service 2>/dev/null || break
    sleep 0.1
  done
  if systemctl --user is-active --quiet bangboo-agent.service 2>/dev/null; then
    echo "旧 bangboo-agent.service 在5秒内未停止，正在清理其残留进程。" >&2
    systemctl --user kill --kill-whom=all --signal=SIGKILL bangboo-agent.service \
      2>/dev/null || true
  fi
fi
systemctl --user reset-failed bangboo-agent.service 2>/dev/null || true

project_ros_process_pids() {
  local proc pid executable
  for proc in /proc/[0-9]*; do
    [[ -r "$proc/cmdline" ]] || continue
    executable=""
    IFS= read -r -d '' executable < "$proc/cmdline" || true
    case "$executable" in
      "$ROOT/ROS/install/"*|"$ROOT/ROS/build/"*|"$ROOT/install/"*|"$ROOT/build/"*)
        ;;
      *)
        continue
        ;;
    esac
    case "${executable##*/}" in
      dm_motors_node|body_control_node|ear_servo_control_node|raspi_audio_node|camera_node|esp32_serial_node)
        pid="${proc#/proc/}"
        [[ "$pid" != "$$" ]] && printf '%s\n' "$pid"
        ;;
    esac
  done
}

signal_project_ros_processes() {
  local signal="${1:-TERM}" pid
  while read -r pid; do
    [[ -n "$pid" ]] || continue
    kill -"$signal" "$pid" 2>/dev/null || true
  done < <(project_ros_process_pids)
}

project_ros_processes_alive() {
  local pid
  while read -r pid; do
    [[ -n "$pid" ]] || continue
    if kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  done < <(project_ros_process_pids)
  return 1
}

force_project_ros_cleanup() {
  local attempt
  trap - EXIT INT TERM
  signal_project_ros_processes TERM
  for attempt in {1..20}; do
    if ! project_ros_processes_alive; then
      return 0
    fi
    sleep 0.1
  done
  signal_project_ros_processes KILL
}

# Even if a bounded ros2 CLI call is interrupted or the script exits early,
# project-owned hardware nodes must not be left behind as PID-1 orphans.
trap 'exit 130' INT TERM
trap force_project_ros_cleanup EXIT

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
# ros2 launch children can survive as PID-1 orphans after a failed startup.
# Match only executables from this project so stop_all remains workspace-scoped.
signal_project_ros_processes TERM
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
  project_ros_processes_alive && alive=1
  [[ "$alive" == 0 ]] && break; sleep 0.1
done
for file in "$PID_DIR"/*.pid; do
  [[ -f "$file" ]] || continue
  kill -KILL "$(cat "$file")" 2>/dev/null || true
done
signal_project_ros_processes KILL
stop_project_audio_players KILL
find "$PID_DIR" -maxdepth 1 -type f -name '*.pid' -delete 2>/dev/null || true
trap - EXIT INT TERM
echo "Bangboo ROS、Agent、Firefox 表情页、网页仿真和动作音频已关闭。can0与Pi到Orin视频推流保持运行。"
